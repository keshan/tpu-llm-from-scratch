"""Tiny Shakespeare data pipeline with a zero-dependency char tokenizer.

Why char-level? It makes the *whole* tokenizer ~10 lines of Python, so beginners
can see exactly how text becomes integers becomes a model input. No external
tokenizer library needed.

What this gives you:
  - download/cache of the Tiny Shakespeare corpus
  - a CharTokenizer (build vocab from text, encode/decode)
  - a numpy-backed batcher that yields (x, y) integer arrays where y is x shifted
    by one position (next-token prediction targets)
"""

from __future__ import annotations

import os
import pickle
import urllib.request
from dataclasses import dataclass

import numpy as np

DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_PATH = os.path.join(DATA_DIR, "tinyshakespeare.txt")
META_PATH = os.path.join(DATA_DIR, "meta.pkl")


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Maps each unique character to an integer id and back."""

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path: str = META_PATH) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"chars": self.chars}, f)

    @classmethod
    def load(cls, path: str = META_PATH) -> "CharTokenizer":
        with open(path, "rb") as f:
            meta = pickle.load(f)
        return cls(meta["chars"])


# ---------------------------------------------------------------------------
# Download + load
# ---------------------------------------------------------------------------
def download() -> str:
    """Download Tiny Shakespeare to the local cache (idempotent)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(RAW_PATH):
        print(f"Downloading Tiny Shakespeare -> {RAW_PATH}")
        urllib.request.urlretrieve(DATA_URL, RAW_PATH)
    with open(RAW_PATH, "r", encoding="utf-8") as f:
        return f.read()


@dataclass
class Dataset:
    train_ids: np.ndarray   # int32 array of token ids
    val_ids: np.ndarray
    tokenizer: CharTokenizer

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size


def load_dataset(val_frac: float = 0.1) -> Dataset:
    """Download, tokenize, and split into train/val as int32 numpy arrays."""
    text = download()
    tok = CharTokenizer.from_text(text)
    tok.save()
    ids = np.array(tok.encode(text), dtype=np.int32)
    n = int(len(ids) * (1 - val_frac))
    return Dataset(train_ids=ids[:n], val_ids=ids[n:], tokenizer=tok)


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------
def get_batch(
    ids: np.ndarray,
    batch_size: int,
    block_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a random batch of contiguous (x, y) windows.

    x[b] = ids[i : i+block_size]
    y[b] = ids[i+1 : i+1+block_size]   (x shifted left by one = next-token target)

    Returns int32 arrays of shape (batch_size, block_size). We keep them on the
    host as numpy; train.py moves/sharded-puts them onto the TPU.
    """
    # Highest valid start index so that i + block_size + 1 stays in bounds.
    max_start = len(ids) - block_size - 1
    starts = rng.integers(0, max_start, size=batch_size)
    x = np.stack([ids[i : i + block_size] for i in starts]).astype(np.int32)
    y = np.stack([ids[i + 1 : i + 1 + block_size] for i in starts]).astype(np.int32)
    return x, y


if __name__ == "__main__":
    ds = load_dataset()
    print(f"vocab_size = {ds.vocab_size}")
    print(f"train tokens = {len(ds.train_ids):,}  val tokens = {len(ds.val_ids):,}")
    rng = np.random.default_rng(0)
    x, y = get_batch(ds.train_ids, batch_size=4, block_size=16, rng=rng)
    print("x[0]:", ds.tokenizer.decode(x[0]))
    print("y[0]:", ds.tokenizer.decode(y[0]))
