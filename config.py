"""Model and training configuration.

We keep everything in a single, small dataclass so beginners can see every knob
in one place. The `tiny` preset is intentionally sized to train end-to-end on a
*free* TPU (Colab/Kaggle TPU v2-8, or a TRC v2/v3 slice) in a few minutes.

Design principle for this repo: **runs free / scales paid**. The same config
object scales up by just changing numbers (n_layer, n_embd, block_size, ...) and
flipping on sharding in train.py — no code rewrite required.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GPTConfig:
    # --- Model architecture ---
    block_size: int = 256        # max context length (sequence length)
    vocab_size: int = 65         # set automatically by data.py from the dataset
    n_layer: int = 6             # number of transformer blocks
    n_head: int = 6              # number of attention heads
    n_embd: int = 384            # embedding / residual stream width
    dropout: float = 0.0         # dropout prob (0.0 is fine for tiny data + 1 epoch-ish)
    bias: bool = False           # use bias in Linear layers? (False = a bit leaner)

    # --- Training ---
    batch_size: int = 64         # sequences per step (global batch across devices)
    learning_rate: float = 3e-4  # peak LR for AdamW
    max_iters: int = 2000        # total training steps
    warmup_iters: int = 100      # linear LR warmup steps
    lr_decay_iters: int = 2000   # cosine decay horizon (usually == max_iters)
    min_lr: float = 3e-5         # final LR after cosine decay
    weight_decay: float = 0.1    # AdamW weight decay (applied to 2D+ weights only)
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0       # global-norm gradient clipping (0 = disabled)

    # --- Eval / logging ---
    eval_interval: int = 250     # run eval every N steps
    eval_iters: int = 100        # batches to average for eval loss
    log_interval: int = 50       # print train loss every N steps

    # --- Misc ---
    seed: int = 1337
    out_dir: str = "out"         # checkpoint directory (orbax)
    dtype: str = "bfloat16"      # compute dtype; bf16 is native + fast on TPU


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
def tiny() -> GPTConfig:
    """Fits comfortably on a free TPU. ~10M params. Good for learning."""
    return GPTConfig(
        block_size=256,
        n_layer=6,
        n_head=6,
        n_embd=384,
        batch_size=64,
        max_iters=2000,
    )


def small() -> GPTConfig:
    """A step up — still single-host friendly on a paid v3/v4-8."""
    return GPTConfig(
        block_size=512,
        n_layer=8,
        n_head=8,
        n_embd=512,
        batch_size=128,
        max_iters=5000,
    )


def scaled() -> GPTConfig:
    """Multi-host territory. See scaling.md for how to actually run this."""
    return GPTConfig(
        block_size=1024,
        n_layer=12,
        n_head=12,
        n_embd=768,
        batch_size=256,
        max_iters=20000,
    )


PRESETS = {"tiny": tiny, "small": small, "scaled": scaled}


def get_config(name: str = "tiny") -> GPTConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}. Choose from {list(PRESETS)}.")
    return PRESETS[name]()
