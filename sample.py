"""Autoregressive sampling from a trained checkpoint.

Loads the params saved by train.py (orbax) into a freshly-built GPT with the
same config, then generates characters one at a time with temperature + top-k.

Run:
    python sample.py --preset tiny --prompt "ROMEO:" --max_new_tokens 500
"""

from __future__ import annotations

import argparse
import os

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import nnx

from config import get_config
from data import CharTokenizer
from model import GPT


def load_model(preset: str, out_dir: str) -> tuple[GPT, CharTokenizer]:
    tok = CharTokenizer.load()             # tokenizer saved next to the checkpoint
    cfg = get_config(preset)
    cfg.vocab_size = tok.vocab_size

    # Build a model with the right shapes, then overwrite its params from disk.
    model = GPT(cfg, rngs=nnx.Rngs(0))
    abstract_params = nnx.state(model, nnx.Param)   # template tells orbax the tree/shapes
    path = os.path.join(os.path.abspath(out_dir), "ckpt")
    restored = ocp.StandardCheckpointer().restore(path, abstract_params)
    nnx.update(model, restored)
    model.eval()
    return model, tok


@nnx.jit
def _forward(model: GPT, idx: jax.Array) -> jax.Array:
    return model(idx, deterministic=True)


def generate(
    model: GPT,
    idx: jax.Array,
    max_new_tokens: int,
    block_size: int,
    *,
    temperature: float = 0.8,
    top_k: int | None = 50,
    seed: int = 0,
) -> jax.Array:
    """idx: (1, T) seed context -> (1, T + max_new_tokens)."""
    key = jax.random.key(seed)
    for _ in range(max_new_tokens):
        # Crop context to the last block_size tokens (positional embedding limit).
        idx_cond = idx[:, -block_size:]
        logits = _forward(model, idx_cond)         # (1, T, V)
        logits = logits[:, -1, :] / temperature    # take the last position -> (1, V)

        if top_k is not None:
            k = min(top_k, logits.shape[-1])
            kth = jax.lax.top_k(logits, k)[0][:, -1, None]  # kth-largest per row
            logits = jnp.where(logits < kth, -jnp.inf, logits)

        key, subkey = jax.random.split(key)
        next_id = jax.random.categorical(subkey, logits, axis=-1)  # (1,)
        idx = jnp.concatenate([idx, next_id[:, None]], axis=1)
    return idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="tiny", choices=["tiny", "small", "scaled"])
    parser.add_argument("--out_dir", default="out")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max_new_tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, tok = load_model(args.preset, args.out_dir)

    start_ids = tok.encode(args.prompt) or tok.encode("\n")
    idx = jnp.array(start_ids, dtype=jnp.int32)[None, :]   # (1, T)

    out = generate(
        model,
        idx,
        max_new_tokens=args.max_new_tokens,
        block_size=model.cfg.block_size,
        temperature=args.temperature,
        top_k=args.top_k,
        seed=args.seed,
    )
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
