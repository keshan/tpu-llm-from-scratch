"""GPT-style decoder-only transformer in JAX + Flax NNX.

This is the heart of the repo. It is deliberately minimal and heavily commented
so you can read it top to bottom and understand every tensor shape.

Architecture (same family as GPT-2 / nanoGPT, modernized):
  tokens -> token embedding + positional embedding
         -> N x [ RMSNorm -> causal multi-head self-attention -> + residual
                  RMSNorm -> MLP (GELU)                        -> + residual ]
         -> final RMSNorm
         -> linear head to vocab (weight-TIED with the token embedding)

Shape convention used throughout:
  B = batch size
  T = sequence length (<= block_size)
  C = n_embd (model width / residual stream)
  H = n_head, D = head_dim = C // H

NNX notes (Flax NNX, 2026):
  - `nnx.Module` holds state directly as attributes (no separate params dict).
  - Parameters are created eagerly in `__init__` using `nnx.Rngs` for init keys.
  - `nnx.Linear`, `nnx.Embed`, `nnx.Dropout` are the standard layers.
  - We write attention by hand (instead of `nnx.MultiHeadAttention`) so the
    causal masking and shapes are fully visible for teaching. If you prefer the
    batteries-included version, `nnx.MultiHeadAttention(..., decode=False)` called
    with a `mask=nnx.make_causal_mask(...)` is a drop-in alternative.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from config import GPTConfig


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------
class RMSNorm(nnx.Module):
    """Root-mean-square layer norm (used by Llama/Gemma; simpler than LayerNorm).

    Normalizes each token vector by its RMS, then scales by a learned gain.
    No mean-subtraction and no bias, which is why it's cheaper than LayerNorm.
    """

    def __init__(self, dim: int, *, eps: float = 1e-5, rngs: nnx.Rngs):
        # Learned per-channel scale, initialized to 1.0.
        self.scale = nnx.Param(jnp.ones((dim,)))
        self.eps = eps

    def __call__(self, x: jax.Array) -> jax.Array:
        # x: (..., C). Compute RMS over the last axis in float32 for stability.
        x32 = x.astype(jnp.float32)
        rms = jnp.sqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + self.eps)
        normed = (x32 / rms).astype(x.dtype)
        return normed * self.scale.value


# ---------------------------------------------------------------------------
# Causal multi-head self-attention
# ---------------------------------------------------------------------------
class CausalSelfAttention(nnx.Module):
    def __init__(self, cfg: GPTConfig, *, rngs: nnx.Rngs):
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head

        # One fused projection produces Q, K, V together: C -> 3C.
        self.c_attn = nnx.Linear(cfg.n_embd, 3 * cfg.n_embd, use_bias=cfg.bias, rngs=rngs)
        # Output projection back to the residual stream: C -> C.
        self.c_proj = nnx.Linear(cfg.n_embd, cfg.n_embd, use_bias=cfg.bias, rngs=rngs)
        self.attn_dropout = nnx.Dropout(cfg.dropout, rngs=rngs)
        self.resid_dropout = nnx.Dropout(cfg.dropout, rngs=rngs)

    def __call__(self, x: jax.Array, *, deterministic: bool = True) -> jax.Array:
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim

        # Project and split into q, k, v, each (B, T, C).
        qkv = self.c_attn(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)

        # Reshape to (B, H, T, D) so attention runs per head.
        def split_heads(t):
            return t.reshape(B, T, H, D).transpose(0, 2, 1, 3)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # Scaled dot-product attention scores: (B, H, T, T).
        scale = 1.0 / jnp.sqrt(jnp.asarray(D, dtype=jnp.float32))
        att = (q @ k.transpose(0, 1, 3, 2)).astype(jnp.float32) * scale

        # Causal mask: position t may only attend to positions <= t.
        # mask[i, j] = True where j > i (those get -inf before softmax).
        causal = jnp.tril(jnp.ones((T, T), dtype=bool))
        att = jnp.where(causal[None, None, :, :], att, jnp.finfo(jnp.float32).min)

        att = jax.nn.softmax(att, axis=-1).astype(x.dtype)
        att = self.attn_dropout(att, deterministic=deterministic)

        # Weighted sum of values: (B, H, T, D) -> merge heads -> (B, T, C).
        y = att @ v
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)

        y = self.c_proj(y)
        y = self.resid_dropout(y, deterministic=deterministic)
        return y


# ---------------------------------------------------------------------------
# MLP (position-wise feed-forward)
# ---------------------------------------------------------------------------
class MLP(nnx.Module):
    def __init__(self, cfg: GPTConfig, *, rngs: nnx.Rngs):
        # Standard 4x expansion then projection back down.
        self.c_fc = nnx.Linear(cfg.n_embd, 4 * cfg.n_embd, use_bias=cfg.bias, rngs=rngs)
        self.c_proj = nnx.Linear(4 * cfg.n_embd, cfg.n_embd, use_bias=cfg.bias, rngs=rngs)
        self.dropout = nnx.Dropout(cfg.dropout, rngs=rngs)

    def __call__(self, x: jax.Array, *, deterministic: bool = True) -> jax.Array:
        x = self.c_fc(x)
        x = jax.nn.gelu(x, approximate=True)
        x = self.c_proj(x)
        x = self.dropout(x, deterministic=deterministic)
        return x


# ---------------------------------------------------------------------------
# Transformer block (pre-norm residual)
# ---------------------------------------------------------------------------
class Block(nnx.Module):
    def __init__(self, cfg: GPTConfig, *, rngs: nnx.Rngs):
        self.ln_1 = RMSNorm(cfg.n_embd, rngs=rngs)
        self.attn = CausalSelfAttention(cfg, rngs=rngs)
        self.ln_2 = RMSNorm(cfg.n_embd, rngs=rngs)
        self.mlp = MLP(cfg, rngs=rngs)

    def __call__(self, x: jax.Array, *, deterministic: bool = True) -> jax.Array:
        # Pre-norm: normalize, transform, then add back to the residual stream.
        x = x + self.attn(self.ln_1(x), deterministic=deterministic)
        x = x + self.mlp(self.ln_2(x), deterministic=deterministic)
        return x


# ---------------------------------------------------------------------------
# Full GPT
# ---------------------------------------------------------------------------
class GPT(nnx.Module):
    def __init__(self, cfg: GPTConfig, *, rngs: nnx.Rngs):
        self.cfg = cfg
        # Token embedding: vocab_size -> C. We tie its weights with the LM head.
        self.wte = nnx.Embed(cfg.vocab_size, cfg.n_embd, rngs=rngs)
        # Learned absolute positional embedding: block_size -> C.
        self.wpe = nnx.Embed(cfg.block_size, cfg.n_embd, rngs=rngs)
        self.drop = nnx.Dropout(cfg.dropout, rngs=rngs)
        # Stack of transformer blocks. A plain list is fine in NNX.
        self.blocks = [Block(cfg, rngs=rngs) for _ in range(cfg.n_layer)]
        self.ln_f = RMSNorm(cfg.n_embd, rngs=rngs)
        # NOTE: no separate lm_head module — we reuse wte for the output
        # projection (weight tying) in __call__ below.

    def __call__(self, idx: jax.Array, *, deterministic: bool = True) -> jax.Array:
        """idx: (B, T) int token ids -> logits: (B, T, vocab_size)."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size"

        pos = jnp.arange(T)                       # (T,)
        tok_emb = self.wte(idx)                   # (B, T, C)
        pos_emb = self.wpe(pos)[None, :, :]       # (1, T, C) -> broadcasts over B
        x = self.drop(tok_emb + pos_emb, deterministic=deterministic)

        for block in self.blocks:
            x = block(x, deterministic=deterministic)
        x = self.ln_f(x)                          # (B, T, C)

        # Weight-tied output head: logits = x @ wte.embedding^T.
        # nnx.Embed stores its table as `embedding` of shape (vocab_size, C).
        logits = x @ self.wte.embedding.value.T   # (B, T, vocab_size)
        return logits

    def num_params(self) -> int:
        """Total parameter count (positional embeddings included)."""
        state = nnx.state(self, nnx.Param)
        return sum(int(p.size) for p in jax.tree_util.tree_leaves(state))


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def cross_entropy_loss(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Mean next-token cross-entropy.

    logits:  (B, T, V)
    targets: (B, T) int ids
    """
    V = logits.shape[-1]
    logits = logits.astype(jnp.float32)  # softmax in fp32 regardless of compute dtype
    logp = jax.nn.log_softmax(logits, axis=-1)
    onehot = jax.nn.one_hot(targets, V, dtype=logp.dtype)
    nll = -jnp.sum(onehot * logp, axis=-1)        # (B, T)
    return jnp.mean(nll)
