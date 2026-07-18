# tpu-llm-from-scratch

> **nanoGPT for TPUs** — a minimal, readable, *correct* GPT in JAX + Flax NNX that
> trains end-to-end on a **free** TPU and scales onto a **paid** one without a rewrite.

This is a teaching repo. The goal is that you can read every file top-to-bottom
and understand exactly how a decoder-only transformer is built and trained on a
TPU using modern JAX (`jax.sharding`, Flax **NNX**, Optax, Orbax). No magic, no
framework you have to fight, ~700 lines of commented code total.

**Core design principle: _runs free / scales paid._** Everything here trains in a
few minutes on a free Colab/Kaggle/TRC TPU. The *same code* scales to a paid
multi-host TPU pod by changing a config preset and a sharding mesh — never the
model or the training step.

---

## Why TPU + JAX?

- **TPUs are cheap-to-free for learners.** Colab and Kaggle hand out TPU v2/v3-8
  for free; Google's [TRC program](https://sites.research.google/trc/) gives
  researchers larger slices. That's 8 matrix-multiply engines you can learn on
  today at no cost.
- **JAX is the native TPU language.** `jit` + XLA compile your Python into fused
  TPU kernels; `jax.sharding` expresses data/tensor/FSDP parallelism as a
  *property of arrays*, not a rewrite of your model.
- **Flax NNX is the modern, Pythonic Flax.** Modules hold their own state as
  attributes (like PyTorch), so the code reads naturally while still being a pure
  JAX program underneath.
- **bfloat16 is free on TPU.** No loss-scaling gymnastics; just compute in bf16.

---

## Quickstart

### Free TPU (Colab / Kaggle / TRC v2-8)

```bash
git clone https://github.com/keshan/tpu-llm-from-scratch.git tpu-llm-from-scratch && cd tpu-llm-from-scratch
pip install -r requirements.txt        # JAX is usually preinstalled on TPU runtimes

python train.py  --preset tiny         # ~10M params, trains in minutes on a v2-8
python sample.py --preset tiny --prompt "ROMEO:" --max_new_tokens 500
```

That's the whole loop: download data → train → generate Shakespeare-ish text.
See [`notebooks/colab_quickstart.md`](notebooks/colab_quickstart.md) for a
cell-by-cell Colab/Kaggle walkthrough.

### Paid TPU (single-host v3/v4-8, or multi-host pod)

```bash
python train.py --preset small         # bigger model, same single-host code
# multi-host: launch on every host; see scaling.md for the 3-line change.
python train.py --preset scaled
```

The presets live in [`config.py`](config.py). Going bigger is just bigger numbers;
going *multi-host* is a mesh change documented in [`scaling.md`](scaling.md).

---

## The "runs free / scales paid" philosophy

| Concern            | Free TPU (v2/v3-8)                | Paid / multi-host                                  |
|--------------------|----------------------------------|----------------------------------------------------|
| Parallelism        | Data parallel over 8 cores       | Data + tensor/FSDP via a 2-D mesh                  |
| What changes        | nothing — it just works          | the `Mesh` + `PartitionSpec` in `train.py`         |
| Params              | replicated                        | replicated **or** sharded (FSDP/TP)               |
| Batch               | global batch split 8 ways         | split across all cores on all hosts                |
| Model / step code   | identical                         | **identical**                                      |

The one file that knows about devices is `train.py::make_mesh_and_shardings()`.
Everything else — the model, the loss, sampling — is device-agnostic JAX.

---

## Architecture overview

A standard GPT-2-family decoder-only transformer, lightly modernized:

```
tokens ─▶ token embedding (wte) + positional embedding (wpe)
       ─▶ N × Block:
            x = x + Attn(RMSNorm(x))     # causal multi-head self-attention
            x = x + MLP(RMSNorm(x))      # 4× GELU feed-forward
       ─▶ final RMSNorm
       ─▶ logits = x @ wteᵀ             # output head weight-TIED to embedding
```

Design choices and why:
- **RMSNorm** instead of LayerNorm — simpler, cheaper, what Llama/Gemma use.
- **Pre-norm residuals** — stable training, standard in modern GPTs.
- **Fused QKV projection** — one matmul produces Q, K, V.
- **Hand-written causal attention** — masking and shapes are fully visible (an
  `nnx.MultiHeadAttention` alternative is noted in `model.py`).
- **Weight tying** — the LM head reuses the token embedding matrix (fewer params,
  better small-model perplexity).
- **bf16 compute, fp32 softmax/loss** — fast and numerically safe on TPU.

---

## Repo layout

```
tpu-llm-from-scratch/
├── README.md                   # you are here
├── LICENSE                     # MIT
├── requirements.txt            # jax, flax(nnx), optax, orbax, numpy
├── .gitignore                  # python + data/ + out/ checkpoints
├── config.py                   # GPTConfig dataclass + tiny/small/scaled presets
├── data.py                     # Tiny Shakespeare download + char tokenizer + batching
├── model.py                    # GPT in Flax NNX (attention, MLP, RMSNorm, blocks)
├── train.py                    # AdamW + cosine LR, jit step, eval, orbax ckpt, sharding hook
├── sample.py                   # autoregressive generation from a checkpoint
├── scaling.md                  # single-host free → multi-host paid (mesh + sharding)
└── notebooks/
    └── colab_quickstart.md     # cell-by-cell free-TPU walkthrough
```

### File map (what to read, in order)

1. [`config.py`](config.py) — every hyperparameter in one dataclass.
2. [`data.py`](data.py) — how text becomes integer batches (`get_batch`).
3. [`model.py`](model.py) — the transformer itself. **Start here for the ML.**
4. [`train.py`](train.py) — the loop, the optimizer, and the sharding hook.
5. [`sample.py`](sample.py) — turning a trained model back into text.
6. [`scaling.md`](scaling.md) — when you outgrow one host.

---

## Learning path for beginners

1. **Run it first.** Do the free-TPU quickstart and watch the loss drop and the
   samples become English-ish. Motivation before theory.
2. **Read `data.py`.** Convince yourself that "language modeling" is just
   "predict the next character," and `y` is `x` shifted by one.
3. **Read `model.py` slowly.** Track the shapes in the comments: `(B, T, C)` →
   heads → attention → back. This is 80% of understanding transformers.
4. **Read `train.py`.** See `nnx.value_and_grad`, AdamW, the LR schedule, and how
   one `train_step` is `jit`-compiled.
5. **Tinker.** Change `n_layer`, `block_size`, `temperature`. Re-run. Build
   intuition for what each knob does.
6. **Read `scaling.md`** once the single-host story feels obvious.

For **ML engineers**: the interesting bits are the NNX state/sharding plumbing in
`train.py` (`nnx.state` → `jax.device_put(sharding)` → `nnx.update`) and the
mesh story in `scaling.md`. The model is intentionally boring and correct.

---

## How to scale to multi-host (the short version)

```python
# 1. Before anything else, on every host:
import jax
jax.distributed.initialize()      # auto-detects the TPU pod slice

# 2. jax.devices() now spans all hosts. Same data-parallel mesh as free TPU:
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
mesh = Mesh(np.array(jax.devices()), ("data",))

# 3. (optional) Go 2-D for tensor/FSDP parallelism on very large models:
# mesh = Mesh(np.array(jax.devices()).reshape(-1, 2), ("data", "model"))
```

The model, optimizer, and training step do not change. Full walkthrough with
sharding `PartitionSpec`s in [`scaling.md`](scaling.md).

---

## License

MIT — see [`LICENSE`](LICENSE). © 2026 Keshan. Built for the community as a GDE
teaching resource. PRs and issues welcome.
