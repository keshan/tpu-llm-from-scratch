# Free TPU quickstart (Colab / Kaggle)

A cell-by-cell guide to training `tpu-llm-from-scratch` on a **free** TPU. Total
time: a few minutes of setup + a few minutes of training. Works on Colab TPU and
Kaggle TPU v3-8 with tiny tweaks noted inline.

---

## Step 0 — Get a TPU runtime

**Colab:** `Runtime ▸ Change runtime type ▸ Hardware accelerator ▸ TPU`. Save.

**Kaggle:** In a notebook, `Settings ▸ Accelerator ▸ TPU VM v3-8`.

You get 8 TPU cores for free. Verify after setup with the cell in Step 3.

---

## Cell 1 — Get the code

```python
!git clone https://github.com/<your-username>/tpu-llm-from-scratch.git
%cd tpu-llm-from-scratch
```

> On Kaggle, internet access must be enabled in the notebook settings for both
> the clone and the dataset download.

---

## Cell 2 — Install dependencies

JAX with TPU support is usually **already installed** on Colab/Kaggle TPU
runtimes. Install the rest:

```python
!pip install -q flax optax orbax-checkpoint
```

If (and only if) `import jax` later shows **no TPU devices**, force the TPU build:

```python
# Only if Cell 3 shows CPU instead of TPU:
!pip install -q -U "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
# then RESTART the runtime before continuing.
```

---

## Cell 3 — Confirm you see 8 TPU cores

```python
import jax
print(jax.devices())
# Expect a list of 8 TpuDevice(...) entries on a v2/v3-8.
```

If you see a single `CpuDevice`, fix the runtime type (Step 0) or the JAX install
(Cell 2) before training — otherwise it'll "work" but slowly on CPU.

---

## Cell 4 — (optional) Peek at the data and tokenizer

```python
import data
ds = data.load_dataset()          # downloads Tiny Shakespeare on first run
print("vocab_size:", ds.vocab_size)
print("train tokens:", f"{len(ds.train_ids):,}")
print(ds.tokenizer.decode(ds.train_ids[:120]))
```

This shows that the corpus is just characters mapped to integers — the entire
tokenizer is the ~10 lines in `data.py`.

---

## Cell 5 — Train the tiny model

```python
!python train.py --preset tiny
```

You'll see logs like:

```
Devices: [TpuDevice(id=0, ...), ... x8]
Preset=tiny  vocab_size=65
Parameters: 10.65M
step     0 | train 4.27 | val 4.27
step    50 | loss 2.61
...
step  2000 | train 1.48 | val 1.61
Done. Best val loss 1.61. Checkpoint in /content/.../out/ckpt
```

The loss starting near `ln(65) ≈ 4.17` and dropping toward ~1.5 is the sign it's
learning. The best checkpoint is saved to `out/ckpt` (via Orbax), and the
tokenizer metadata to `data/meta.pkl`.

> **Want it faster/slower?** Edit `config.py` `tiny()` — lower `max_iters` for a
> quicker demo, or raise `n_layer`/`n_embd` if you've upgraded to a paid TPU.

---

## Cell 6 — Generate text

```python
!python sample.py --preset tiny --prompt "ROMEO:" --max_new_tokens 500
```

After only Tiny-Shakespeare-scale training you'll get Shakespeare-flavored
nonsense — recognizable character names, line breaks, and cadence. That's the
expected, satisfying result for a ~10M-param char model.

Try different prompts, `--temperature` (0.5 = safe, 1.0 = wild), and `--top_k`.

---

## Cell 7 — (optional) Keep your checkpoint

Colab/Kaggle storage is ephemeral. To keep the trained model:

```python
# Colab: mount Drive and copy the checkpoint out.
from google.colab import drive
drive.mount('/content/drive')
!cp -r out /content/drive/MyDrive/tpu_llm_out
```

On Kaggle, save the notebook output or write to `/kaggle/working/`.

---

## Where to go next

- Read `model.py` line by line — the comments track every tensor shape.
- Bump to `--preset small` if you move to a paid v3/v4-8.
- Read `scaling.md` to take the *same code* to a multi-host pod.
