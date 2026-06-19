"""Training loop: AdamW + cosine LR, jit'd step, eval, and orbax checkpointing.

Reads top-to-bottom as a teaching script:
  1. build data + model + optimizer
  2. define a jit-compiled train step and eval step
  3. loop, log, eval, checkpoint

The "runs free / scales paid" hook lives in `make_mesh_and_shardings()` and the
big comment block above `main()`. On a single free TPU you run as-is (JAX uses
all 8 cores via the default data-parallel sharding). To scale to a paid /
multi-host TPU you only change the mesh + sharding — the model and step code
stay identical. See scaling.md for the full story.

Run:
    python train.py --preset tiny
"""

from __future__ import annotations

import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import data as data_mod
from config import GPTConfig, get_config
from model import GPT, cross_entropy_loss


# ---------------------------------------------------------------------------
# Sharding: the single place where "free" becomes "paid"
# ---------------------------------------------------------------------------
def make_mesh_and_shardings():
    """Create a 1-D device mesh named "data" over ALL local devices.

    On a free TPU v2/v3-8 this is 8 cores -> pure data parallelism: each core
    holds a full copy of the params and processes 1/8th of the global batch.

    To scale (see scaling.md):
      - multi-host: jax.distributed.initialize() first; jax.devices() then spans
        every host, and this same mesh becomes a multi-host data-parallel mesh.
      - tensor/FSDP parallel: make a 2-D mesh, e.g.
            mesh = Mesh(np.array(jax.devices()).reshape(4, 2), ("data", "model"))
        and shard params with PartitionSpec("model", ...) instead of replicating.
    """
    devices = np.array(jax.devices())
    mesh = Mesh(devices, axis_names=("data",))
    # Batch is split along the "data" axis; everything else is replicated.
    data_sharding = NamedSharding(mesh, P("data"))
    # Params/optimizer state are replicated on every device for data parallelism.
    repl_sharding = NamedSharding(mesh, P())
    return mesh, data_sharding, repl_sharding


# ---------------------------------------------------------------------------
# LR schedule: linear warmup -> cosine decay -> floor
# ---------------------------------------------------------------------------
def make_lr_schedule(cfg: GPTConfig):
    warmup = optax.linear_schedule(0.0, cfg.learning_rate, cfg.warmup_iters)
    decay = optax.cosine_decay_schedule(
        cfg.learning_rate,
        decay_steps=max(1, cfg.lr_decay_iters - cfg.warmup_iters),
        alpha=cfg.min_lr / cfg.learning_rate,
    )
    return optax.join_schedules([warmup, decay], boundaries=[cfg.warmup_iters])


def make_optimizer(cfg: GPTConfig) -> optax.GradientTransformation:
    schedule = make_lr_schedule(cfg)
    tx = optax.adamw(
        learning_rate=schedule,
        b1=cfg.beta1,
        b2=cfg.beta2,
        weight_decay=cfg.weight_decay,
    )
    if cfg.grad_clip > 0:
        tx = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), tx)
    return tx


# ---------------------------------------------------------------------------
# Train / eval steps (jit-compiled)
# ---------------------------------------------------------------------------
@nnx.jit
def train_step(model: GPT, optimizer: nnx.Optimizer, x: jax.Array, y: jax.Array):
    """One forward/backward/update. Returns the scalar loss.

    `nnx.jit` traces the model state for us; `nnx.value_and_grad` differentiates
    w.r.t. the model's params. `optimizer.update(model, grads)` applies the AdamW
    step in place (NNX >=0.11 passes the model explicitly; the optimizer no longer
    holds a reference to it).
    """
    def loss_fn(m: GPT):
        logits = m(x, deterministic=False)
        return cross_entropy_loss(logits, y)

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss


@nnx.jit
def eval_step(model: GPT, x: jax.Array, y: jax.Array):
    logits = model(x, deterministic=True)   # deterministic = no dropout
    return cross_entropy_loss(logits, y)


def estimate_loss(model: GPT, ids: np.ndarray, cfg: GPTConfig, rng, put_fn) -> float:
    model.eval()
    losses = []
    for _ in range(cfg.eval_iters):
        x, y = data_mod.get_batch(ids, cfg.batch_size, cfg.block_size, rng)
        loss = eval_step(model, put_fn(x), put_fn(y))
        losses.append(float(loss))
    model.train()
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="tiny", choices=["tiny", "small", "scaled"])
    args = parser.parse_args()

    cfg = get_config(args.preset)

    # --- data ---
    ds = data_mod.load_dataset()
    cfg.vocab_size = ds.vocab_size      # vocab is decided by the dataset
    print(f"Devices: {jax.devices()}")
    print(f"Preset={args.preset}  vocab_size={cfg.vocab_size}")

    # --- sharding ---
    mesh, data_sharding, repl_sharding = make_mesh_and_shardings()

    def put_batch(arr: np.ndarray) -> jax.Array:
        # Move a host numpy batch onto the devices, split along the batch axis.
        return jax.device_put(arr, data_sharding)

    # --- model + optimizer ---
    rngs = nnx.Rngs(cfg.seed)
    model = GPT(cfg, rngs=rngs)
    print(f"Parameters: {model.num_params()/1e6:.2f}M")
    optimizer = nnx.Optimizer(model, make_optimizer(cfg), wrt=nnx.Param)

    # Replicate params + optimizer state across devices (data parallelism).
    # nnx.state/update lets us push the pytree of arrays to a target sharding.
    state = nnx.state((model, optimizer))
    state = jax.device_put(state, repl_sharding)
    nnx.update((model, optimizer), state)

    np_rng = np.random.default_rng(cfg.seed)
    best_val = float("inf")

    # --- checkpointing (orbax) ---
    ckpt_dir = os.path.abspath(cfg.out_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    checkpointer = ocp.StandardCheckpointer()

    # --- loop ---
    model.train()
    for it in range(cfg.max_iters + 1):
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            train_loss = estimate_loss(model, ds.train_ids, cfg, np_rng, put_batch)
            val_loss = estimate_loss(model, ds.val_ids, cfg, np_rng, put_batch)
            print(f"step {it:5d} | train {train_loss:.4f} | val {val_loss:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                # Save only the params (graphdef is rebuilt from config at load).
                params = nnx.state(model, nnx.Param)
                path = os.path.join(ckpt_dir, "ckpt")
                checkpointer.save(path, params, force=True)
                ds.tokenizer.save()  # keep tokenizer alongside the checkpoint
        if it == cfg.max_iters:
            break

        x, y = data_mod.get_batch(ds.train_ids, cfg.batch_size, cfg.block_size, np_rng)
        loss = train_step(model, optimizer, put_batch(x), put_batch(y))
        if it % cfg.log_interval == 0:
            print(f"step {it:5d} | loss {float(loss):.4f}")

    print(f"Done. Best val loss {best_val:.4f}. Checkpoint in {ckpt_dir}/ckpt")


if __name__ == "__main__":
    main()
