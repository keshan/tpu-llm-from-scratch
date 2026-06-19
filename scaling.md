# Scaling: free single-host TPU → paid multi-host pod

This repo trains on a free TPU v2/v3-8 out of the box. This doc shows how the
**same model and training step** scale up, and exactly which lines change. The
golden rule of JAX scaling:

> **Sharding is a property of arrays, not a rewrite of your model.** You change
> *where data lives*, not *what the code computes*.

Everything below changes only `train.py::make_mesh_and_shardings()` and the
`device_put` calls. `model.py`, `sample.py`, and the `train_step` are untouched.

---

## 0. The three parallelism strategies (one mental model)

| Strategy            | What's split            | When you need it                              |
|---------------------|-------------------------|-----------------------------------------------|
| **Data parallel**   | the batch               | almost always; the default. Params replicated.|
| **FSDP** (ZeRO-3)   | batch **+ params**      | params don't fit replicated on each core      |
| **Tensor parallel** | individual weight matrices | a single layer is too big for one core     |

For a nanoGPT-scale model you only ever need **data parallel** (free TPU) and,
at most, **FSDP** when you push to a large pod. Tensor parallel is shown for
completeness.

A JAX `Mesh` names the device axes; a `PartitionSpec` (`P`) says which array axis
maps onto which mesh axis. `None` / `P()` on an axis means *replicated*.

---

## 1. Free TPU today: data parallel over 8 cores

This is what `train.py` already does:

```python
import numpy as np, jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

devices = np.array(jax.devices())            # 8 cores on a v2/v3-8
mesh = Mesh(devices, axis_names=("data",))   # 1-D mesh

data_sharding = NamedSharding(mesh, P("data"))  # split batch axis 8 ways
repl_sharding = NamedSharding(mesh, P())        # replicate params everywhere
```

- Each core holds a **full copy** of the ~10M params.
- A global batch of 64 is split into 8 micro-batches of 8.
- XLA inserts the all-reduce on gradients automatically — you write no
  communication code.

Nothing else to do. `jax.jit` + these shardings = data parallelism.

---

## 2. Paid single-host (v3/v4/v5e-8): just go bigger

Same 8-core mesh, bigger model. Switch the preset:

```bash
python train.py --preset small      # or edit config.py
```

If params + optimizer state stop fitting replicated on each core, move to FSDP
(next section) — but on an 8-core host with a sub-100M model you won't hit that.

---

## 3. Multi-host pod (paid): the 3-line change

On a multi-host TPU (e.g. a v4-32 = 4 hosts × 8 cores), every host runs the
**same Python program**. JAX coordinates them. Add **one call** at the very top
of `main()`:

```python
import jax
jax.distributed.initialize()    # auto-detects the pod slice; call ONCE, first thing
```

After this, `jax.devices()` returns **all 32 devices across all 4 hosts**. Your
existing mesh code then transparently spans the whole pod:

```python
devices = np.array(jax.devices())           # now 32 devices
mesh = Mesh(devices, axis_names=("data",))  # 32-way data parallelism
```

Launch it with `gcloud`'s SSH-to-all-workers, e.g.:

```bash
gcloud compute tpus tpu-vm ssh my-pod --zone=... --worker=all \
    --command="cd tpu-llm-from-scratch && python train.py --preset scaled"
```

**Data loading on multi-host:** each host must feed its *own* slice of the global
batch for the local devices. With our random char batcher the simplest correct
approach is to seed the host RNG with the process index so hosts draw different
windows:

```python
np_rng = np.random.default_rng(cfg.seed + jax.process_index())
local_bs = cfg.batch_size // jax.process_count()
# build a host-local (local_bs, block_size) batch, then:
global_x = jax.make_array_from_process_local_data(data_sharding, x_local)
```

`jax.make_array_from_process_local_data` stitches each host's local shard into one
globally-sharded array. That is the only data-pipeline change for multi-host.

---

## 4. FSDP: shard the parameters too

When the model is large enough that a full replica won't fit per core, shard the
params along the data axis (ZeRO-3 style). Keep the same 1-D mesh, but give
params a sharded spec instead of a replicated one:

```python
# Replace repl_sharding for params with a parameter sharding.
# Shard each weight's first axis across "data"; XLA all-gathers per-layer
# on the fly during the forward/backward pass.
param_sharding = NamedSharding(mesh, P("data"))

state = nnx.state((model, optimizer))
# Apply per-leaf: 2D+ params get sharded, tiny 1D params (norms) stay replicated.
def shard_leaf(x):
    return param_sharding if x.ndim >= 2 else repl_sharding
shardings = jax.tree_util.tree_map(shard_leaf, state)
state = jax.device_put(state, shardings)
nnx.update((model, optimizer), state)
```

The `train_step` itself is **unchanged** — XLA figures out the all-gathers and
reduce-scatters from the shardings. That is the whole point of `jax.sharding`.

---

## 5. Tensor parallelism (when one layer is too big)

For completeness — not needed at nanoGPT scale. Use a 2-D mesh and shard weight
matrices along their feature axis:

```python
devices = np.array(jax.devices()).reshape(-1, 2)
mesh = Mesh(devices, axis_names=("data", "model"))   # 2-D mesh

# Column-parallel Linear: shard the output features across "model".
#   c_attn weight (C, 3C):  P(None, "model")
#   c_proj weight (C, C):   P("model", None)   # row-parallel, reduces over "model"
```

You annotate the Linear kernels with these specs (e.g. via `nnx.with_partitioning`
on the param initializers) and combine with `P("data")` on the batch for hybrid
data+tensor parallelism. This is the production recipe for multi-billion-param
models; it's overkill for Tiny Shakespeare but the mesh machinery is identical.

---

## Summary: what actually changes as you scale

| Step                       | Code change                                              |
|----------------------------|---------------------------------------------------------|
| Free 8-core data parallel  | nothing (default)                                       |
| Bigger model, same host    | `--preset small/scaled`                                 |
| Multi-host pod             | add `jax.distributed.initialize()` + host-local batching|
| FSDP (shard params)        | give params `P("data")` instead of `P()`                |
| Tensor parallel            | 2-D mesh + per-kernel `PartitionSpec`s                  |

The model, loss, optimizer, and `train_step` never change. That's the JAX/TPU
scaling story in one table.
