# Multi-GPU Guide

GLUED supports three multi-GPU patterns through `MultiGPUManager` and `MultiWalkerPool`.

```python
from MultiGPUManager import MultiGPUManager, MultiWalkerPool
```

---

## Scenario A — One system across multiple GPUs

OpenMM distributes non-bonded work across multiple CUDA devices. GluedForce runs on the primary device without modification.

```python
import openmm as mm
from MultiGPUManager import MultiGPUManager

# Create a platform properties dict for devices 0 and 1
platform, props = MultiGPUManager.multi_device_platform(devices=[0, 1])

integ = mm.LangevinMiddleIntegrator(300, 1.0, 0.002)
ctx = mm.Context(system, integ, platform, props)
```

Use this when non-bonded computation (PME) saturates a single GPU. Speed-up depends on the system and hardware, so benchmark one GPU against several first.

---

## Scenario B — One system per GPU (Replica Exchange)

Each simulation runs in its own OpenMM Context pinned to one GPU. `MultiGPUManager.build_replicas()` is a factory helper that passes each device index to its factory function.

```python
from MultiGPUManager import MultiGPUManager
from ReplicaExchange import ReplicaExchange
import gluedplugin as gp

kT = gp.GluedForce.kTFromTemperature(300.0)

def make_replica(device_idx, target):
    """Build a single H-REUS window on the given GPU."""
    sys = build_system()
    f = gp.GluedForce()
    f.setUsesPeriodicBoundaryConditions(True)
    cv = f.addCollectiveVariable(gp.GluedForce.CV_DIHEDRAL, PHI_ATOMS, [])
    f.addBias(gp.GluedForce.BIAS_HARMONIC, [cv], [30.0, target], [])   # k (kJ/mol/rad²), at
    sys.addForce(f)

    props = MultiGPUManager.cuda_properties(device_idx)
    integ = mm.LangevinMiddleIntegrator(300, 1.0, 0.002)
    ctx = mm.Context(sys, integ, mm.Platform.getPlatformByName("CUDA"), props)
    ctx.setPositions(start_positions)
    return ctx, f

targets = [-1.8, -1.4, -1.0, -0.6]   # window centres (rad)
replicas = MultiGPUManager.build_replicas(
    [lambda d, t=t: make_replica(d, t) for t in targets],
    devices=[0, 1, 2, 3]   # or [0, 0, 1, 1] if only 2 GPUs
)

re = ReplicaExchange(replicas, mode="H-REUS", kT=kT, seed=42)
re.run(n_cycles=500, steps_per_cycle=500)
print(f"Overall acceptance rate: {re.acceptance_rate:.1%}")
```

`MultiGPUManager.cuda_properties(device_idx)` returns `{"DeviceIndex": str(device_idx), "Precision": "mixed"}`. Add other properties as needed.

`ReplicaExchange.run` steps replicas serially on the calling thread. Placing them on separate GPUs gives each replica its own device and memory, but they do not run concurrently: one cycle takes the sum of their run times. Neighbouring windows must overlap or swaps are never accepted: keep the spacing near `1.4·√(kT/κ)` (see [ReplicaExchange](python_api.md#h-reus-example)).

To step replicas concurrently, run the exchange through `MultiWalkerPool` with one walker per group (see [Scenario C + Replica Exchange](#scenario-c--replica-exchange)).

---

## Scenario C — Multiple walkers sharing one bias

W walkers across G GPUs all contribute to one bias. `MultiWalkerPool` keeps the shared bias consistent by transferring bias-state checkpoints between the walkers' Contexts, while stepping groups on different devices concurrently.

```python
from MultiGPUManager import MultiGPUManager, MultiWalkerPool
import gluedplugin as gp

kT  = gp.GluedForce.kTFromTemperature(300.0)
N_WALKERS_PER_GPU = 4
DEVICES = [0, 1]   # GPU device indices

groups, forces = [], []
for g, dev in enumerate(DEVICES):
    ctxs, fors = [], []
    for w in range(N_WALKERS_PER_GPU):
        sys_ = build_system()
        f = gp.GluedForce()
        f.setUsesPeriodicBoundaryConditions(True)
        cv = f.addCollectiveVariable(gp.GluedForce.CV_DIHEDRAL, PHI_ATOMS, [])
        f.addBias(gp.GluedForce.BIAS_METAD, [cv],
                  [1.0, 0.35, 15.0, kT, -3.14159, 3.14159],
                  [500, 360, 1])
        sys_.addForce(f)

        props = MultiGPUManager.cuda_properties(dev)
        integ = mm.LangevinMiddleIntegrator(300, 1.0, 0.002)
        ctx = mm.Context(sys_, integ,
                         mm.Platform.getPlatformByName("CUDA"), props)
        ctx.setPositions(start_positions)
        ctxs.append(ctx)
        fors.append(f)
    groups.append(ctxs)
    forces.append(fors)

pool = MultiWalkerPool(
    walker_groups=groups,
    force_groups=forces,
    bias_index=0,        # index of the MetaD bias to share
    sync_interval=100,   # steps between cross-GPU merges
    sync_mode="additive" # element-wise sum of MetaD grids
)
pool.run(n_steps=5_000_000)
```

### How the shared bias is kept consistent

The pool shares only the bias at `bias_index`; every other bias keeps its own per-walker history, so H-REUS windows can share a MetaD grid while keeping separate restraints.

| Shared bias | Mechanism |
|---|---|
| MetaD, PBMetaD | Every `sync_interval` steps the pool sums the hills each walker deposited since the previous merge and writes the grid back to every walker. Because hills are additive, this is exact up to merge latency. Groups run concurrently between merges. |
| OPES, OPES-expanded, multithermal | Walkers advance one step at a time in a fixed order, each starting from the state left by the previous walker. A compressed OPES kernel table with running statistics cannot be merged after the fact, so this is the only exact scheme; it is serial and transfers a checkpoint on every walker step. Any positive `sync_interval` enables it. With adaptive σ (the default of `add_opes`), each walker measures CV fluctuations along its own trajectory, as in PLUMED; only the OPES kernels and weights are shared. |

`sync_interval=0` leaves every walker's bias independent (use it for H-REUS windows that only exchange configurations). `sync_mode="broadcast"` copies group 0's grid to every walker at each sync instead of merging. All walkers must start from the same shared-bias state and define the shared bias identically. Step walkers only through `pool.run()`.

### Restarting a pool

`pool.get_bias_state()` merges any pending hills and returns one blob per walker. Pass that list to `set_bias_state` of the new pool, which must have the same walkers and biases:

```python
import pickle

with open("pool_bias.pkl", "wb") as f:
    pickle.dump(pool.get_bias_state(), f)       # and save the State of every walker

# in the next job, after building the same walkers and the pool
with open("pool_bias.pkl", "rb") as f:
    pool.set_bias_state(pickle.load(f))
pool.run(n_steps=5_000_000)
```

A single blob, for example from an earlier single-walker run, is applied to every walker. Load a pickle only if you wrote it yourself.

Do not call `force.setBiasState()` on a walker of an existing pool. The pool would treat the loaded hills as new ones and add them once per walker. `run()` raises `ValueError` if a walker's shared bias was changed outside the pool.

---

## Scenario C + Replica Exchange

`MultiWalkerPool` can also attempt H-REUS or T-REMD swaps between the first walker of each group every `re_interval` steps. Between attempts the pool steps groups concurrently, unlike `ReplicaExchange.run` (except with OPES-family sharing, which is serial).

A swap carries information only when groups differ in a bias or in temperature. If every group has the same Hamiltonian and temperature, as in the shared-MetaD setup above, the grids match after each merge, the acceptance exponent `Δ` is 0, and every swap is accepted. The pool then reports a 100 % acceptance rate that says nothing about sampling.

This example runs four H-REUS windows, one per GPU. Each window keeps its own restraint, so sharing is off (`sync_interval=0`):

```python
targets = [-1.8, -1.4, -1.0, -0.6]   # window centres (rad)
groups, forces = [], []
for dev, target in enumerate(targets):
    ctx, f = make_replica(dev, target)   # as in Scenario B
    groups.append([ctx])
    forces.append([f])

pool = MultiWalkerPool(
    walker_groups=groups,
    force_groups=forces,
    sync_interval=0,        # no shared bias
    re_mode="H-REUS",       # or "T-REMD"
    re_interval=500,        # steps between RE proposals
    kT=kT,
    seed=42
)
pool.run(n_steps=5_000_000)
print(f"RE acceptance rate: {pool.re_acceptance_rate:.1%}")
pool.close()
```

For T-REMD, pass `temperatures=[300, 320, 340, 360]` (one per group) instead of `kT`. The integrators and barostats of the exchanging walkers must run at these temperatures; a mismatch raises `ValueError`.

To combine exchanges with a shared bias, register the shared bias identically in every walker, add a group-specific bias (such as a restraint) to each group, and point `bias_index` at the shared bias. Only the bias at `bias_index` is shared.

---

## Choosing `sync_interval`

For MetaD and PBMetaD, merge after every deposit or every few deposits: between merges a walker does not see the others' newest hills. Each merge downloads and re-uploads every walker's grid (`8 × grid points` bytes per walker), which is negligible for typical 1-D or 2-D grids at intervals of a few hundred steps.

| MetaD pace | Recommended sync_interval |
|---|---|
| 500 steps | 500 (sync after every deposit) |
| 100 steps | 100–200 |
| 50 steps  | 50–100 |

For the OPES family, the interval only switches sharing on or off; the pool transfers the state on every walker step.

---

## API reference

### `MultiGPUManager.multi_device_platform(devices) → (Platform, props)`

Returns a CUDA Platform and properties dict for Scenario A.

### `MultiGPUManager.build_replicas(factories, devices=None) → list`

Builds `(context, force)` pairs for Scenario B. Calls each factory as `factory(device_idx) → (context, force)`. `devices` needs one entry per factory and defaults to `[0, 1, ..., N-1]`.

### `MultiGPUManager.cuda_properties(device_idx=0, precision="mixed") → dict`

Returns `{"DeviceIndex": ..., "Precision": ...}` for direct use with `mm.Context`.

### `MultiWalkerPool(walker_groups, force_groups, bias_index=0, sync_interval=50, sync_mode="additive", re_mode=None, re_interval=500, kT=None, temperatures=None, bias_force_group=None, seed=None)`

See the class docstring in `MultiGPUManager.py` for full parameter details. `bias_force_group` is accepted for backward compatibility and ignored: the exchange test uses each replica's complete potential energy, as in `ReplicaExchange`.

### `MultiWalkerPool.run(n_steps, steps_per_sync=None)`

Runs `n_steps` steps with automatic bias synchronisation and optional replica exchange. Syncs and exchange attempts fall on absolute multiples of their intervals, so repeated short calls follow the same schedule as one long call. `steps_per_sync` overrides `sync_interval` for this call; it cannot switch sharing on or off.

### `MultiWalkerPool.merge()`

Merges the hills deposited since the last sync immediately, without waiting for the next multiple of `sync_interval`. Does nothing for the OPES family, whose state is always shared.

### `MultiWalkerPool.get_bias_state() → list[bytes]` / `set_bias_state(state)`

Saves and restores the bias of all walkers; see [Restarting a pool](#restarting-a-pool).

### `MultiWalkerPool.close()`

Shuts down the worker threads that step the groups. Call it when the pool is no longer needed.

### `MultiWalkerPool.re_acceptance_rate → float`

Overall replica-exchange acceptance rate across all group-pair swaps.

### `MultiWalkerPool.re_pair_acceptance_rate(i, j) → float`

Replica-exchange acceptance rate for the (i, j) group pair.

---

## `BiasStateMerger`

Low-level utility for parsing, repacking and merging `getBiasState()` blobs independently of `MultiWalkerPool` for custom MetaD merge logic. It reads checkpoint versions 2 and 3 and writes version 3.

```python
from MultiGPUManager import BiasStateMerger

blob_a = force_a.getBiasState(ctx_a)
blob_b = force_b.getBiasState(ctx_b)

merged = BiasStateMerger.merge_additive([blob_a, blob_b], force_a)   # sums all MetaD grids

force_a.setBiasState(merged, ctx_a)
force_b.setBiasState(merged, ctx_b)
```

`merge_additive` sums every MetaD and PBMetaD grid and copies all other sections from the first blob. For a persistent shared grid use `merge_additive_incremental(blobs, force, baselines)` with the baselines returned by the previous call, so hills are not counted twice. `parse(blob, force)` and `pack(state)` expose the sections for other operations.
