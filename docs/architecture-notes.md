# GLUED Architecture Notes

---

## 1 — How `Force::createImpl()` becomes a per-step kernel call

**Sources**: `openmmapi/include/openmm/internal/ForceImpl.h`,
`openmmapi/src/ContextImpl.cpp` L54–188 (constructor), L300–313
(`calcForcesAndEnergy`), L329–334 (`updateContextState`).

When `mm.Context(system, integrator, platform)` is constructed,
`ContextImpl::ContextImpl()` loops over every `Force` in the `System`:

```cpp
// ContextImpl.cpp L116–120
for (int i = 0; i < system.getNumForces(); ++i) {
    forceImpls.push_back(system.getForce(i).createImpl());
    ...
}
// L179–181
for (size_t i = 0; i < forceImpls.size(); ++i)
    forceImpls[i]->initialize(*this);
```

`Force::createImpl()` is the user-defined factory; `GluedForce::createImpl()`
returns `new GluedForceImpl(owner)`. `ForceImpl::initialize()` then creates the
platform kernel:

```cpp
// GluedForceImpl.cpp
kernel_ = context.getPlatform().createKernel(
    CalcGluedForceKernel::Name(), context);
kernel_.getAs<CalcGluedForceKernel>().initialize(system, owner_);
```

Each integrator step calls two hooks on every `ForceImpl`:

- **`updateContextState()`**: called once at the start of each step (before
  integration). GLUED commits bias history here: deposits, running statistics
  and auxiliary coordinates. It sets OpenMM's `forcesInvalid` flag when the bias
  potential changes so integrators that cache forces (`CustomIntegrator`)
  recompute them.
- **`calcForcesAndEnergy()`**: may be called multiple times per step (during
  minimisation, constraint iteration, force-group recalculation or `getState()`).
  GLUED evaluates CVs and scatters forces here. It never modifies bias history,
  so energy queries and rejected trial moves have no side effects.

The `lastStepIndex_` guard in `GluedForceImpl::updateContextState()` ensures
GLUED commits history exactly once per step count. See §7 for how updates,
checkpoints and multi-walker runs behave.

---

## 2 — How GPU positions flow in and forces flow out

**Sources**: `platforms/common/include/openmm/common/ComputeContext.h`,
`platforms/cuda/include/openmm/cuda/CudaContext.h`,
`platforms/common/src/CommonKernels.cpp` (RMSDForceKernel, ~L4400;
CustomBondForceKernel, ~L583).

Positions live in a `ComputeArray` named `posq` (position + charge, packed as
`float4` in single and mixed precision and `double4` in double precision; mixed
precision keeps the remaining digits in a second array, `posqCorrection`):

```cpp
ComputeArray& posq = cc.getPosq();   // float4* or double4*
```

OpenMM accumulates forces in a flat `long long` force buffer with a field-major
layout:

```
forceBuffer[atom]                    // Fx of atom
forceBuffer[atom + paddedNumAtoms]   // Fy of atom
forceBuffer[atom + 2*paddedNumAtoms] // Fz of atom
```

`cc.getPaddedNumAtoms()` is the stride. It is the atom count rounded up to a
multiple of OpenMM's tile size, so it differs from `cc.getNumAtoms()`. Kernels write to the buffer via
atomic-add using the fixed-point scale (see §3).

The ComputeContext passed to `CommonCalcGluedForceKernel` (stored as `cc_`)
exposes these arrays with no CPU involvement. By contrast, openmm-plumed's
`CustomCPPForceImpl` downloads positions to the CPU and uploads forces back.

---

## 3 — Fixed-point force convention (`realToFixedPoint`, scale 2³²)

**Sources**: `platforms/common/include/openmm/common/CommonKernelSources.h`,
search for `realToFixedPoint`.

OpenMM accumulates forces in 64-bit integers (`long long`) to avoid race
conditions in parallel GPU reductions. The scale factor is
`0x100000000LL = 2^32`:

```cuda
// Kernel pseudocode
long long fx = (long long)(force_x * 0x100000000LL);
atomicAdd(&forceBuffer[gpuAtom],                    fx);
atomicAdd(&forceBuffer[gpuAtom + paddedNumAtoms],   fy);
atomicAdd(&forceBuffer[gpuAtom + 2*paddedNumAtoms], fz);
```

Using the wrong scale leaves forces off by 2^32: roundoff absorbs it in some
float regimes, while in double precision it is catastrophic. `atomicAdd` on
64-bit integers works on every CUDA device that OpenMM supports. On `double`,
which the MetaD grids use, it requires compute capability ≥ 6.0. For OpenCL,
GLUED maps `atomicAdd` to `atom_add` and a compare-and-swap loop.

---

## 4 — The atom-reorder issue and `getAtomIndexArray()`

**Sources**: `CudaContext.h` (`getAtomIndexArray()`),
`CommonKernels.cpp` `CommonCalcRMSDForceKernel` for the canonical pattern.

OpenMM reorders atoms internally for memory-access efficiency. GPU atom index
`g` holds user atom `atomIndexArray[g]`; the array maps GPU slot to user atom,
so a CV kernel needs its inverse (user atom to GPU slot).

GLUED keeps that inverse on the device. When OpenMM signals a reorder
(`getAtomsWereReordered()`, or a `ReorderListener` after
`Context.loadCheckpoint()`), `rebuildGpuAtomIndices()` downloads the index
array, inverts it on the host and re-uploads the per-CV GPU atom lists that the
CV and scatter kernels index directly:

```cuda
int gpuAtom = cvGpuAtoms[i];          // already translated on reorder
atomicAdd(&forceBuffer[gpuAtom], ...);
```

Symmetric CVs (for example distance) give the same value regardless of
reordering, but forces go to the wrong atoms if the translation is stale.
Because OpenMM reorders atoms only every few hundred steps, the download is
cheap.

---

## 5 — NVRTC source assembly via `ComputeContext`

**Sources**: `platforms/common/include/openmm/common/ComputeContext.h`,
`platforms/common/src/ExpressionUtilities.cpp`,
`platforms/cuda/include/openmm/cuda/CudaContext.h`.

OpenMM compiles CUDA and OpenCL kernel source at runtime with NVRTC (CUDA) or
the OpenCL runtime compiler:

1. Build a kernel source string in C++, written with OpenMM's portable macros
   (`KERNEL`, `GLOBAL`, `DEVICE`, `real`).
2. Compile it: `program = cc.compileProgram(source, defines)`.
3. Get a `ComputeKernel` handle: `kernel = program->createKernel("kernelFunctionName")`.
4. Set the arguments and enqueue it: `kernel->addArg(buffer)`, then
   `kernel->execute(threads, blockSize)`.

The source string can include `#define` blocks built via
`cc.getExpressionUtilities()`, which translates Lepton expressions to kernel
source. `ComputeContext` adds OpenMM's utility functions and macros to every
program.

In GLUED, every kernel source is an embedded raw string in
`platforms/common/src/CommonGluedKernels.cpp` (CV kernels, bias kernels,
scatter), compiled with `cc.compileProgram()` during `initialize()`. Per-bias
constants that change the generated code (for example the OPES periodic-CV mask)
are passed as defines.

---

## 6 — Why openmm-plumed pays CPU↔GPU traffic, and how GLUED avoids it

**Sources**: `openmm-plumed/openmmapi/include/internal/PlumedForceImpl.h`,
`openmm-plumed/openmmapi/src/PlumedForceImpl.cpp` L121–152 (`computeForce`),
`openmm/openmmapi/include/openmm/internal/CustomCPPForceImpl.h`.

`PlumedForceImpl` inherits from `CustomCPPForceImpl`. Every step,
`CustomCPPForceImpl::calcForcesAndEnergy` downloads the full position vector
from GPU to CPU, calls `computeForce(positions, forces)` on the CPU, and uploads
forces back to the GPU. From `openmm-plumed/openmmapi/src/PlumedForceImpl.cpp`:

```cpp
// computeForce() receives CPU-side positions / forces
plumed_cmd(plumedmain, "setPositions", &pos[0][0]);
plumed_cmd(plumedmain, "setForces",    &forces[0][0]);
plumed_cmd(plumedmain, "performCalcNoUpdate", NULL);
```

For a 100k-atom system in fp64 this moves 100k × 3 × 8 bytes = 2.4 MB each way
per step, or about 2.4 GB/s each way at 1,000 steps/second. A PCIe 4.0 ×16 link
carries roughly 32 GB/s per direction, so bandwidth is not saturated. The cost
is waiting every step for a synchronous download, a CPU calculation and an
upload, which stalls the GPU pipeline.

GLUED inherits `ForceImpl` directly and runs CV kernels, bias kernels and
chain-rule scatter inside OpenMM's GPU kernel pipeline, so positions and forces
stay on the device. The remaining host traffic is small and mostly infrequent:

- the energy CV (`CV_ENERGY`) reduces the inner Context's energy on the host and
  uploads one scalar per evaluation, as OpenMM's `CustomCVForce` does;
- an OPES deposit reads one integer back to detect a full OPES kernel table;
- an atom reorder downloads the index array (§4);
- CV logging, OPES diagnostics and checkpoints download on request.

As a result, `GluedForceImpl::calcForcesAndEnergy` calls
`kernel_.getAs<CalcGluedForceKernel>().execute(context, ...)`, dispatching
directly to GPU kernels with no position download.

---

## 7 — Execution, checkpoint and multi-walker contracts

**Evaluation and history**: `calcForcesAndEnergy()` evaluates CVs and biases and
never commits history. On steps that commit something (a due deposit, or a
per-step bias such as ABMD, EDS, extended Lagrangian or adaptive OPES),
`updateContextState()` re-evaluates CVs and biases at the current coordinates
and then commits. As a result:

- Extra `getState()` calls, minimisation and rejected trial configurations leave
  adaptive biases untouched.
- Deposits use the coordinates of the step they belong to.
- `CustomIntegrator` users must call `addUpdateContextState()` once per step.
- Rewinding a trajectory does not rewind bias history; restore a bias checkpoint
  alongside the OpenMM checkpoint.
- Step and deposit counters are 64-bit integers on the host and doubles on the
  device, so they do not limit run length.

**Checkpoints**: `getBiasState()` writes a version 3 blob containing a hash of
the force configuration, the last committed step, and every mutable field of
every bias, including the OPES normalisation, weight sums, deposit count and
learned bandwidths needed for exact continuation. `setBiasState()` requires
version 3 or 2, an identical configuration (OPES kernel capacity may be raised),
and the exact expected byte count; a rejected blob leaves the previous state
intact. Pass the Context explicitly when several Contexts share a System.
Version 1 blobs cannot be restored because they lack continuation fields.
`Context.reinitialize()` replaces the kernels and drops the bias state;
`glued.reinitialize()` saves and restores it around the call.

**Multiple walkers**: walkers on one device do not share device arrays.
`MultiWalkerPool` transfers the selected bias between Contexts through
checkpoints. MetaD and PBMetaD merge grid increments every `sync_interval` steps
because hills are additive. OPES-family biases pass one state from walker to
walker one step at a time because a compressed OPES kernel table cannot be
merged after the fact. Unselected biases stay private to each walker.

**Replica exchange**: both drivers evaluate all four cross energies with each
replica's own Hamiltonian, so every bias enters the criterion without needing
its own force group. An isotropic `MonteCarloBarostat` adds the pressure-volume
term; other barostats are rejected.

**Precision and platforms**: bias tables and checkpoints use double precision;
all CV gradients and several parameter tables use float even in a double
Context. Only CUDA and OpenCL run CVs. The Reference plugin accepts empty
forces only, with one exception: when a force exceeds the GPU fixed-point buffer
range, which happens for every starting structure with a bad contact, OpenMM's
`LocalEnergyMinimizer` repeats the evaluation on the CPU platform. In that
Context, GLUED returns the bias energy and forces computed by the GPU Context at
the same coordinates (`GluedForceImpl::mirrorLiveContext`). Creating a CPU or
Reference Context of your own still fails.
