# GLUED

GLUED is an enhanced-sampling plugin for OpenMM that runs on the GPU. It provides PLUMED-style collective variables (CVs) and bias methods. CV evaluation, bias evaluation and chain-rule force scatter run inside OpenMM's GPU kernels, avoiding the per-step CPU-GPU round-trip of `openmm-plumed`. The [architecture notes](architecture-notes.md) describe where host work remains (energy and PyTorch CVs, checkpoints, multi-walker synchronisation) and how updates, checkpoints and multi-walker runs behave.

## Why GLUED?

Every step, `openmm-plumed` copies positions from the GPU to the CPU, calls PLUMED and copies forces back to the GPU. At GPU speeds this transfer can take longer than the integration step itself. GLUED implements CVs and biases as GPU kernels that OpenMM compiles at run time, so positions never leave the device between steps.

## Feature overview

| Category | Implemented |
|---|---|
| **Collective variables** | Distance, angle, dihedral, centre-of-mass distance, radius of gyration, coordination number, RMSD, distance-RMSD, contact map, path (s/z), position, plane, projection, dipole, volume, cell, ring puckering, secondary structure, PCA, eRMSD, potential energy, expression (algebraic), PyTorch (TorchScript ML) |
| **Bias methods** | Harmonic restraint, moving restraint, well-tempered MetaD, PBMetaD, OPES, OPES-expanded (fixed weights), OPES multithermal, external grid, ABMD, linear coupling, upper and lower walls, extended-Lagrangian coupling, EDS, MaxEnt |
| **Utilities** | COLVAR file reporter, bias state checkpoint and restore, replica exchange (H-REUS and T-REMD), multi-walker MetaD and OPES |
| **Multi-GPU** | Single system across GPUs (built into OpenMM), N replicas one per GPU, N walkers across G GPUs sharing one bias through merged (MetaD) or ordered (OPES) state transfer |
| **Platforms** | CUDA and OpenCL numerical kernels; Reference empty-force smoke stub. No HIP backend. |

## Quick start

```python
import openmm as mm
import openmm.app as app
import glued                          # Pythonic wrapper (recommended)

# 1. Create the force — PBC and temperature set once, used by all biases
force = glued.Force(pbc=True, temperature=300.0)

# 2. Register CVs — plain Python lists, no mm.vectori() needed
phi = force.add_dihedral([4, 6,  8, 14])
psi = force.add_dihedral([6, 8, 14, 16])

# 3. Add a bias — keyword arguments, temperature inherited from Force
force.add_opes([phi, psi], sigma=0.05, gamma=10.0, pace=500)

# 4. Build simulation as normal
system.addForce(force)
integ = mm.LangevinMiddleIntegrator(300, 1.0, 0.002)
simulation = app.Simulation(topology, system, integ,
                             mm.Platform.getPlatformByName("CUDA"))
simulation.context.setPositions(positions)

# 5. Log CVs to a COLVAR file
from COLVARReporter import COLVARReporter
simulation.reporters.append(
    COLVARReporter('colvar.dat', 500, force, cvNames=['phi', 'psi'])
)

simulation.step(5_000_000)
```

`glued` wraps `gluedplugin.GluedForce`; the low-level `gluedplugin` API remains available for advanced use.

## Documentation

- [Installation](installation.md): build from source (Linux / WSL2, Windows, macOS)
- [Collective variables](collective_variables.md): all 23 CV types with parameter tables
- [Bias methods](bias_methods.md): all 15 bias types with parameter tables
- [Python API reference](python_api.md): `glued.Force`, `GluedForce`, `OPESConvergenceReporter`, `COLVARReporter`, `ReplicaExchange`
- [Examples](examples.md): recipes for MetaD, OPES, REUS, checkpointing and multi-walker runs
- [Multi-GPU guide](multi_gpu.md): all three multi-GPU scenarios with code examples
- [Architecture notes](architecture-notes.md): OpenMM internals that GLUED builds on, and how updates, checkpoints and multi-walker runs work
