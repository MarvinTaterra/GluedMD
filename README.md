# GLUED

**GPU-Accelerated Library for Unified Exploration Dynamics**

Website: [gluedmd.com](https://www.gluedmd.com/)

GLUED is an enhanced-sampling plugin for OpenMM that runs on the GPU. Collective variables, biases and chain-rule force scatter run inside OpenMM's GPU kernels, with host synchronisation for state updates, energy CV reductions and walker coordination.

## Features

- **Collective variables**: distance, angle, dihedral, centre-of-mass distance, gyration, coordination, RMSD, DRMSD, contact map, path, position, plane, projection, dipole, volume, cell, ring puckering, secondary structure, PCA, eRMSD, potential energy, expression CVs, PyTorch CVs
- **Bias methods**: harmonic and moving restraints, walls, well-tempered MetaD, PBMetaD, OPES (METAD, EXPLORE, fixed-weight EXPANDED, multithermal), ABMD, EDS, MaxEnt, linear coupling, external bias, extended-Lagrangian coupling
- **Multi-walker**: runs on a single GPU or across multiple GPUs
- **Bias state serialization**: checkpoints for restartable runs

## Quick start

```bash
# In a conda environment with OpenMM installed
cmake -S . -B build -G Ninja \
    -DOPENMM_DIR="$CONDA_PREFIX" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build
python tests/test_api_smoke.py
```

See [`docs/installation.md`](docs/installation.md) for full build instructions, including CUDA and OpenCL backends and the Reference smoke-test stub.

## Documentation

- [Overview](docs/index.md)
- [Installation](docs/installation.md)
- [Collective variables](docs/collective_variables.md)
- [Bias methods](docs/bias_methods.md)
- [Python API](docs/python_api.md)
- [Examples](docs/examples.md)
- [Multi-GPU](docs/multi_gpu.md)
- [Architecture notes](docs/architecture-notes.md)

## License

GLUED is released under the GLUED Academic License v1.1: free for academic and non-profit use; commercial use is reserved. See [`LICENSE`](LICENSE) for the full text.
For commercial licensing enquiries, contact the author.
