# Installation

Build GLUED from source using CMake and conda. Linux, Windows and macOS are supported, with different GPU platforms available on each OS.

## Platform support

| Platform | Reference (CPU) | OpenCL | CUDA |
|---|---|---|---|
| Linux + NVIDIA GPU | Yes | Yes | Yes |
| Linux + AMD GPU | Yes | Yes | No |
| Windows + NVIDIA GPU | Yes | Yes | Yes |
| Windows + AMD/Intel GPU | Yes | Yes | No |
| macOS Intel | Yes | opt-in (`-DGLUED_BUILD_OPENCL=ON`) | No |
| macOS Apple Silicon (M1/M2/M3) | Yes | No | No |

Apple dropped CUDA support on macOS in 2019. On macOS, `GLUED_BUILD_OPENCL` defaults to `OFF`; on an Intel Mac pass `-DGLUED_BUILD_OPENCL=ON` to build the OpenCL plugin. OpenCL on Apple Silicon is not supported. The Reference plugin supports empty-force API smoke checks only and rejects any non-empty CV or bias configuration. Numerical GLUED simulations require CUDA or OpenCL. This checkout has no HIP backend. Apple Silicon therefore has no supported numerical GLUED backend in this release.

---

## Linux

### Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| CMake | ≥ 3.17 | |
| Ninja | any | Faster than Make for incremental builds |
| SWIG | ≥ 4.0 | Generates the Python wrappers |
| Python | 3.10 – 3.12 | The conda-forge `openmm` py3.14 build currently segfaults on import; pin the version |
| OpenMM | 8.x | From conda-forge |
| pytest | any | Required for verification |
| CUDA toolkit | matched to the OpenMM build (currently `cuda-version=12.9`) | Needed only for the CUDA platform; works with any modern NVIDIA driver (the 12.x runtime is forward-compatible with 13.x drivers) |
| NVIDIA driver | ≥ 525 | Container hosts must mount the driver (`--gpus all` or NVIDIA Container Toolkit) |
| NumPy | any | Needed to build the Python wrappers and at run time by `ReplicaExchange` and `MultiGPUManager` |
| libtorch | ≥ 2.0 | Optional; needed only for `CV_PYTORCH`. CMake looks for it only when the CUDA toolkit is found, and compiles PyTorch CVs into the CUDA platform only. CMake finds it automatically as a `torch` package in `$CONDA_PREFIX/lib/python3.11`–`3.13/site-packages` or under `$CONDA_PREFIX/share/cmake/Torch`; for another location pass `-DTorch_DIR=<directory containing TorchConfig.cmake>` |

### One-time environment setup

With Miniforge, conda-forge is already the only channel and the command below works as written. With plain Miniconda, `--override-channels` avoids the Anaconda Terms-of-Service prompt for the default channels.

```bash
conda create -n openmm_env --override-channels -c conda-forge \
    "python=3.12" "cuda-version=12.9" \
    openmm cmake ninja swig pytest \
    cuda-nvcc cuda-cudart-dev cuda-libraries-dev cxx-compiler
conda activate openmm_env
```

To build without CUDA (Reference and OpenCL only), omit the four `cuda-*` packages and the `cuda-version` pin.

### Build

```bash
git clone <repo-url>
cd glued

cmake -S . -B build -G Ninja
cmake --build build
cmake --install build
```

`cmake --install` copies the core library into `<prefix>/lib`, the platform plugins into `<prefix>/lib/plugins/` and the public headers into `<prefix>/include`. The default prefix is `OPENMM_DIR`, so inside a conda environment the plugins go into `$CONDA_PREFIX/lib/plugins/`; pass `-DCMAKE_INSTALL_PREFIX=<path>` to install elsewhere.

The Python files (`gluedplugin.py` with its extension module, `glued.py`, `COLVARReporter.py`, `ReplicaExchange.py`, `MultiGPUManager.py` and `OPESConvergenceReporter.py`) ignore the install prefix. CMake installs them to the site-packages (`purelib`) directory of the Python interpreter it finds; pass `-DGLUED_PYTHON_INSTALL_DIR=<path>` to install them elsewhere.

CMake reads `OPENMM_DIR` from `$CONDA_PREFIX` when a conda environment is active and falls back to `/usr/local/openmm` otherwise. It auto-detects CUDA and OpenCL and builds each GPU platform only when its toolkit is found. CMake builds the Python wrappers when both `python` and `swig` are on `PATH`.

### WSL2 note

Building from `/mnt/c/...` (the Windows filesystem) is slow because of cross-filesystem I/O. Copy the source to WSL's own filesystem for faster builds:

```bash
cp -r /mnt/c/Users/<you>/Desktop/glued ~/glued
cd ~/glued
cmake -S . -B build -G Ninja && cmake --build build
```

You can still edit the Windows copy and build from the WSL copy.

---

## Windows

### Prerequisites

Install [Miniforge](https://github.com/conda-forge/miniforge/releases/latest) (or Miniconda). Conda-forge provides the CUDA toolkit for compilation, so you need no separate NVIDIA installer to build. To run on the GPU you need an NVIDIA driver (≥ 525, as on Linux).

### One-time environment setup

Open an Anaconda Prompt (or any terminal where `conda` is available):

```bat
conda create -n openmm_env --override-channels -c conda-forge ^
    "python=3.12" "cuda-version=12.9" ^
    openmm cmake ninja swig pytest ^
    cuda-nvcc cuda-cudart-dev cxx-compiler
conda activate openmm_env
```

### Build

```bat
git clone <repo-url>
cd glued

cmake -S . -B build -G Ninja
cmake --build build
cmake --install build
```

Inside an activated conda environment you do not need `-DOPENMM_DIR`. On Windows, conda installs OpenMM headers and libraries under `Library\` rather than at the prefix root, and CMake defaults `OPENMM_DIR` (and the install prefix) to `%CONDA_PREFIX%\Library`. Pass `-DOPENMM_DIR=<path>` only when OpenMM is installed elsewhere.

---

## macOS

### Prerequisites

```bash
conda create -n openmm_env --override-channels -c conda-forge \
    "python=3.12" openmm cmake ninja swig pytest
conda activate openmm_env
```

No CUDA or OpenCL packages are needed. A default macOS build produces only the Reference platform because the OpenCL plugin is switched off there. On an Intel Mac, pass `-DGLUED_BUILD_OPENCL=ON` to the configure command to build the OpenCL platform against Apple's built-in OpenCL runtime.

### Build

```bash
git clone <repo-url>
cd glued

cmake -S . -B build -G Ninja
cmake --build build
cmake --install build
```

CMake detects that no CUDA toolkit is present and skips the CUDA platform automatically.

---

## Known issues

### Known issue: NVRTC version mismatch

If `CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)` occurs at runtime, the NVRTC bundled with conda's OpenMM package is newer than your host driver. Work around it by preloading the system NVRTC before running Python:

**Linux/WSL2**:
```bash
export LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so.XX:/usr/local/cuda/lib64/libnvrtc-builtins.so.XX
```

**Windows** (PowerShell; replace `XX` with your CUDA version):
```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\vXX.Y\bin;$env:PATH"
```

For a permanent fix, update your NVIDIA driver to one that supports the NVRTC version bundled with OpenMM (compare `nvcc --version` with the driver's CUDA version in `nvidia-smi`).

### Known issue: `import openmm` segfaults on a fresh container

If `python -c "import openmm"` segfaults immediately after install, the crash is almost always inside an OpenCL ICD loaded from `/etc/OpenCL/vendors/`, not in OpenMM or GLUED. OpenMM scans that directory at import and loads every `.so` listed there. A broken third-party entry (most commonly the `pocl` ICD on Ubuntu base images, pointing at a missing or version-mismatched `libpocl`) crashes the process.

```bash
ls /etc/OpenCL/vendors/
# For each .icd file, confirm the .so it points to exists at the right version.
# If you only need NVIDIA OpenCL or CUDA, removing the bad entry is safe:
sudo rm /etc/OpenCL/vendors/pocl.icd
```

Re-run `python -c "import openmm; print(openmm.__version__)"`; it should print the version without crashing. The GLUED CUDA plugin is unaffected; OpenMM crashes while enumerating OpenCL ICDs.

---

## Common CMake options

| Option | Default | Effect |
|---|---|---|
| `-DOPENMM_DIR=<path>` | `$CONDA_PREFIX` (Linux/macOS) or `%CONDA_PREFIX%\Library` (Windows); `/usr/local/openmm` without an active conda environment | Override OpenMM installation path |
| `-DCMAKE_INSTALL_PREFIX=<path>` | `OPENMM_DIR` | Install location for the core library (`lib`), platform plugins (`lib/plugins`) and headers (`include`) |
| `-DGLUED_BUILD_OPENCL=ON\|OFF` | ON; OFF on macOS | Build the OpenCL platform plugin (still skipped when OpenCL is not found) |
| `-DGLUED_BUILD_PYTHON_WRAPPERS=OFF` | ON when `python` and `swig` are on `PATH`, otherwise OFF | Skip SWIG wrapper generation |
| `-DGLUED_PYTHON_INSTALL_DIR=<path>` | site-packages (`purelib`) of the Python CMake finds | Install location for the Python modules |
| `-DGLUED_VERSION=<string>` | the project version (`0.1.0`) | Value of `gluedplugin.__version__`; may carry a local build suffix |

### Build a single platform target

```bash
cmake --build build --target OpenMMGluedReference   # CPU reference, no CUDA required
cmake --build build --target OpenMMGluedCUDA        # CUDA platform only
cmake --build build --target OpenMMGluedOpenCL      # OpenCL platform only
```

---

## Running the tests

```bash
# Smoke test — verifies the plugin loads on every available platform
python tests/test_api_smoke.py

# Full pytest suite
python -m pytest tests/ -q

# Single test file
python -m pytest tests/test_md_enhanced_sampling.py -v

# Single test by name
python -m pytest tests/test_md_enhanced_sampling.py::test_metad_deposits_accumulate -v
```

Pytest skips tests that need CUDA or OpenCL when neither platform is available, so a Reference-only build runs only the tests that need no GPU. The suite uses CUDA if both are present; set `GLUED_TEST_PLATFORM=OpenCL` to select OpenCL.

Without a GPU, you can run the numerical tests on the CPU through [PoCL](https://portablecl.org), an OpenCL implementation for processors. The CI uses this setup:

```bash
conda install -c conda-forge pocl ocl-icd opencl-headers   # before you run CMake
export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors" POCL_DEVICES=cpu
GLUED_TEST_PLATFORM=OpenCL python -m pytest tests/ -q -m "not slow"   # skips long MD runs
```

---

## Verifying the install

```python
import glued
import openmm as mm

f = glued.Force()
print("Available platforms:", [mm.Platform.getPlatform(i).getName()
                                for i in range(mm.Platform.getNumPlatforms())])
```

Expected output on a Linux machine with an NVIDIA GPU:
```
Available platforms: ['Reference', 'CPU', 'CUDA', 'OpenCL']
```

On macOS Apple Silicon:
```
Available platforms: ['Reference', 'CPU']
```

You can also import the low-level SWIG module directly:

```python
import gluedplugin as gp   # raw API — all GluedForce methods available
```
