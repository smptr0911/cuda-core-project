# CudaCore

An open-source, general-purpose GPU computing framework built from scratch using C++ and CUDA.

[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](https://en.cppreference.com/w/cpp/17)
[![CUDA 12.9 baseline](https://img.shields.io/badge/CUDA-12.9%20baseline-76B900.svg)](https://developer.nvidia.com/cuda-toolkit-archive)
[![CI](https://github.com/smptr0911/cuda-core-project/actions/workflows/ci.yml/badge.svg)](https://github.com/smptr0911/cuda-core-project/actions/workflows/ci.yml)
[![Development status](https://img.shields.io/badge/status-early%20stage-orange.svg)](#current-status)

> **Experimental and educational:** CudaCore is in its initial foundation stage. It is not a replacement for production-ready numerical or machine-learning frameworks.

## Start here

CudaCore currently provides:

- A C++/CUDA device-information interface.
- CPU-only and CUDA-enabled CMake configurations.
- An educational Hello CUDA kernel example.
- Dependency-free CTest device checks.
- Beginner setup, architecture, contribution, and roadmap documentation.

For your first session:

1. Read [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) and verify the compiler, CMake, driver, and CUDA Toolkit available on your machine.
2. Configure the CPU-only preset and run the tests:

   ```bash
   cmake --preset linux-cpu-release
   cmake --build --preset linux-cpu-release
   ctest --preset linux-cpu-release --output-on-failure
   ```

3. If CUDA is installed and an NVIDIA GPU is available, try the CUDA preset and run the Hello CUDA example.
4. Choose a task from [docs/ROADMAP.md](docs/ROADMAP.md) or open [P0-02 — Install and configure the local CUDA development environment](https://github.com/smptr0911/cuda-core-project/issues/2).

This initial structure is intentionally small. Tensor storage, automatic differentiation, Python bindings, neural networks, and advanced GPU algorithms are planned through later issues rather than placeholder files.

## Overview

CudaCore is a learning-driven, long-term open-source engineering project to build a lightweight, general-purpose GPU computing framework. It aims to make the internals of parallel numerical software understandable by implementing selected capabilities inspired by tools such as NumPy, CuPy, and PyTorch from the ground up.

GPUs can perform many independent operations concurrently, making them useful for numerical computing, simulation, and other data-parallel work. Harnessing them well requires careful reasoning about execution, memory, synchronization, and numerical behavior. CudaCore exists to explore those fundamentals through small, reviewable implementations—not to hide them behind a large dependency stack.

## Motivation

The project is a practical way to study GPU execution models, parallel algorithms, GPU memory architecture, numerical computation, low-level systems programming, hardware-aware optimization, and how modern computing frameworks fit together. Learning and clear explanations are first-class goals alongside building useful software.

## Project goals

Long term, CudaCore intends to explore general-purpose numerical computing; CPU and CUDA execution; custom kernels; GPU memory management; matrix and tensor operations; scientific computing and physics simulation; a C++ and Python API; automatic differentiation; and neural-network training and inference. These are goals, not current capabilities.

## Long-term API vision

The following sketches illustrate possible future APIs. **None of these APIs is implemented today.**

### C++ numerical computing

```cpp
auto a = cudacore::Tensor({2, 2});
auto b = cudacore::Tensor({2, 2});
auto c = cudacore::matmul(a, b);
```

### Python numerical computing

```python
import cudacore as cc

a = cc.tensor([[1, 2], [3, 4]], device="cuda")
b = cc.tensor([[5, 6], [7, 8]], device="cuda")
c = cc.matmul(a, b)
print(c)
```

### Automatic differentiation

```python
import cudacore as cc

x = cc.tensor([1.0, 2.0, 3.0], device="cuda", requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad)
```

### Neural-network training

```python
from cudacore import nn

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
).to("cuda")
```

## Current status

| Capability | Status |
|---|---|
| CMake foundation and CPU-only builds | Implemented |
| CUDA/CPU device information interface | Implemented; CUDA runtime path requires CUDA-toolkit validation |
| Hello CUDA educational example | Implemented; requires CUDA to compile and run |
| Basic device-interface tests | Implemented |
| Tensor engine, math library, memory manager, Python API, autograd, neural networks | Planned; not yet started |

## Architecture

The following is the **planned architecture**, not a description of currently implemented layers:

```mermaid
flowchart TD
    A[Applications] --> B[C++ and Python APIs]
    B --> C[Tensor and Numerical Computing]
    C --> D[Parallel Algorithms]
    D --> E[Execution Backends]
    E --> F[CPU Backend]
    E --> G[CUDA Backend]
    G --> H[GPU Memory and Runtime]
    H --> I[NVIDIA GPU]
```

The initial repository implements only a small foundation: a device-information API, build configuration, one CUDA example, and basic tests.

## Repository structure

```text
.
├── .github/
│   ├── ISSUE_TEMPLATE/
│   ├── workflows/ci.yml
│   ├── copilot-instructions.md
│   └── PULL_REQUEST_TEMPLATE.md
├── benchmarks/README.md
├── docs/
│   ├── ARCHITECTURE.md
│   ├── GETTING_STARTED.md
│   └── ROADMAP.md
├── examples/hello_cuda.cu
├── include/cudacore/device.hpp
├── scripts/init-github-project.py
├── src/device.cpp
├── src/device.cu
├── tests/test_device.cpp
├── .clang-format
├── .gitignore
├── CMakeLists.txt
├── CMakePresets.json
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

`include/cudacore` contains the small public C++ interface; `src` contains CPU and CUDA implementations; `examples` has runnable demonstrations; `tests` holds dependency-free checks; `benchmarks` documents future measurement practices; `docs` describes setup, design, and the roadmap; and `scripts` initializes GitHub roadmap resources.

## Hardware requirements

CPU-only mode requires no NVIDIA GPU or CUDA installation. CUDA mode requires a compatible NVIDIA GPU, driver, and CUDA Toolkit. The initial development baseline is a GTX 1060 with Compute Capability 6.1 and CUDA Toolkit 12.9.x. Newer compatible GPUs can select another architecture by overriding `CMAKE_CUDA_ARCHITECTURES`.

## Software requirements

- C++17 compiler and CMake 3.24 or newer
- Git
- CUDA Toolkit 12.9.x and a compatible NVIDIA driver for CUDA builds
- Visual Studio 2022 C++ tools for Windows CUDA development

## Getting started

Clone the repository:

```bash
git clone https://github.com/smptr0911/cuda-core-project.git
cd cuda-core-project
```

See [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) for installing tools, checking the driver and toolkit (`nvidia-smi`, `nvcc --version`), and troubleshooting.

### CPU-only build

Linux:

```bash
cmake --preset linux-cpu-release
cmake --build --preset linux-cpu-release
ctest --preset linux-cpu-release --output-on-failure
```

Windows PowerShell with Visual Studio 2022:

```powershell
cmake --preset windows-cpu-release
cmake --build --preset windows-cpu-release
ctest --preset windows-cpu-release --output-on-failure
```

### CUDA build and Hello CUDA

Linux:

```bash
cmake --preset linux-cuda-release
cmake --build --preset linux-cuda-release
ctest --preset linux-cuda-release --output-on-failure
./build/linux-cuda-release/hello_cuda
```

Windows PowerShell:

```powershell
cmake --preset windows-cuda-release
cmake --build --preset windows-cuda-release
ctest --preset windows-cuda-release --output-on-failure
.\build\windows-cuda-release\Release\hello_cuda.exe
```

Visual Studio is a multi-configuration generator, so its executable includes the `Release` directory. CMake configuration fails with a diagnostic if CUDA is requested but no CUDA compiler is found; explicitly choose a CPU preset to build without CUDA. To target a newer GPU, pass `-DCMAKE_CUDA_ARCHITECTURES=<architecture>` when configuring (for example `-DCMAKE_CUDA_ARCHITECTURES=89`).

## Learning roadmap

The roadmap moves from environment setup and CUDA fundamentals through parallel algorithms, GPU memory, numerical and tensor computing, optimization, APIs, automatic differentiation, deep learning, and optional advanced GPU computing. See [docs/ROADMAP.md](docs/ROADMAP.md), [GitHub Issues](https://github.com/smptr0911/cuda-core-project/issues), and [repository milestones](https://github.com/smptr0911/cuda-core-project/milestones). Choose one issue, meet its prerequisites, implement it incrementally, and use its acceptance criteria to guide tests and documentation.

## Benchmarking

No performance results are published yet. Future comparisons will include CPU reference implementations, basic and optimized CUDA implementations, kernel and end-to-end execution times, memory bandwidth, and numerical correctness. See [benchmarks/README.md](benchmarks/README.md).

## Contributing

Find an open issue whose prerequisites match your experience; beginner-friendly labels and tasks are welcome. Fork the repository, create a focused feature branch, make the smallest complete change, run the CPU tests (and GPU tests if hardware is available), document behavior, then open a pull request referencing the issue. An NVIDIA GPU is not required for documentation or CPU-only contributions. Full guidance is in [CONTRIBUTING.md](CONTRIBUTING.md).

## References

- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples)
- [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/)
- [Programming Massively Parallel Processors](https://www.elsevier.com/books/programming-massively-parallel-processors/kirk/978-0-323-91231-0)
- [GPU MODE lectures](https://github.com/gpu-mode/lectures)

## License

CudaCore is released under the [MIT License](LICENSE).

## Author

Created and maintained by **Bedro Park**. [GitHub: @smptr0911](https://github.com/smptr0911).
