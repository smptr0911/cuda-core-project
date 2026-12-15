# Getting Started

This guide covers a first CPU-only build and a CUDA-enabled build. CPU-only mode is useful for learning the public interface and contributing without an NVIDIA GPU.

## Install development tools

Install Git, CMake 3.24 or newer, and a C++17 compiler. On Windows, install Visual Studio 2022 with the **Desktop development with C++** workload; CUDA's Windows compiler integration depends on a supported Visual Studio toolchain. On Linux, install your distribution's C++ compiler and build tools (for example GCC and Make).

For CUDA development, install the NVIDIA driver appropriate for the GPU and a CUDA Toolkit compatible with the driver. CudaCore's initial toolkit baseline is CUDA 12.9.x; CUDA 13.x is not required.

## Check the NVIDIA driver and CUDA Toolkit

```bash
nvidia-smi
nvcc --version
```

`nvidia-smi` reports the driver and the maximum CUDA version the driver advertises as supported. It does **not** report which CUDA Toolkit is installed. `nvcc --version` reports the compiler version from the installed Toolkit. A driver generally supports applications built with an earlier compatible toolkit, but the installed compiler, runtime, and driver have distinct version numbers; consult NVIDIA's [CUDA compatibility documentation](https://docs.nvidia.com/deploy/cuda-compatibility/) when selecting versions.

## Configure and build

Clone the repository:

```bash
git clone https://github.com/smptr0911/cuda-core-project.git
cd cuda-core-project
```

### Linux CPU-only

```bash
cmake --preset linux-cpu-release
cmake --build --preset linux-cpu-release
ctest --preset linux-cpu-release --output-on-failure
```

### Windows CPU-only (PowerShell)

```powershell
cmake --preset windows-cpu-release
cmake --build --preset windows-cpu-release
ctest --preset windows-cpu-release --output-on-failure
```

### Linux with CUDA

```bash
cmake --preset linux-cuda-release
cmake --build --preset linux-cuda-release
ctest --preset linux-cuda-release --output-on-failure
./build/linux-cuda-release/hello_cuda
```

### Windows with CUDA (PowerShell)

```powershell
cmake --preset windows-cuda-release
cmake --build --preset windows-cuda-release
ctest --preset windows-cuda-release --output-on-failure
.\build\windows-cuda-release\Release\hello_cuda.exe
```

Visual Studio is multi-configuration: the configuration is selected at build/test time and executable files include the configuration directory. Linux presets use Unix Makefiles.

CUDA presets select architecture 61, the initial Pascal baseline. Override it at configure time for another compatible device:

```bash
cmake --preset linux-cuda-release -DCMAKE_CUDA_ARCHITECTURES=89
```

The equivalent Windows command uses `windows-cuda-release`. No CUDA compiler is silently substituted when CUDA is enabled; configuration stops with an installation hint. Select a CPU preset explicitly if CUDA is unavailable.

## Run and understand the example

`hello_cuda` launches two blocks with four threads per block. Each thread prints its block and thread index. The kernel launch returns before work completes, so the example checks launch status and then synchronizes to report execution errors. Concurrent execution means print ordering is not deterministic.

CTest validates CPU-only API behavior and CUDA build/device-query behavior. A CUDA-enabled test run with no available device emits a `SKIP` diagnostic for hardware-only checks; passing this test does not constitute GPU hardware validation.

## Troubleshooting

- **`nvcc` not found:** Install the CUDA Toolkit and ensure its `bin` directory is on `PATH`; restart the terminal after changing environment variables.
- **CUDA compiler not found by CMake:** Confirm `nvcc --version`, the Toolkit installation, and (on Windows) the supported Visual Studio C++ workload.
- **CUDA host compiler error on Windows:** Verify that the installed Visual Studio version is supported by the selected Toolkit and that CMake is using the Visual Studio 2022 generator.
- **No CUDA device at runtime:** Check `nvidia-smi`, driver installation, GPU visibility, and whether the device is supported by the installed Toolkit. A CPU-only build has no CUDA device by design.
- **Driver/toolkit version confusion:** Compare `nvidia-smi`'s driver-supported CUDA version with `nvcc --version`'s installed compiler version; use NVIDIA's compatibility guide rather than assuming they should match exactly.
- **Build fails after changing options:** Use a fresh preset build directory or clear the specific CMake cache; do not reuse a cache configured for a different CUDA mode.
