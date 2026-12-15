# Architecture

## Current minimal architecture

The initial library has a small public interface in `include/cudacore/device.hpp`. `src/device.cpp` supplies its CPU-only behavior; when CUDA is enabled, `src/device.cu` uses the CUDA Runtime API to report available devices and basic properties. CMake selects the implementation and links the runtime only for CUDA builds. A standalone educational kernel lives in `examples`.

This is deliberately not a device manager, execution context, allocator, or tensor engine. It avoids introducing abstractions before there are use cases to validate them.

## Planned long-term architecture

The future direction is applications using C++ and Python APIs over tensor and numerical operations, parallel algorithms, and interchangeable CPU/CUDA execution backends. The CUDA backend will eventually coordinate runtime and device-memory operations; the CPU backend will provide a useful reference and execution path. These layers are plans, not currently implemented capabilities.

## Planned components

- **CPU and GPU backends:** Keep portable reference behavior and CUDA-specific execution explicit, so CPU-only builds remain usable.
- **GPU memory management:** Introduce ownership-aware RAII buffers and allocation strategies only when algorithms need persistent device data.
- **Numerical computing:** Add vector, matrix, and reduction operations incrementally, with correctness comparisons against CPU implementations.
- **Tensor architecture:** Later define shape, strides, storage ownership, views, and device placement based on implemented operations rather than speculative interfaces.
- **Python integration:** Add bindings after a stable C++ API exists; Python support is not part of the current build.
- **Automatic differentiation:** Add graph and gradient behavior only after tensor operations provide a tested foundation.

## Design principles

1. Keep learning goals and explanations visible in code and issues.
2. Prefer small, testable changes and direct ownership semantics.
3. Keep CPU-only builds independent from CUDA headers and libraries.
4. Validate correctness before optimizing, and measure performance rather than guessing.
5. Preserve Pascal / Compute Capability 6.1 support in the initial baseline while permitting architecture overrides.
6. Avoid unnecessary dependencies and abstractions.

The repository starts with few source files so a new contributor can trace configuration, CPU behavior, and CUDA behavior without navigating placeholder subsystems. New directories should appear alongside the first real implementation that needs them.
