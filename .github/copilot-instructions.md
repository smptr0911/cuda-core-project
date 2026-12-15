# CudaCore Copilot Instructions

- CudaCore is an educational, general-purpose GPU computing framework.
- Preserve the minimal, incremental architecture; use C++17 and CUDA C++17.
- Maintain CUDA 12.9 compatibility and Compute Capability 6.1 support as the initial baseline.
- Maintain CPU-only build support and do not require unsupported GPU hardware features.
- Implement only the GitHub Issue explicitly requested; do not implement entire future roadmap phases automatically.
- Avoid unnecessary dependencies, abstractions, and placeholder files.
- Explain relevant algorithms before implementing them. Explain unfamiliar CUDA terminology simply and use educational hints when the owner wants to learn independently.
- Prioritize correctness before optimization. Add correctness tests with implemented algorithms and benchmarks for performance-related changes.
- Never fabricate build, test, or performance results.
- Do not substitute cuBLAS, Thrust, PyTorch, or another framework for an algorithm intended to be implemented manually. External libraries may serve as references and benchmarking tools.
- Check CUDA API errors and consider ownership, synchronization, and race conditions.
- Update documentation when supported functionality changes and preserve existing user-written code.
- Never include proprietary or employer-owned code.
- Do not push directly to `main` or merge pull requests without explicit authorization.
- Keep implementation status accurate.
