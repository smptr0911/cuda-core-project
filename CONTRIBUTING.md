# Contributing

CudaCore is a learning-driven project. Small, explained implementations are preferred over broad changes or premature abstractions. CPU-only and documentation contributions are welcome; an NVIDIA GPU is not required for every task.

## Find a task

Browse [open issues](https://github.com/smptr0911/cuda-core-project/issues) and [docs/ROADMAP.md](docs/ROADMAP.md). Check an issue's prerequisites and acceptance criteria before starting. Beginner-friendly work should be labeled `good first issue`; ask in the issue before beginning substantial or overlapping work.

## Development setup

Install Git, CMake 3.24+, and a C++17 compiler. CUDA tasks also require a compatible NVIDIA driver and CUDA Toolkit 12.9.x baseline. Follow [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) for platform-specific setup and presets.

## Fork and branch

Fork the repository, clone your fork, and create a focused branch. Suggested names:

```text
feature/<task-id>-<description>
fix/<description>
docs/<description>
learning/<task-id>-<description>
```

Keep commits focused. Suggested commit prefixes are `feat:`, `fix:`, `docs:`, `test:`, `build:`, `ci:`, `refactor:`, `perf:`, and `chore:`.

## Code and validation

Use readable modern C++ with const correctness and explicit resource ownership. Explain non-obvious CUDA decisions. Run the relevant CTest preset and report exact commands and results. CUDA builds and GPU checks are expected for CUDA implementation tasks when hardware is available; clearly state when they could not be run. A passing CPU-only test is not GPU validation.

For performance work, establish correctness first and include reproducible measurements with hardware, toolkit, build mode, input sizes, warm-up/repetition method, and timing scope. Do not invent benchmark results.

## Pull requests

Open a pull request from your fork, reference the corresponding issue, summarize the implementation and concepts learned, report actual test results, include relevant benchmark evidence, and list known limitations. Update documentation whenever supported behavior changes. Use the repository pull request template.
