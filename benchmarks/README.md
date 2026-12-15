# Benchmarking

There are no benchmark implementations or measured results yet. Benchmarking will be introduced with the relevant roadmap issues.

The intended progression is:

1. Keep a straightforward CPU reference implementation for correctness.
2. Measure an initial CUDA implementation before optimizing it.
3. Compare optimized CUDA variants against the same inputs and correctness checks.
4. Report kernel execution time separately from end-to-end time, including transfers and launch overhead.
5. Estimate effective memory bandwidth for bandwidth-bound operations.
6. Validate numerical output against the reference with documented tolerances.

Record GPU model, driver and toolkit versions, compiler/build mode, input sizes, warm-up/repetition method, and whether timings include transfers. Do not compare results collected under materially different conditions or present unmeasured estimates as results.
