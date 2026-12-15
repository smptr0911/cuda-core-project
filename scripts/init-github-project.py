#!/usr/bin/env python3
"""Idempotently create the CudaCore roadmap on GitHub using the authenticated gh CLI."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

OWNER = "smptr0911"
REPO = "cuda-core-project"
PROJECT_TITLE = "CudaCore — Development Roadmap"
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
ROADMAP_PATH = ROOT / "docs" / "ROADMAP.md"

PHASES = [
    {
        "id": 0, "name": "Environment Setup", "version": "v0.0.1", "duration": "setup",
        "description": "Set up the repository and a working local CUDA development environment.",
        "objectives": "Install and verify the toolchain, learn basic CPU/GPU architecture, and run a minimal CUDA program.",
        "deliverables": "A buildable foundation, verified device discovery, and documented local CPU-only and CUDA-enabled builds.",
        "prerequisites": "None; this is the starting phase.",
        "completion": "The environment is documented and both CPU-only and compatible CUDA builds have been validated where hardware is available.",
        "difficulty": "beginner", "effort": "1-3 hours", "category": "architecture",
    },
    {
        "id": 1, "name": "CUDA Fundamentals", "version": "v0.0.2", "duration": "2 weeks",
        "description": "Learn kernel execution and basic device memory through small vector programs.",
        "objectives": "Understand threads, blocks, grids, memory transfers, launch configuration, correctness, and basic measurement.",
        "deliverables": "Tested CPU and CUDA vector operations with a first CPU/GPU comparison.",
        "prerequisites": "Phase 0 environment and CUDA basics.",
        "completion": "Vector operations pass edge-case correctness checks and measurements are reproducible.",
        "difficulty": "beginner", "effort": "2-6 hours", "category": "cuda",
    },
    {
        "id": 2, "name": "Parallel Algorithms", "version": "v0.0.3", "duration": "3 weeks",
        "description": "Implement common data-parallel primitives and learn synchronization and contention.",
        "objectives": "Reason about races, reductions, scans, atomics, divergence, and algorithmic parallelism.",
        "deliverables": "Correct and measured reduction, dot product, scan, and histogram implementations.",
        "prerequisites": "Phase 1 CUDA fundamentals and working vector kernels.",
        "completion": "Algorithm outputs match CPU references and performance methodology is documented.",
        "difficulty": "intermediate", "effort": "3-8 hours", "category": "parallel-algorithms",
    },
    {
        "id": 3, "name": "GPU Memory Management", "version": "v0.0.4", "duration": "3 weeks",
        "description": "Study the memory hierarchy and introduce safe ownership of device allocations.",
        "objectives": "Understand global/shared/host memory, RAII, allocation ownership, transfers, and memory diagnostics.",
        "deliverables": "A tested move-only device buffer and measured memory-transfer experiments.",
        "prerequisites": "Phase 1 CUDA allocation and transfer fundamentals.",
        "completion": "Ownership and error cases are tested; memory experiments include reproducible measurement context.",
        "difficulty": "intermediate", "effort": "3-8 hours", "category": "gpu-memory",
    },
    {
        "id": 4, "name": "GPU Math Library", "version": "v0.0.5", "duration": "4 weeks",
        "description": "Build a small set of matrix and numerical operations with CPU and CUDA implementations.",
        "objectives": "Understand matrix layouts, indexing, tiling, shared memory, broadcasting, and numerical tolerances.",
        "deliverables": "A tested matrix/numerical API with reference and CUDA implementations.",
        "prerequisites": "Phases 1-3, including basic CUDA memory ownership.",
        "completion": "Operations pass representative shape and numerical checks and performance comparisons are documented.",
        "difficulty": "intermediate", "effort": "4-10 hours", "category": "mathematics",
    },
    {
        "id": 5, "name": "Tensor Computing Engine", "version": "v0.0.6", "duration": "4 weeks",
        "description": "Design a multidimensional tensor representation over the established numerical primitives.",
        "objectives": "Understand shapes, strides, storage lifetime, views, broadcasting, and device placement.",
        "deliverables": "A tested minimal Tensor type with core operations and CPU/CUDA execution.",
        "prerequisites": "Phase 4 numerical API and Phase 3 ownership design.",
        "completion": "Tensor indexing and operation tests cover representative dimensions, views, devices, and invalid cases.",
        "difficulty": "advanced", "effort": "4-10 hours", "category": "tensor",
    },
    {
        "id": 6, "name": "Performance Optimization", "version": "v0.0.7", "duration": "4 weeks",
        "description": "Measure and improve kernels using reproducible profiling and hardware-aware reasoning.",
        "objectives": "Understand occupancy, arithmetic intensity, access patterns, streams, fusion, and numerical trade-offs.",
        "deliverables": "A repeatable benchmark process, measured optimizations, and regression safeguards.",
        "prerequisites": "Phases 1-5 provide kernels and tensor operations to profile.",
        "completion": "Optimization changes include correctness evidence, comparable measurements, and documented limitations.",
        "difficulty": "advanced", "effort": "4-10 hours", "category": "optimization",
    },
    {
        "id": 7, "name": "Framework and Python API", "version": "v0.1.0", "duration": "3 weeks",
        "description": "Stabilize public interfaces and provide a Python layer over tested C++ functionality.",
        "objectives": "Understand API stability, package exports, bindings, Python packaging, and interoperability.",
        "deliverables": "Documented C++ and Python APIs with package and correctness tests.",
        "prerequisites": "Phase 5 Tensor API and Phase 6 interface/performance review.",
        "completion": "The supported public API installs, imports, passes tests, and has complete usage documentation.",
        "difficulty": "advanced", "effort": "3-8 hours", "category": "python",
    },
    {
        "id": 8, "name": "Automatic Differentiation", "version": "v0.5.0", "duration": "4 weeks",
        "description": "Build reverse-mode differentiation on top of tensor operations.",
        "objectives": "Understand derivatives, chain rule, graph traversal, gradient accumulation, and numerical checking.",
        "deliverables": "A tested computation graph and gradient propagation for selected operations.",
        "prerequisites": "Phase 5 Tensor operations and a stable gradient-capable API.",
        "completion": "Gradients agree with numerical checks for supported operations and repeated graph use is tested.",
        "difficulty": "advanced", "effort": "4-10 hours", "category": "autograd",
    },
    {
        "id": 9, "name": "Deep Learning Engine", "version": "v1.0.0", "duration": "5 weeks",
        "description": "Compose differentiable operations into a minimal trainable neural-network system.",
        "objectives": "Understand layers, activations, losses, optimizers, batching, serialization, and training evaluation.",
        "deliverables": "A documented end-to-end small model training example with correctness checks.",
        "prerequisites": "Phase 8 automatic differentiation and Phase 7 public API foundations.",
        "completion": "The model trains reproducibly, saves/loads parameters, and results are compared with a reference.",
        "difficulty": "advanced", "effort": "5-12 hours", "category": "deep-learning",
    },
    {
        "id": 10, "name": "Advanced GPU Computing", "version": "v2.0.0", "duration": "long-term optional",
        "description": "Optional long-term applications and research directions beyond the core framework.",
        "objectives": "Apply GPU programming to simulation, graphics, convolution, attention, precision, and multi-GPU topics.",
        "deliverables": "Independently scoped demonstrations with correctness and hardware requirements documented.",
        "prerequisites": "Relevant core phases and the prerequisites stated by each extension task.",
        "completion": "Each extension is independently documented, tested where practical, and does not compromise core portability.",
        "difficulty": "advanced", "effort": "4-12 hours", "category": "cuda",
    },
]

# Each row is a stable task identifier and a task-specific learning objective.
TASK_ROWS = [
    ("P0-01", "Initialize the minimal CudaCore repository", "Understand how the repository's build, interface, tests, and documentation fit together."),
    ("P0-02", "Install and configure the local CUDA development environment", "Distinguish driver, toolkit, compiler, and host compiler requirements."),
    ("P0-03", "Understand CPU and GPU architecture fundamentals", "Explain how CPU cores, GPU multiprocessors, latency, throughput, and parallel workloads differ."),
    ("P0-04", "Build and execute the Hello CUDA example", "Trace a kernel launch from host code to GPU execution and observe its asynchronous completion."),
    ("P0-05", "Verify GPU device discovery and compute capability", "Interpret device properties and relate compute capability to architecture targeting."),
    ("P0-06", "Learn basic CUDA error handling and debugging", "Distinguish launch-time errors from asynchronous execution errors and report them clearly."),
    ("P0-07", "Validate CPU-only and CUDA-enabled builds locally", "Compare the two build configurations without treating CPU tests as GPU validation."),
    ("P1-01", "Understand CUDA threads, blocks, grids, and warps", "Map logical thread indices to execution blocks and understand warp-level scheduling."),
    ("P1-02", "Implement basic GPU memory allocation and data transfers", "Reason about host/device address spaces, allocation lifetime, and explicit copies."),
    ("P1-03", "Implement CPU vector addition", "Establish a simple sequential reference implementation and boundary behavior."),
    ("P1-04", "Implement CUDA vector addition", "Map independent vector elements to GPU threads and guard tail elements."),
    ("P1-05", "Implement vector subtraction", "Reuse a clear element-wise execution pattern while preserving correct signed arithmetic."),
    ("P1-06", "Implement element-wise vector multiplication", "Validate element-wise indexing and multiplication across varied input lengths."),
    ("P1-07", "Implement element-wise vector division", "Define and test the selected floating-point behavior for zero and near-zero divisors."),
    ("P1-08", "Create CPU and GPU vector correctness tests", "Compare implementations across empty, small, non-block-aligned, and representative inputs."),
    ("P1-09", "Implement the initial CPU versus GPU benchmark", "Measure comparable CPU and GPU work while separating launch and transfer overhead."),
    ("P1-10", "Analyze kernel launch overhead and different block sizes", "Use repeatable experiments to observe how launch configuration affects small workloads."),
    ("P2-01", "Understand synchronization and race conditions", "Identify conflicting concurrent accesses and choose the synchronization scope required."),
    ("P2-02", "Implement naive parallel reduction", "Explain why partial aggregation is necessary and validate a first reduction strategy."),
    ("P2-03", "Implement shared-memory parallel reduction", "Use block-local cooperation and synchronization to reduce global-memory traffic."),
    ("P2-04", "Implement parallel minimum and maximum", "Define identity values and edge-case semantics for extremum reductions."),
    ("P2-05", "Implement parallel dot product", "Combine element-wise products with a reduction while checking accumulation accuracy."),
    ("P2-06", "Implement parallel prefix sum", "Understand inclusive/exclusive scans and dependencies between adjacent output elements."),
    ("P2-07", "Implement GPU histogram using atomic operations", "Use atomic updates safely and reason about contention and bin distribution."),
    ("P2-08", "Investigate warp divergence and its performance impact", "Relate branch variation within a warp to serialized execution and measure a controlled case."),
    ("P2-09", "Test and benchmark parallel algorithms", "Establish shared correctness inputs and reproducible performance comparisons for primitives."),
    ("P3-01", "Understand the CUDA memory hierarchy", "Compare registers, shared memory, global memory, caches, and host memory by scope and latency."),
    ("P3-02", "Implement a move-only RAII DeviceBuffer", "Use C++ move ownership to make a device allocation release exactly once."),
    ("P3-03", "Implement a basic GPU memory allocator", "Define allocation and deallocation contracts and report runtime allocation failures."),
    ("P3-04", "Investigate memory coalescing", "Observe how adjacent lane accesses map to memory transactions and effective bandwidth."),
    ("P3-05", "Experiment with pinned host memory", "Explain page locking and evaluate when host transfer behavior changes."),
    ("P3-06", "Experiment with unified memory", "Understand managed-memory migration and compare it with explicit transfers."),
    ("P3-07", "Implement a basic GPU memory pool", "Reuse allocations under a documented lifetime policy and test reuse boundaries."),
    ("P3-08", "Add GPU memory correctness and ownership tests", "Exercise move, release, transfer, and error paths without leaking device allocations."),
    ("P3-09", "Benchmark memory bandwidth and CPU-GPU transfers", "Measure device-memory and transfer throughput while reporting measurement conditions."),
    ("P3-10", "Investigate memory errors using Compute Sanitizer", "Use sanitizer diagnostics to find invalid accesses, races, and initialization errors."),
    ("P4-01", "Design basic matrix storage and indexing", "Choose a layout and derive correct row/column indexing for rectangular shapes."),
    ("P4-02", "Implement matrix addition and subtraction", "Validate shape compatibility and element-wise matrix arithmetic."),
    ("P4-03", "Implement matrix transpose", "Map input and output coordinates and investigate non-square matrix boundaries."),
    ("P4-04", "Implement CPU matrix multiplication", "Build a straightforward reference with documented dimensions and accumulation behavior."),
    ("P4-05", "Implement naive CUDA matrix multiplication", "Map output elements to CUDA work and compare with the CPU reference."),
    ("P4-06", "Implement tiled CUDA matrix multiplication", "Reuse input tiles to reduce global-memory loads and handle partial tiles."),
    ("P4-07", "Investigate shared-memory bank conflicts", "Explain shared-memory bank mapping and measure conflict-avoidance layouts."),
    ("P4-08", "Implement mathematical functions including exp, log, and sqrt", "Specify domain and precision behavior for common element-wise math operations."),
    ("P4-09", "Implement basic broadcasting semantics", "Define compatible dimensions and expand operands logically without incorrect indexing."),
    ("P4-10", "Compare matrix multiplication performance against cuBLAS", "Use a vendor library as a measurement reference without replacing the manual kernel."),
    ("P4-11", "Create a consistent numerical operations API", "Standardize naming, shape errors, device behavior, and numerical operation contracts."),
    ("P5-01", "Design the multidimensional Tensor class", "Specify the public shape, dtype, device, and ownership model before implementing behavior."),
    ("P5-02", "Implement tensor storage and resource ownership", "Connect tensor lifetime to safe CPU/GPU storage without ambiguous ownership."),
    ("P5-03", "Implement tensor shapes and dimensions", "Represent ranks and dimensions and validate shape metadata invariants."),
    ("P5-04", "Implement tensor strides and indexing", "Translate multidimensional indices to storage offsets for contiguous and strided layouts."),
    ("P5-05", "Implement tensor reshape", "Determine when reshape can share storage and when layout constraints prevent it."),
    ("P5-06", "Implement tensor transpose and views", "Represent metadata-only views while preserving lifetime and correct indexing."),
    ("P5-07", "Implement tensor broadcasting", "Apply the established broadcasting rules to multidimensional tensor shapes."),
    ("P5-08", "Implement tensor element-wise operations", "Execute selected operations across shape-compatible tensors on supported devices."),
    ("P5-09", "Implement tensor reductions", "Define reduction dimensions and output shapes for scalar and partial reductions."),
    ("P5-10", "Implement CPU and CUDA tensor execution", "Route tensor operations to explicit backends while retaining consistent semantics."),
    ("P5-11", "Implement tensor device transfers", "Move tensor contents between host and GPU while preserving shape and ownership."),
    ("P5-12", "Implement tensor serialization", "Define a documented, validated representation for saving and restoring tensor values."),
    ("P5-13", "Create comprehensive tensor correctness tests", "Cover indexing, shapes, views, operations, device transfers, and failure cases."),
    ("P6-01", "Understand GPU occupancy and resource utilization", "Relate registers, shared memory, active warps, and block limits to occupancy."),
    ("P6-02", "Understand arithmetic intensity and memory bandwidth", "Use a simple operation/byte model to identify compute- and bandwidth-bound kernels."),
    ("P6-03", "Establish reproducible benchmark infrastructure", "Control warm-up, repetitions, timing scope, metadata, and result reporting."),
    ("P6-04", "Profile existing CUDA kernels using compatible tools", "Collect and interpret kernel timing and hardware metrics with tools supported by the device."),
    ("P6-05", "Optimize global memory access patterns", "Use measurements to improve coalescing and reduce unnecessary global-memory traffic."),
    ("P6-06", "Optimize matrix multiplication", "Apply measured tiling and launch changes while preserving numerical correctness."),
    ("P6-07", "Implement CUDA stream support", "Understand ordered asynchronous work queues and express stream ownership safely."),
    ("P6-08", "Implement asynchronous memory transfer experiments", "Measure overlap opportunities and the requirements for asynchronous transfer."),
    ("P6-09", "Implement basic kernel fusion", "Combine compatible operations to reduce launch and intermediate-memory costs."),
    ("P6-10", "Analyze numerical precision and performance trade-offs", "Compare error and throughput for documented FP32 calculations without unsupported hardware assumptions."),
    ("P6-11", "Create performance regression tests", "Detect meaningful performance changes without making tests fragile or hardware-independent claims."),
    ("P6-12", "Document optimization results", "Record baseline, changes, environment, measurements, correctness, and remaining limitations."),
    ("P7-01", "Formalize the public C++ API", "Define supported types, error behavior, compatibility expectations, and clear API boundaries."),
    ("P7-02", "Implement CMake installation and package exports", "Let downstream CMake projects consume the library through exported targets."),
    ("P7-03", "Integrate pybind11", "Understand the binding boundary, lifetime rules, and build requirements for Python/C++ interop."),
    ("P7-04", "Expose device information through Python", "Provide a Python-facing device query with explicit no-CUDA and no-device behavior."),
    ("P7-05", "Expose numerical operations through Python", "Bind supported operations while preserving C++ validation and error semantics."),
    ("P7-06", "Expose the Tensor class through Python", "Bind tensor metadata and ownership without unsafe lifetime or copying behavior."),
    ("P7-07", "Implement NumPy interoperability", "Define conversion, dtype, memory sharing, and copy semantics at the Python boundary."),
    ("P7-08", "Create Python correctness tests", "Validate Python-visible behavior, errors, and CPU/GPU execution where available."),
    ("P7-09", "Configure Python package builds", "Produce repeatable packages with clear compiler and CUDA build requirements."),
    ("P7-10", "Create complete API documentation", "Document supported interfaces with examples, errors, device requirements, and limitations."),
    ("P7-11", "Prepare the first public framework release", "Audit release scope, compatibility, docs, package artifacts, and reproducibility."),
    ("P8-01", "Understand derivatives and the chain rule", "Connect local derivatives to gradients through compositions of supported operations."),
    ("P8-02", "Design a computational graph", "Represent values and operation dependencies needed for reverse-mode differentiation."),
    ("P8-03", "Implement graph nodes and operation tracking", "Record only the operation metadata needed to construct a valid backward pass."),
    ("P8-04", "Implement gradient storage", "Define gradient shape, device, initialization, and accumulation lifetime."),
    ("P8-05", "Implement backward graph traversal", "Visit dependencies in an order that propagates gradients from outputs to inputs."),
    ("P8-06", "Implement gradient propagation for arithmetic operations", "Apply derivative rules for supported arithmetic while testing broadcasting and shape behavior."),
    ("P8-07", "Implement gradient propagation for matrix multiplication", "Derive and validate gradients for each matrix operand."),
    ("P8-08", "Implement gradient accumulation", "Combine contributions from multiple graph paths without losing prior gradients."),
    ("P8-09", "Implement numerical gradient checking", "Compare analytical gradients with finite-difference estimates under suitable tolerances."),
    ("P8-10", "Implement gradient descent", "Update parameters using computed gradients and a documented learning-rate convention."),
    ("P8-11", "Create automatic differentiation correctness tests", "Check graph reuse, multiple paths, supported operations, and numerical gradient agreement."),
    ("P9-01", "Design a minimal neural network module interface", "Separate parameterized modules, forward computation, and trainable state."),
    ("P9-02", "Implement a fully connected linear layer", "Validate parameter shapes, initialization, forward output, and gradient flow."),
    ("P9-03", "Implement ReLU and Sigmoid activation functions", "Define activation values and gradients, including boundary behavior."),
    ("P9-04", "Implement numerically stable Softmax", "Avoid overflow/underflow and validate normalization across representative inputs."),
    ("P9-05", "Implement mean squared error and cross-entropy loss", "Specify reduction behavior and stable loss/gradient semantics."),
    ("P9-06", "Implement the SGD optimizer", "Apply parameter updates and test learning-rate and gradient-state behavior."),
    ("P9-07", "Implement the Adam optimizer", "Track moment estimates and bias correction with validated update steps."),
    ("P9-08", "Implement sequential model composition", "Compose modules in order and propagate values and gradients consistently."),
    ("P9-09", "Implement mini-batch training", "Define batching, shuffling, update cadence, and reproducible training metrics."),
    ("P9-10", "Implement model parameter serialization", "Save and restore model state with shape validation and clear error reporting."),
    ("P9-11", "Train an MNIST classifier using CudaCore", "Build an end-to-end example and report data, settings, and measured outcomes honestly."),
    ("P9-12", "Compare results against a PyTorch reference implementation", "Use equivalent models and data settings to compare correctness and training behavior."),
    ("P9-13", "Document the complete training pipeline", "Explain dataset preparation, model, loss, optimizer, execution, and reproducibility."),
    ("P9-14", "Prepare the v1.0.0 release", "Verify documented support, compatibility, tests, and release readiness without overstating scope."),
    ("P10-01", "Implement GPU particle simulation", "Represent particles and update independent state while validating conservation or invariants."),
    ("P10-02", "Implement N-body gravitational simulation", "Model pairwise force computation and document numerical and scaling limitations."),
    ("P10-03", "Implement basic GPU image processing examples", "Map image coordinates to parallel work and validate boundary handling against a CPU reference."),
    ("P10-04", "Implement a GPU ray tracing demonstration", "Explore independent ray workloads, scene representation, and a simple correctness reference."),
    ("P10-05", "Implement convolution operations", "Define convolution layout, padding, stride, and numerical semantics before optimizing."),
    ("P10-06", "Implement convolutional neural network components", "Compose convolution and activation behavior with tested tensor and gradient support."),
    ("P10-07", "Implement Transformer attention", "Study attention dimensions, masking, scaling, and numerical stability."),
    ("P10-08", "Implement a small Transformer inference demonstration", "Integrate attention and model weights into a bounded inference example."),
    ("P10-09", "Investigate reduced-precision numerical computing", "Evaluate precision formats, conversion costs, accuracy, and hardware capability requirements."),
    ("P10-10", "Investigate model quantization", "Study quantization ranges, scales, error, and inference trade-offs."),
    ("P10-11", "Investigate multi-GPU execution", "Understand device topology, data partitioning, communication, and failure modes."),
    ("P10-12", "Evaluate compatibility with newer GPU architectures", "Test architecture overrides and report compiler, runtime, and device compatibility."),
    ("P10-13", "Develop advanced scientific computing demonstrations", "Choose a scientific workload and validate numerical behavior against an established reference."),
    ("P10-14", "Improve documentation and open-source contributor onboarding", "Identify contributor friction and update verified setup and contribution guidance."),
]

TASKS = []
for task_id, title, learning in TASK_ROWS:
    phase_id = int(task_id.split("-")[0][1:])
    phase = PHASES[phase_id]
    normalized_title = title.lower()
    research = title.lower().startswith((
        "understand ", "investigate ", "analyze ", "compare ", "establish ",
        "design ", "validate ", "learn ",
    ))
    effort = "2-4 hours" if research else "3-6 hours"
    if any(term in normalized_title for term in (
        "matrix multiplication", "tensor", "automatic differentiation", "n-body",
        "transformer", "neural network", "training", "memory pool", "serialization",
        "package builds", "public framework release",
    )):
        effort = "6-10 hours"
    if phase_id == 10:
        priority = "low"
    elif phase_id == 0:
        priority = "high"
    else:
        priority = "medium"
    categories = [phase["category"], "cpp"]
    if phase_id == 7:
        categories.append("python")
    if any(term in normalized_title for term in (
        "benchmark", "bandwidth", "overhead", "performance", "profile", "profiling",
        "optimize", "coalescing", "occupancy", "arithmetic intensity", "bank conflict",
        "fusion",
    )):
        categories.append("benchmarking")
    if any(term in normalized_title for term in (
        "test", "correctness", "validate", "verification",
    )):
        categories.append("testing")
    if any(term in normalized_title for term in (
        "document", "documentation", "onboarding",
    )):
        categories.append("documentation")
    if task_id in ("P0-02", "P0-03"):
        categories.extend(["good first issue", "help wanted"])
    TASKS.append({
        "id": task_id, "title": title, "learning": learning,
        "phase": phase, "difficulty": phase["difficulty"],
        "effort": effort, "priority": priority,
        "kind": "research" if research else "feature",
        "labels": list(dict.fromkeys(categories)) + [f"difficulty: {phase['difficulty']}",
                   "learning-task", "research" if research else "feature",
                   f"priority: {priority}"],
    })

DEPENDENCIES = {
    "P0-04": ["P0-02"], "P0-05": ["P0-02"], "P0-06": ["P0-04"],
    "P0-07": ["P0-05", "P0-06"],
    "P1-01": ["P0-03", "P0-04"], "P1-02": ["P1-01"],
    "P1-03": ["P0-07"], "P1-04": ["P1-02", "P1-03"],
    "P1-05": ["P1-04"], "P1-06": ["P1-04"], "P1-07": ["P1-04"],
    "P1-08": ["P1-03", "P1-04"], "P1-09": ["P1-08"], "P1-10": ["P1-09"],
    "P2-01": ["P1-01", "P1-02"], "P2-02": ["P1-04", "P2-01"],
    "P2-03": ["P2-02"], "P2-04": ["P2-02"], "P2-05": ["P2-02"],
    "P2-06": ["P2-01"], "P2-07": ["P2-01"], "P2-08": ["P1-10"],
    "P2-09": ["P2-03", "P2-04", "P2-05", "P2-06", "P2-07"],
    "P3-01": ["P1-02"], "P3-02": ["P3-01"], "P3-03": ["P3-02"],
    "P3-04": ["P3-01"], "P3-05": ["P3-01"], "P3-06": ["P3-01"],
    "P3-07": ["P3-03"], "P3-08": ["P3-02", "P3-03"],
    "P3-09": ["P3-04", "P3-05"], "P3-10": ["P3-02"],
    "P4-01": ["P1-03"], "P4-02": ["P4-01"], "P4-03": ["P4-01"],
    "P4-04": ["P4-01"], "P4-05": ["P4-04", "P3-02"],
    "P4-06": ["P4-05"], "P4-07": ["P4-06"], "P4-08": ["P1-04"],
    "P4-09": ["P4-01"], "P4-10": ["P4-06"], "P4-11": ["P4-02", "P4-08", "P4-09"],
    "P5-01": ["P4-11"], "P5-02": ["P3-02", "P5-01"],
    "P5-03": ["P5-01"], "P5-04": ["P5-03"], "P5-05": ["P5-02", "P5-04"],
    "P5-06": ["P5-04", "P5-05"], "P5-07": ["P4-09", "P5-03"],
    "P5-08": ["P5-02", "P5-07"], "P5-09": ["P2-03", "P5-08"],
    "P5-10": ["P5-08"], "P5-11": ["P5-10"], "P5-12": ["P5-02"],
    "P5-13": ["P5-04", "P5-06", "P5-07", "P5-08", "P5-09", "P5-10", "P5-11", "P5-12"],
    "P6-01": ["P2-08", "P4-06"], "P6-02": ["P3-09", "P4-06"],
    "P6-03": ["P1-09"], "P6-04": ["P6-03"], "P6-05": ["P6-04"],
    "P6-06": ["P4-06", "P6-04"], "P6-07": ["P3-02"],
    "P6-08": ["P6-07", "P3-05"], "P6-09": ["P5-08"],
    "P6-10": ["P4-08", "P5-08"], "P6-11": ["P6-03"],
    "P6-12": ["P6-04", "P6-05", "P6-06", "P6-10"],
    "P7-01": ["P5-13"], "P7-02": ["P7-01"], "P7-03": ["P7-01"],
    "P7-04": ["P7-03"], "P7-05": ["P7-03", "P4-11"],
    "P7-06": ["P7-03", "P5-13"], "P7-07": ["P7-06"],
    "P7-08": ["P7-04", "P7-05", "P7-06"], "P7-09": ["P7-03"],
    "P7-10": ["P7-04", "P7-05", "P7-06"], "P7-11": ["P7-02", "P7-08", "P7-10"],
    "P8-01": ["P5-08"], "P8-02": ["P8-01", "P5-01"], "P8-03": ["P8-02"],
    "P8-04": ["P8-02"], "P8-05": ["P8-03", "P8-04"],
    "P8-06": ["P8-05", "P5-08"], "P8-07": ["P8-05", "P4-04"],
    "P8-08": ["P8-06"], "P8-09": ["P8-06", "P8-07"],
    "P8-10": ["P8-08"], "P8-11": ["P8-09", "P8-10"],
    "P9-01": ["P8-11", "P7-01"], "P9-02": ["P9-01", "P4-11"],
    "P9-03": ["P9-01", "P8-06"], "P9-04": ["P9-01", "P4-08"],
    "P9-05": ["P9-01", "P8-06"], "P9-06": ["P8-10", "P9-01"],
    "P9-07": ["P9-06"], "P9-08": ["P9-01", "P9-02"],
    "P9-09": ["P9-05", "P9-06", "P9-08"], "P9-10": ["P9-02"],
    "P9-11": ["P9-09"], "P9-12": ["P9-11"], "P9-13": ["P9-11"],
    "P9-14": ["P9-10", "P9-12", "P9-13"],
    "P10-01": ["P1-04", "P3-02"], "P10-02": ["P10-01"],
    "P10-03": ["P1-04"], "P10-04": ["P1-04", "P6-03"],
    "P10-05": ["P4-06"], "P10-06": ["P10-05", "P8-11", "P9-01"],
    "P10-07": ["P5-13", "P8-11"], "P10-08": ["P10-07", "P7-11"],
    "P10-09": ["P6-10"], "P10-10": ["P10-09", "P9-14"],
    "P10-11": ["P6-07", "P7-01"], "P10-12": ["P0-05"],
    "P10-13": ["P5-13", "P6-03"], "P10-14": ["P7-10"],
}

LABELS = {
    "cuda": ("76B900", "CUDA programming, runtime, or device-specific work."),
    "cpp": ("0052CC", "C++ language, library, or API work."),
    "python": ("3572A5", "Python bindings, packaging, or API work."),
    "gpu-memory": ("1D76DB", "GPU allocation, ownership, memory hierarchy, or transfer work."),
    "parallel-algorithms": ("5319E7", "Parallel primitives, synchronization, or scheduling."),
    "mathematics": ("BFD4F2", "Numerical, matrix, or mathematical operation work."),
    "tensor": ("C5DEF5", "Multidimensional tensor representation or operations."),
    "autograd": ("D4C5F9", "Automatic differentiation and gradient computation."),
    "deep-learning": ("F9D0C4", "Neural-network components or training."),
    "optimization": ("FBCA04", "Measured performance improvement or analysis."),
    "benchmarking": ("0E8A16", "Performance measurement methodology or results."),
    "testing": ("D93F0B", "Correctness, regression, or validation tests."),
    "documentation": ("0075CA", "Learning, setup, API, or contributor documentation."),
    "architecture": ("6F42C1", "Design, interfaces, or framework structure."),
    "build-system": ("BFDADC", "CMake, compiler, or packaging configuration."),
    "ci-cd": ("1D76DB", "Continuous integration and automation."),
    "difficulty: beginner": ("0E8A16", "Suitable for a contributor learning the fundamentals."),
    "difficulty: intermediate": ("FBCA04", "Requires familiarity with C++ or CUDA fundamentals."),
    "difficulty: advanced": ("D93F0B", "Requires several established project components or advanced GPU concepts."),
    "learning-task": ("C2E0C6", "A task primarily intended to build understanding."),
    "feature": ("A2EEEF", "Adds supported project functionality."),
    "research": ("D4C5F9", "Investigates a technical question or design trade-off."),
    "refactor": ("FEF2C0", "Improves structure without changing intended behavior."),
    "technical-debt": ("EDEDED", "Addresses maintainability or infrastructure debt."),
    "priority: high": ("B60205", "High priority for the current project stage."),
    "priority: medium": ("FBCA04", "Normal roadmap priority."),
    "priority: low": ("C5DEF5", "Optional or long-term priority."),
    "good first issue": ("7057FF", "A focused task suitable for a first contribution."),
    "help wanted": ("008672", "Community contributions are welcome."),
    "blocked": ("B60205", "Cannot proceed until a stated prerequisite is met."),
}

PHASE_RESOURCES = {
    0: [
        ("CUDA C++ Programming Guide", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/"),
        ("CUDA Installation Guide", "https://docs.nvidia.com/cuda/cuda-installation-guide-linux/"),
        ("CudaCore Getting Started", "https://github.com/smptr0911/cuda-core-project/blob/main/docs/GETTING_STARTED.md"),
    ],
    1: [
        ("CUDA C++ Programming Guide", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/"),
        ("CUDA Runtime API", "https://docs.nvidia.com/cuda/cuda-runtime-api/"),
        ("Programming Massively Parallel Processors", "https://www.elsevier.com/books/programming-massively-parallel-processors/kirk/978-0-323-91231-0"),
    ],
    2: [
        ("CUDA C++ Programming Guide: Programming Model", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/"),
        ("CUDA Best Practices Guide", "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/"),
        ("GPU MODE lectures", "https://github.com/gpu-mode/lectures"),
    ],
    3: [
        ("CUDA C++ Programming Guide: Memory", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/"),
        ("CUDA Best Practices Guide", "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/"),
        ("Compute Sanitizer", "https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html"),
    ],
    4: [
        ("CUDA C++ Programming Guide", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/"),
        ("CUDA Best Practices Guide: Matrix Multiplication", "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/"),
        ("cuBLAS Documentation", "https://docs.nvidia.com/cuda/cublas/"),
    ],
    5: [
        ("C++ Core Guidelines", "https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines"),
        ("CUDA C++ Programming Guide", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/"),
        ("Programming Massively Parallel Processors", "https://www.elsevier.com/books/programming-massively-parallel-processors/kirk/978-0-323-91231-0"),
    ],
    6: [
        ("CUDA Best Practices Guide", "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/"),
        ("Nsight Compute Documentation", "https://docs.nvidia.com/nsight-compute/"),
        ("Nsight Systems Documentation", "https://docs.nvidia.com/nsight-systems/"),
    ],
    7: [
        ("CMake Importing and Exporting Guide", "https://cmake.org/cmake/help/latest/guide/importing-exporting/index.html"),
        ("pybind11 Documentation", "https://pybind11.readthedocs.io/"),
        ("Python Packaging User Guide", "https://packaging.python.org/"),
    ],
    8: [
        ("Automatic Differentiation overview (PyTorch)", "https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html"),
        ("Programming Massively Parallel Processors", "https://www.elsevier.com/books/programming-massively-parallel-processors/kirk/978-0-323-91231-0"),
    ],
    9: [
        ("PyTorch Tutorials", "https://pytorch.org/tutorials/"),
        ("MNIST Database", "http://yann.lecun.com/exdb/mnist/"),
        ("Programming Massively Parallel Processors", "https://www.elsevier.com/books/programming-massively-parallel-processors/kirk/978-0-323-91231-0"),
    ],
    10: [
        ("CUDA C++ Programming Guide", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/"),
        ("CUDA Samples", "https://github.com/NVIDIA/cuda-samples"),
        ("GPU MODE lectures", "https://github.com/gpu-mode/lectures"),
    ],
}


def run_gh(args, *, check=True, retries=3):
    """Run gh without ever echoing environment credentials or command output on success."""
    for attempt in range(retries):
        result = subprocess.run(
            ["gh", *args], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=os.environ.copy(),
        )
        if result.returncode == 0 or not check:
            return result
        message = (result.stderr + result.stdout).lower()
        if any(token in message for token in ("secondary rate limit", "rate limit exceeded", "http 429")):
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt * 5, 30))
                continue
        raise RuntimeError(f"gh {' '.join(args[:3])} failed (exit {result.returncode}): "
                           f"{result.stderr.strip() or result.stdout.strip()}")
    raise RuntimeError("GitHub rate limit retry budget exhausted.")


def gh_json(args):
    return json.loads(run_gh(args).stdout or "null")


def api_pages(endpoint):
    pages = gh_json(["api", "--paginate", "--slurp", endpoint])
    return [item for page in pages for item in page]


def task_dependencies(task_id, issue_urls):
    prereqs = DEPENDENCIES.get(task_id, [])
    if not prereqs:
        return "None; this task has no roadmap prerequisites."
    return ", ".join(
        f"[{dep}]({issue_urls[dep]})" if dep in issue_urls else dep
        for dep in prereqs
    )


def issue_body(task, issue_urls):
    phase = task["phase"]
    task_id = task["id"]
    dep_ids = DEPENDENCIES.get(task_id, [])
    title = task["title"]
    prereqs = task_dependencies(task_id, issue_urls)
    learning = f"After completing this task, the developer should be able to {task['learning'][0].lower() + task['learning'][1:]}"
    resources = "\n".join(f"- [{name}]({url})" for name, url in PHASE_RESOURCES[phase["id"]])
    files = suggested_files(task)
    if task["kind"] == "research":
        implementation = (
            f"- [ ] Investigate **{title}** using a focused explanation, paper/documentation review, "
            "or a controlled experiment appropriate to the task.\n"
            "- [ ] Record the question, assumptions, observations, and limitations; add a small "
            "demonstration only when it helps validate the findings.\n"
            "- [ ] Identify follow-up implementation implications without expanding this issue into "
            "unrelated implementation work."
        )
        acceptance = (
            f"- [ ] The investigation of **{title.lower()}** answers a specific technical question.\n"
            "- [ ] Evidence, assumptions, environment, and limitations are documented and reproducible "
            "where measurements are involved.\n"
            "- [ ] Relevant tests or a small demonstration support any behavioral claims."
        )
    else:
        implementation = (
            f"- [ ] Implement the focused behavior described by **{title}** without adding unrelated "
            "framework layers.\n"
            "- [ ] Handle relevant boundary conditions and report failures explicitly.\n"
            "- [ ] Document key design choices and concepts learned."
        )
        acceptance = (
            f"- [ ] The **{title.lower()}** behavior is implemented with a clear, documented contract.\n"
            "- [ ] Normal inputs and at least one meaningful boundary/error case are covered.\n"
            "- [ ] The implementation remains consistent with CudaCore's CPU-only support and CUDA 12.9 / "
            "SM 6.1 baseline where applicable.\n"
            "- [ ] Relevant tests pass and documentation reflects actual support."
        )
    performance = ""
    if any(word in title.lower() for word in ("benchmark", "performance", "bandwidth", "overhead",
                                                "block size", "optimize", "optimization", "profile",
                                                "profiling", "coalescing", "occupancy",
                                                "arithmetic intensity", "bank conflict", "fusion")):
        performance = (
            "\n## Benchmarking Requirements\n\n"
            "- Compare against a clearly identified baseline using repeatable warm-up and timing.\n"
            "- Report device, driver/toolkit, build mode, input sizes, and whether transfers are included.\n"
            "- Include correctness results and do not claim unmeasured speedups.\n"
        )
    return f"""## Objective

{title}. This task contributes to Phase {phase['id']} and the {phase['name']} milestone.

## Learning Objectives

- {learning}
- Connect the implementation to the phase goal: {phase['objectives']}

## Background

{phase['description']} This task focuses specifically on **{title.lower()}**. Use the learning objectives to explain the relevant execution, data, and correctness trade-offs in your implementation notes. Treat the CPU implementation or a small hand-worked example as a reference where appropriate; do not rely on an external framework to perform an algorithm this issue asks you to implement.

## Prerequisites

- {prereqs}
- Familiarity with the repository's current build and contribution instructions.

## Implementation Tasks

- [ ] Read the prerequisite work and identify the assumptions this task depends on.
{implementation}

## Suggested Files

{files}

## Acceptance Criteria

{acceptance}

## Testing Requirements

- [ ] Add or update focused correctness tests, including boundary cases.
- [ ] Run the relevant CTest preset and report the exact command and result.
- [ ] If GPU execution is required but unavailable, state that it was not validated on hardware; do not claim CPU-only tests validate GPU execution.
{performance}
## Learning Resources

{resources}

## Metadata

- **Phase:** Phase {phase['id']} — {phase['name']}
- **Target version:** {phase['version']}
- **Difficulty:** {task['difficulty']}
- **Estimated effort:** {task['effort']}
- **Dependencies:** {", ".join(dep_ids) if dep_ids else "None"}
"""


def suggested_files(task):
    task_id = task["id"]
    phase_id = task["phase"]["id"]
    custom = {
        "P0-01": ["CMakeLists.txt", "CMakePresets.json", "README.md"],
        "P0-02": ["docs/GETTING_STARTED.md"],
        "P0-03": ["docs/GETTING_STARTED.md", "docs/ARCHITECTURE.md"],
        "P0-04": ["examples/hello_cuda.cu", "docs/GETTING_STARTED.md"],
        "P0-05": ["include/cudacore/device.hpp", "src/device.cu", "tests/test_device.cpp"],
        "P0-06": ["src/device.cu", "examples/hello_cuda.cu"],
        "P0-07": ["CMakePresets.json", ".github/workflows/ci.yml"],
        "P1-03": ["include/cudacore/vector.hpp", "src/vector.cpp", "tests/test_vector.cpp"],
        "P1-09": ["benchmarks/README.md", "benchmarks/vector_add.cpp"],
        "P1-10": ["benchmarks/README.md", "benchmarks/vector_add.cu"],
    }
    if task_id in custom:
        return "Potential files (create only when needed): " + ", ".join(f"`{path}`" for path in custom[task_id]) + "."
    if phase_id == 1:
        paths = ["include/cudacore/vector.hpp", "src/vector.cpp", "src/vector.cu", "tests/test_vector.cpp"]
    elif phase_id == 2:
        paths = ["include/cudacore/algorithms.hpp", "src/algorithms.cu", "tests/test_algorithms.cpp"]
    elif phase_id == 3:
        paths = ["include/cudacore/device_buffer.hpp", "src/device_buffer.cu", "tests/test_device_buffer.cpp"]
    elif phase_id == 4:
        paths = ["include/cudacore/matrix.hpp", "src/matrix.cpp", "src/matrix.cu", "tests/test_matrix.cpp"]
    elif phase_id == 5:
        paths = ["include/cudacore/tensor.hpp", "src/tensor.cpp", "src/tensor.cu", "tests/test_tensor.cpp"]
    elif phase_id == 6:
        paths = ["benchmarks/README.md", "benchmarks/", "tests/"]
    elif phase_id == 7:
        paths = ["include/cudacore/", "python/", "tests/python/"]
    elif phase_id == 8:
        paths = ["include/cudacore/autograd.hpp", "src/autograd.cpp", "tests/test_autograd.cpp"]
    elif phase_id == 9:
        paths = ["include/cudacore/nn/", "src/nn/", "tests/nn/"]
    else:
        paths = ["examples/", "docs/"]
    return "Potential files (create only when needed): " + ", ".join(f"`{path}`" for path in paths) + "."


def render_roadmap(issue_urls=None):
    issue_urls = issue_urls or {}
    lines = [
        "# Development Roadmap", "",
        "This roadmap tracks the complete learning path. Tasks are deliberately small and should be completed when their concepts are understood, not to meet arbitrary dates. GitHub Issues are the actionable source for each task; the initializer links them here after creation.", "",
        "> The specification's task list contains **122 identifiers** (P0-01 through P10-14), although it describes the total as 120. All listed identifiers are retained here.", "",
        "Phases 1-9 have an approximate combined estimate of **32 weeks**; this is a planning estimate, not a deadline. Phase 0 is setup and Phase 10 is optional long-term work.", "",
        "## Planned release sequence", "",
        "| Milestone | Target version | Status |", "|---|---:|---|",
    ]
    for phase in PHASES:
        lines.append(f"| Phase {phase['id']} — {phase['name']} | {phase['version']} | Planned |")
    for phase in PHASES:
        lines.extend(["", f"## Phase {phase['id']} — {phase['name']} ({phase['version']}; {phase['duration']})", "",
                      phase["description"], "",
                      f"**Learning objectives:** {phase['objectives']}", "",
                      f"**Prerequisites:** {phase['prerequisites']}", "",
                      "| Task | Learning objective | Implementation objective | Dependencies | Completion criteria | Issue |",
                      "|---|---|---|---|---|---|"])
        for task in (item for item in TASKS if item["phase"]["id"] == phase["id"]):
            url = issue_urls.get(task["id"])
            issue = f"[{task['id']}]({url})" if url else f"`{task['id']}` (issue not linked yet)"
            deps = ", ".join(DEPENDENCIES.get(task["id"], [])) or "None"
            completion = task_completion(task)
            lines.append(
                f"| [ ] **{task['title']}** (`{task['id']}`) | {task['learning']} | "
                f"{implementation_objective(task)} | {deps} | {completion} | {issue} |"
            )
        lines.extend(["", f"**Completion criteria:** {phase['completion']}", ""])
    lines.extend([
        "## Selecting and completing a task", "",
        "Check prerequisites before starting. Pick one issue, work through its implementation checklist, add focused correctness tests, explain the concepts learned, and report actual validation. Mark a roadmap checkbox only when the corresponding issue is complete and verified. CUDA hardware validation must be reported separately from CPU-only tests.", "",
        "Issue and milestone creation is idempotent. From a repository checkout, preview the resources with `python scripts/init-github-project.py --dry-run`; apply them with `python scripts/init-github-project.py --apply` after authenticating the GitHub CLI.", "",
        "## GitHub Project setup", "",
        "The personal project is `CudaCore — Development Roadmap`. The initializer creates or reuses it, links the repository, adds issues, and configures supported fields. Project operations require GitHub CLI project authorization; if unavailable, run `gh auth refresh -s project` and rerun the initializer. If the current token is an installation token that cannot refresh scopes, authenticate `gh` with an account that has project write access. Never put credentials in the repository.", "",
        "If project views are not available through the installed `gh` CLI, open the project on GitHub and create: **Development Board** (Board view grouped by Status), **Roadmap** (Table grouped by Phase), **All Issues** (Table), and **Beginner Tasks** (Table filtered to Difficulty = beginner). Configure the Status field options as Backlog, Ready, In Progress, In Review, and Done. Keep only unblocked Phase 0 issues Ready; all future or prerequisite-blocked work remains Backlog. Do not mark work In Progress or Done unless it has actually started or is verified complete.", "",
    ])
    return "\n".join(lines)


def implementation_objective(task):
    title = task["title"]
    lower = title.lower()
    topic = lower.split(" ", 1)[1] if " " in lower else lower
    if lower.startswith(("understand ", "learn ")):
        return f"Study **{topic}** and explain the concepts with a small example or experiment."
    if lower.startswith("investigate "):
        return f"Investigate **{topic}**, gather evidence, and document conclusions and limitations."
    if lower.startswith(("analyze ", "compare ")):
        return f"Analyze **{topic}** using a suitable reference and report measured or reasoned conclusions."
    if lower.startswith("design "):
        return f"Specify **{topic}**, including data/layout choices, invariants, and observable behavior."
    if lower.startswith("install and configure "):
        return "Install and verify the host compiler, CUDA Toolkit, driver, and build tools; record their versions."
    if lower.startswith("initialize "):
        return "Create the minimal build, interface, tests, and contributor documentation needed to begin development."
    if lower.startswith("build and execute "):
        return "Configure, build, and run the CUDA example; report actual compiler and hardware validation."
    if lower.startswith("verify "):
        return "Query the device at runtime and validate its reported availability and compute capability."
    if lower.startswith("validate "):
        return "Configure and test CPU-only and CUDA-enabled builds, clearly separating unavailable checks."
    if lower.startswith("implement "):
        return f"Implement and test **{topic}** with documented inputs, outputs, and edge behavior."
    if lower.startswith(("create ", "add ")):
        return f"Add focused **{topic}** coverage or deliverables and verify them against stated acceptance criteria."
    if lower.startswith("test and benchmark "):
        return f"Test and measure **{topic}** against a correctness reference and reproducible baseline."
    if lower.startswith("evaluate "):
        return f"Evaluate **{topic}** on supported hardware/toolchains and document measured compatibility."
    if lower.startswith("improve "):
        return f"Improve **{topic}** based on observed contributor needs and verify the resulting instructions."
    if lower.startswith("experiment "):
        return f"Run controlled experiments for **{topic}** and document setup, observations, and limitations."
    if lower.startswith("establish "):
        return f"Establish **{topic}** with repeatable procedures and clearly recorded metadata."
    if lower.startswith("profile "):
        return f"Profile **{topic}** with tools compatible with the target GPU and document useful metrics."
    if lower.startswith("optimize "):
        return f"Measure and improve **{topic}** while retaining correctness and a documented baseline."
    if lower.startswith("formalize "):
        return f"Specify **{topic}** contracts, supported behavior, and compatibility expectations."
    if lower.startswith("integrate "):
        return f"Integrate **{topic}** with explicit build and ownership requirements."
    if lower.startswith("expose "):
        return f"Expose **{topic}** through the public API and test its no-device and error behavior."
    if lower.startswith("configure "):
        return f"Configure **{topic}** for repeatable builds and validation."
    if lower.startswith("prepare "):
        return f"Prepare **{topic}** using a release checklist and evidence of supported behavior."
    if lower.startswith("train "):
        return f"Train **{topic}** and report data, settings, validation, and measured outcomes."
    if lower.startswith("document "):
        return f"Document **{topic}** with setup, results, reproducibility details, and known limitations."
    return f"Deliver the task-specific outcome for **{title}** and verify it against the acceptance criteria."


def task_completion(task):
    task_id = task["id"]
    title = task["title"].lower()
    if task["kind"] == "research":
        return (
            f"Document findings for **{title}** with evidence, assumptions, and limitations; "
            "include a reproducible experiment when measurements are involved."
        )
    if task_id == "P0-02":
        return (
            "Confirm the compiler, Toolkit, driver, and host compiler are installed and compatible; "
            "record versions and demonstrate a configured build."
        )
    if task_id == "P0-04":
        return (
            "Build and run the CUDA example, verify launch and synchronization errors are checked, "
            "and explain that concurrent print order is unspecified."
        )
    if task_id == "P0-05":
        return (
            "Report device count and properties on a usable GPU; verify clear behavior when CUDA or "
            "a GPU is unavailable."
        )
    if task_id == "P0-07":
        return (
            "Pass the CPU-only build and tests; validate CUDA compilation/runtime only when tools and "
            "hardware are present, otherwise report those checks as skipped."
        )
    if "benchmark" in title or "performance" in title or "bandwidth" in title:
        return (
            f"Complete **{title}** with correctness evidence and reproducible measurements including "
            "hardware, software versions, and timing scope."
        )
    if "test" in title or "correctness" in title:
        return (
            f"Cover representative and boundary cases for **{title}** and show the relevant test "
            "suite passes."
        )
    if title.startswith("prepare "):
        return f"Complete a release checklist for **{title}** and verify all claimed support."
    if title.startswith("train "):
        return f"Run **{title}** reproducibly and document model settings, evaluation, and actual results."
    if title.startswith("improve "):
        return f"Verify **{title}** addresses a documented contributor need with accurate, usable guidance."
    return (
        f"Complete **{title}**, verify a representative input and a meaningful boundary/error case, "
        "and document supported behavior."
    )


def ensure_cli_and_repository():
    if shutil.which("gh") is None:
        raise RuntimeError("GitHub CLI 'gh' is not installed. Install it from https://cli.github.com/ and authenticate.")
    auth = run_gh(["auth", "status"], check=False)
    if auth.returncode != 0:
        raise RuntimeError("GitHub CLI is not authenticated. Run 'gh auth login' and retry.")
    repo = gh_json(["api", f"repos/{OWNER}/{REPO}"])
    if repo.get("full_name", "").lower() != f"{OWNER}/{REPO}".lower():
        raise RuntimeError(f"Authenticated GitHub repository check did not resolve to {OWNER}/{REPO}.")


def milestone_map():
    return {milestone["title"]: milestone for milestone in
            api_pages(f"repos/{OWNER}/{REPO}/milestones?state=all&per_page=100")}


def existing_task_issues():
    found = {}
    for issue in api_pages(f"repos/{OWNER}/{REPO}/issues?state=all&per_page=100"):
        if "pull_request" in issue:
            continue
        match = re.match(r"^\[(P\d+-\d+)\]", issue.get("title", ""))
        if match:
            found.setdefault(match.group(1), issue)
    return found


def ensure_milestones(apply, existing):
    result = dict(existing)
    for phase in PHASES:
        title = f"Phase {phase['id']} — {phase['name']}"
        if title in result:
            print(f"Milestone exists: {title}")
            continue
        description = (
            f"Learning: {phase['objectives']} Deliverables: {phase['deliverables']} "
            f"Prerequisites: {phase['prerequisites']} Target: {phase['version']}. "
            f"Complete when: {phase['completion']}"
        )
        if len(description) > 500:
            raise RuntimeError(f"Milestone description exceeds GitHub's 500-character limit: {title}")
        if not apply:
            print(f"Would create milestone: {title}")
            continue
        created = gh_json([
            "api", "-X", "POST", f"repos/{OWNER}/{REPO}/milestones",
            "-f", f"title={title}", "-f", f"description={description}",
        ])
        result[title] = created
        print(f"Created milestone: {title}")
    return result


def ensure_labels(apply, existing):
    existing_names = {item["name"] for item in existing}
    for name, (color, description) in LABELS.items():
        if name in existing_names:
            print(f"Label exists: {name}")
            continue
        if not apply:
            print(f"Would create label: {name}")
            continue
        gh_json([
            "api", "-X", "POST", f"repos/{OWNER}/{REPO}/labels",
            "-f", f"name={name}", "-f", f"color={color}", "-f", f"description={description}",
        ])
        existing_names.add(name)
        print(f"Created label: {name}")
    return existing_names


def ensure_issues(apply, milestones, labels, existing):
    urls = {task_id: issue["html_url"] for task_id, issue in existing.items()}
    created_count = 0
    existing_count = 0
    for task in TASKS:
        task_id = task["id"]
        if task_id in existing:
            existing_count += 1
            print(f"Issue exists: [{task_id}] {existing[task_id]['html_url']}")
            continue
        title = f"[{task_id}] {task['title']}"
        body = issue_body(task, urls)
        milestone_name = f"Phase {task['phase']['id']} — {task['phase']['name']}"
        if not apply:
            print(f"Would create issue: {title} (milestone: {milestone_name})")
            continue
        missing_labels = [name for name in task["labels"] if name not in labels]
        if missing_labels:
            raise RuntimeError(f"Cannot create {task_id}; required labels are missing: {missing_labels}")
        result = gh_json([
            "api", "-X", "POST", f"repos/{OWNER}/{REPO}/issues",
            "-f", f"title={title}", "-f", f"body={body}",
            "-F", f"milestone={milestones[milestone_name]['number']}",
            *[item for label in task["labels"] for item in ("-f", f"labels[]={label}")],
        ])
        urls[task_id] = result["html_url"]
        existing[task_id] = result
        created_count += 1
        print(f"Created issue: [{task_id}] {result['html_url']}")
    return urls, created_count, existing_count


def configure_project(apply, issue_urls, task_issues):
    if not apply:
        print(f"Would create or reuse project: {PROJECT_TITLE}")
        print("Would add all roadmap issues and configure project fields.")
        print("GitHub CLI does not expose project view creation; configure the four requested views in the web UI.")
        return None

    try:
        projects = gh_json(["project", "list", "--owner", OWNER, "--format", "json"])
        project_items = projects.get("projects", projects if isinstance(projects, list) else [])
        project = next((item for item in project_items if item.get("title") == PROJECT_TITLE), None)
        project_created = project is None
        if project is None:
            project = gh_json([
                "project", "create", "--owner", OWNER, "--title", PROJECT_TITLE, "--format", "json",
            ])
        number = project.get("number")
        if not number:
            raise RuntimeError("Project CLI response did not contain a project number.")
        url = project.get("url") or f"https://github.com/users/{OWNER}/projects/{number}"
        link_result = run_gh([
            "project", "link", str(number), "--owner", OWNER, "--repo", f"{OWNER}/{REPO}",
        ], check=False)
        if link_result.returncode != 0 and not any(
            phrase in (link_result.stderr + link_result.stdout).lower()
            for phrase in ("already linked", "already connected")
        ):
            raise RuntimeError(f"Could not link the repository to the project: "
                               f"{link_result.stderr.strip() or link_result.stdout.strip()}")

        fields_result = run_gh(["project", "field-list", str(number), "--owner", OWNER, "--format", "json"])
        fields_json = json.loads(fields_result.stdout or "[]")
        fields = fields_json.get("fields", fields_json if isinstance(fields_json, list) else [])
        field_names = {field.get("name") for field in fields}
        custom_fields = [
            ("Phase", "SINGLE_SELECT", [f"Phase {p['id']}" for p in PHASES]),
            ("Difficulty", "SINGLE_SELECT", ["beginner", "intermediate", "advanced"]),
            ("Priority", "SINGLE_SELECT", ["high", "medium", "low"]),
            ("Estimated Effort", "TEXT", None),
            ("Target Version", "TEXT", None),
        ]
        for name, data_type, options in custom_fields:
            if name in field_names:
                continue
            args = ["project", "field-create", str(number), "--owner", OWNER, "--name", name,
                    "--data-type", data_type]
            if options:
                args.extend(["--single-select-options", ",".join(options)])
            run_gh(args)
            print(f"Created project field: {name}")

        item_list_result = run_gh(
            ["project", "item-list", str(number), "--owner", OWNER, "--limit", "1000", "--format", "json"]
        )
        item_data = json.loads(item_list_result.stdout or "[]")
        project_items = item_data.get("items", item_data.get("projectItems", [])) if isinstance(item_data, dict) else item_data
        existing_urls = set()
        for item in project_items:
            content = item.get("content", item)
            if isinstance(content, dict):
                for key in ("url", "html_url"):
                    if content.get(key):
                        existing_urls.add(content[key])

        fields_result = run_gh(["project", "field-list", str(number), "--owner", OWNER, "--format", "json"])
        fields_json = json.loads(fields_result.stdout or "[]")
        fields = fields_json.get("fields", fields_json if isinstance(fields_json, list) else [])
        status_field = next((field for field in fields if field.get("name") == "Status"), None)
        status_options = {
            option.get("name") if isinstance(option, dict) else option
            for option in (status_field or {}).get("options", [])
        }

        for task in TASKS:
            issue = task_issues.get(task["id"])
            if not issue:
                continue
            issue_url = issue.get("html_url") or issue_urls.get(task["id"])
            if not issue_url:
                continue
            if issue_url not in existing_urls:
                run_gh(["project", "item-add", str(number), "--owner", OWNER, "--url", issue_url])
                existing_urls.add(issue_url)
            desired_status = (
                "Ready" if task["phase"]["id"] == 0 and not DEPENDENCIES.get(task["id"])
                else "Backlog"
            )
            if desired_status in status_options:
                status_result = run_gh([
                    "project", "item-edit", str(number), "--owner", OWNER, "--url", issue_url,
                    "--field", "Status", "--value", desired_status,
                ], check=False)
                if status_result.returncode != 0:
                    print(f"Could not set project status for {task['id']}: "
                          f"{status_result.stderr.strip()}", file=sys.stderr)
            for field, value in (
                ("Phase", f"Phase {task['phase']['id']}"),
                ("Difficulty", task["difficulty"]),
                ("Priority", task["priority"]),
            ):
                if field in field_names:
                    run_gh([
                        "project", "item-edit", str(number), "--owner", OWNER, "--url", issue_url,
                        "--field", field, "--value", value,
                    ])
            for field, value in (
                ("Estimated Effort", task["effort"]),
                ("Target Version", task["phase"]["version"]),
            ):
                if field in field_names:
                    run_gh([
                        "project", "item-edit", str(number), "--owner", OWNER, "--url", issue_url,
                        "--field", field, "--text", value,
                    ])
        print(f"Project {'created' if project_created else 'reused'}: {url}")
        if not {"Backlog", "Ready", "In Progress", "In Review", "Done"}.issubset(status_options):
            print("Add the missing Status options in the project UI before assigning roadmap statuses: "
                  "Backlog, Ready, In Progress, In Review, Done.")
        print("Project views are not configurable through the gh project CLI. In the project UI, create:")
        print("  Development Board (Board, grouped by Status)")
        print("  Roadmap (Table, grouped by Phase)")
        print("  All Issues (Table)")
        print("  Beginner Tasks (Table, filter Difficulty is beginner)")
        return url
    except (RuntimeError, json.JSONDecodeError) as error:
        print(f"Project setup blocked or incomplete: {error}", file=sys.stderr)
        print("Issues and milestones already created are preserved. Authenticate a token with project scope, then rerun --apply.", file=sys.stderr)
        print("Run: gh auth refresh -s project", file=sys.stderr)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview without making GitHub changes (default).")
    mode.add_argument("--apply", action="store_true", help="Create missing GitHub resources.")
    args = parser.parse_args()
    apply = args.apply

    if len(TASKS) != len({task["id"] for task in TASKS}):
        raise RuntimeError("Roadmap task identifiers are not unique.")
    if len(TASKS) != 122:
        raise RuntimeError(f"Expected 122 listed task identifiers; found {len(TASKS)}.")

    ensure_cli_and_repository()
    milestones_before = milestone_map()
    labels_before = api_pages(f"repos/{OWNER}/{REPO}/labels?per_page=100")
    issues_before = existing_task_issues()

    print(f"Mode: {'APPLY' if apply else 'DRY RUN'}")
    print(f"Tasks in supplied roadmap: {len(TASKS)}; phases/milestones: {len(PHASES)}")
    print(f"Matching existing issues: {len(issues_before)}")
    milestones = ensure_milestones(apply, milestones_before)
    labels = ensure_labels(apply, labels_before)
    issue_urls, created_count, existing_count = ensure_issues(
        apply, milestones, labels, issues_before
    )
    if apply:
        ROADMAP_PATH.write_text(render_roadmap(issue_urls), encoding="utf-8")
        print(f"Updated roadmap issue links: {ROADMAP_PATH.relative_to(ROOT)}")
    project_url = configure_project(apply, issue_urls, issues_before)

    print("\nSummary")
    print(f"  Issues created: {created_count}; already existed: {existing_count}")
    milestone_created_count = (
        sum(1 for phase in PHASES
            if f"Phase {phase['id']} — {phase['name']}" not in milestones_before)
        if apply else 0
    )
    existing_label_names = {item["name"] for item in labels_before}
    label_created_count = sum(1 for name in LABELS if name not in existing_label_names) if apply else 0
    print(f"  Milestones created: {milestone_created_count}")
    print(f"  Milestones already existed: {len(milestones_before)}")
    print(f"  Labels created: {label_created_count}; already existed: {len(LABELS) - label_created_count if apply else len(existing_label_names & set(LABELS))}")
    if not apply:
        print("  No GitHub resources or local files were changed.")
        print("  To create missing resources: python scripts/init-github-project.py --apply")
    elif project_url is None:
        print("  Project setup remains incomplete; rerun --apply after resolving the project permission issue.")
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
