# Rust Core + Python Bindings Design Plan

Purpose
- Define a Rust-first execution core with Python bindings to power the differentiable logic engine, while preserving PyTorch-first UX and autograd compatibility.
- Improve performance and safety for critical kernels (fixed-point solver, typed sparse joins, LSE aggregations) and pave a path to zero-copy and GPU later.
- Integrate cleanly into the existing docs and roadmap: see [docs/architecture.md](docs/architecture.md), [plan.md](plan.md), [paper.md](paper.md).

Guiding principles
- Keep PyTorch the primary user surface; Rust is an internal acceleration and safety layer.
- Stage complexity: CPU first with PyO3 and NumPy interop, then zero-copy, then GPU/ATen where justified.
- Preserve verification-first posture: numerical parity, monotonicity, convergence, and gradient correctness must hold across Rust and Python backends.

Layered architecture
- Python orchestration and autograd
  - Engines, IR lowering, configuration, proofs, and tests remain in Python initially.
  - Custom autograd.Function wrappers delegate forward/backward to Rust for selected ops.
- Rust core
  - Deterministic, parallelized CPU kernels for semiring ops, quantifiers, typed joins, solvers (Anderson, CG), and VJP/JVP operators.
  - Designed for no-unsafe or minimal-unsafe code blocks; explicit invariants and property tests.
- Optional future ATen/CUDA path
  - For GPU, prefer PyTorch custom ops in C++/CUDA and optionally call Rust as orchestration if needed.
  - Only proceed after CPU parity and clear performance wins.

Crate and package layout
- Rust workspace
  - crates/neurosym-core
    - Core algorithms and data structures (semiring ops, stabilized LSE, typed sparse joins, fixed-point solver, CG, Anderson).
    - Dependencies: ndarray, sprs, nalgebra, num-traits, rayon, approx, thiserror, proptest (dev).
  - crates/neurosym-ffi
    - PyO3 bindings exporting a Python extension module neurosym_rust.
    - Dependencies: pyo3, numpy, pyo3-log.
  - benches/
    - Criterion benchmarks for kernels and solvers.
  - tests/
    - Rust unit/property tests.
- Python repo additions
  - [src/neurosym/rust/__init__.py](src/neurosym/rust/__init__.py)
  - [src/neurosym/rust/wrappers.py](src/neurosym/rust/wrappers.py)
  - [pyproject.toml](pyproject.toml) configured with maturin for building neurosym_rust.
  - CI for building wheels on macOS and Linux; Windows optional phase two.

FFI boundary and memory semantics
- Phase RC1 (CPU, safe and simple)
  - Accept NumPy arrays via PyO3 numpy crate (PyReadonlyArray1/2/3) and return new arrays.
  - Python wrappers convert between torch.Tensor and NumPy via .detach().cpu().contiguous().numpy() (copy).
  - Trade-off: copies on the boundary; simpler correctness and CI bring-up.
- Phase RC2 (zero-copy CPU where feasible)
  - Use buffer protocols and memoryviews for contiguous CPU float arrays.
  - Investigate DLPack bridge; adopt only if stable end-to-end with Rust ecosystem.
- Phase RC3 (GPU)
  - Prefer PyTorch C++/CUDA custom ops for GPU and call into Rust for non-kernel control flow if needed.
  - Alternatively, research libtorch+tch interop where it can safely share storage with Python Tensors.

Autograd integration strategy
- Wrap Rust functions with torch.autograd.Function in Python
  - Forward: call into neurosym_rust.* routines; save minimal ctx for backward (inputs, intermediates, solver metadata).
  - Backward: delegate VJP computation to Rust kernels that compute vector-Jacobian products without building full Jacobians.
- Targets for custom Functions
  - LSEFunction: stabilized LSE aggregation and gradient.
  - ProbSumFunction and ProductFunction: semiring ops; gradients are simple and can be done in Python initially.
  - JoinFunction: typed sparse joins; backward distributes upstream gradients across inputs with type-aware scatter-add.
  - FixedPointEquilibriumFunction: implicit differentiation; backward solves (I − J_f(X*)^T) λ = dL/dX* for λ and computes parameter gradients.
- Python files hosting autograd wrappers
  - [src/neurosym/logic/quantifiers.py](src/neurosym/logic/quantifiers.py)
  - [src/neurosym/kernels/dense.py](src/neurosym/kernels/dense.py)
  - [src/neurosym/kernels/sparse.py](src/neurosym/kernels/sparse.py)
  - [src/neurosym/engine/implicit.py](src/neurosym/engine/implicit.py)

Operations implemented in Rust (RC1)
- Semiring connectives
  - product, probabilistic sum with clamping to [0,1] and eps protections.
- Quantifiers
  - LSE with temperature; numerically stable implementation using max-shift; softmax gradient support.
- Typed joins (sparse)
  - COO/CSR support with typed block metadata; batched joins with parallel iterators.
- Fixed-point solvers
  - Forward: damped fixed-point iteration and Anderson acceleration with configurable history and regularization.
  - Backward: implicit VJP solve using conjugate gradient and JVP/VJP closures supplied by neurosym-core.

Typed sparse joins: representation and algorithm
- Data model
  - Use sprs for CSR/COO; indices are usize; values are f32.
  - Typed blocks ensure matrices have compatible shapes (e.g., Person×Person).
- Execution
  - Precompute typed layouts and block partitions from Python-side domain registry [src/neurosym/data/types.py](src/neurosym/data/types.py).
  - Sparse-sparse matmul for joins; sparse-dense fallback if density crosses threshold.
  - Parallelize by block and row ranges with rayon; ensure deterministic reduction where required for tests.

Implicit differentiation details
- Fixed-point equation
  - Solve X* = f(X*, θ); forward returns X* and minimal aux data (residual norms, iteration count).
- Backward pass
  - Given dL/dX*, compute λ from (I − J_f(X*)^T) λ = dL/dX* using CG with tolerance and iteration caps.
  - Compute parameter gradients as λ^T · ∂f/∂θ using JVP/VJP routines for f.
- JVP/VJP implementations
  - Provide closures over rule applications and semiring ops; avoid materializing dense Jacobians.
  - Validate with parity tests against deep unrolling in Python engine [src/neurosym/engine/unrolled.py](src/neurosym/engine/unrolled.py).

Packaging and build system
- Build backend
  - Use maturin with PEP 517 in [pyproject.toml](pyproject.toml) to build neurosym_rust.
- Crate features
  - default: cpu
  - optional: parallel (rayon), logging, experimental_dlpack (off by default).
- Python packaging
  - neurosym (Python package) depends optionally on neurosym_rust; pure-Python fallback for environments where native wheels unavailable.
- Versioning
  - Align neurosym_rust crate and Python package versioning; semantic versioning with synchronized changelog.

CI and multi-platform wheels
- GitHub Actions
  - Build and test Rust crates on stable macOS and Ubuntu.
  - Build Python wheels via maturin for CPython 3.10–3.12 on macOS x86_64/arm64 and manylinux x86_64.
  - Run pytest with both pure-Python and Rust-accelerated paths; publish artifacts.
- Determinism
  - Pin compiler versions where feasible; enable deterministic flags and assert reproducibility in tests.

Testing and verification plan
- Rust unit tests (crates/neurosym-core/tests)
  - Numerical stability of LSE, monotonicity under semiring ops, solver convergence on toy systems.
- Property-based tests (proptest)
  - Semiring algebra laws (associativity, commutativity within tolerance), boundedness of outputs, convergence within caps.
- Python parity tests
  - Dense↔sparse parity [tests/test_sparse_dense_parity.py](tests/test_sparse_dense_parity.py).
  - Unrolled vs implicit engines [tests/test_implicit_gradients.py](tests/test_implicit_gradients.py).
  - Gradcheck for autograd Functions [tests/test_gradcheck_unrolled.py](tests/test_gradcheck_unrolled.py).
- Differential testing
  - Run the same programs through pure-Python kernels and Rust kernels; assert agreement within ε in CI.

Benchmarks
- Rust criterion benchmarks
  - LSE aggregation, typed joins over varying sparsity and block sizes, Anderson iterations and CG solves.
- Python microbenchmarks
  - End-to-end step timing for unrolled vs implicit with and without Rust.
- Reporting
  - Commit benchmark summaries under [configs/benchmarks/](configs/benchmarks/); track regressions.

Security and safety
- Minimal unsafe; audit any unsafe blocks and justify with comments and tests.
- Input validation at FFI boundary; reject non-contiguous or unsupported dtypes in RC1.
- Panic to Python exceptions mapping with thiserror and PyErr conversions.

Roadmap and milestones (Rust-focused)
- RC0 (infrastructure)
  - Initialize crates, maturin build, CI for wheels, smoke tests from Python.
- RC1 (CPU kernels and solvers)
  - Implement semiring ops, stabilized LSE, typed sparse joins, damped+Anderson solver; Python wrappers in [src/neurosym/rust/wrappers.py](src/neurosym/rust/wrappers.py).
  - Integrate autograd Functions for LSE and joins; parity tests passing.
- RC2 (implicit differentiation)
  - Implement VJP solve; wire FixedPointEquilibriumFunction backward in [src/neurosym/engine/implicit.py](src/neurosym/engine/implicit.py).
  - Cross-check against deep unrolling; gradient checks pass within tolerance.
- RC3 (zero-copy and portability)
  - Explore zero-copy for CPU via memoryviews; pilot DLPack path if feasible and safe.
  - Evaluate GPU path via C++/CUDA custom ops; keep optional and feature-flagged.

Repository structure updates
- New directories/files
  - crates/neurosym-core
  - crates/neurosym-ffi
  - [src/neurosym/rust/](src/neurosym/rust/)
  - [pyproject.toml](pyproject.toml) updated to include maturin
  - [.github/workflows/ci.yml](.github/workflows/ci.yml) extended to build wheels
- Documentation
  - Reference this plan from [docs/architecture.md](docs/architecture.md) and [plan.md](plan.md); add developer notes under docs/rust-core.md (this file).

Acceptance criteria
- Functional parity
  - Rust-accelerated paths produce the same outputs (within ε) as Python reference for all MVP tests.
- Performance
  - 2–5× speedup on typed sparse joins at moderate sparsity and 20–40% faster stabilized LSE over large domains on CPU.
- Stability and correctness
  - Solver convergence equal or better than Python baseline; monotonicity and gradient tests green.
- Packaging
  - Wheels available for macOS and manylinux for CPython 3.10–3.12; import neurosym_rust succeeds in a clean environment.

Risks and mitigations
- Zero-copy complexity
  - Start with copies; introduce zero-copy only where measurable gains justify complexity.
- GPU integration
  - Defer to PyTorch C++/CUDA custom ops to keep the Rust layer focused on CPU and control flow.
- Numerical drift
  - Strict tolerances and property tests; use approx crate and consistent eps/clamping policy shared with Python.
- Maintenance burden
  - Keep a narrow, stable FFI surface; generate API docs and examples; gate features behind flags.

Initial Python API surface (wrappers)
- neurosym.rust.lse(x: Tensor, tau: float) -> Tensor
- neurosym.rust.prob_sum(a: Tensor, b: Tensor) -> Tensor
- neurosym.rust.product(a: Tensor, b: Tensor) -> Tensor
- neurosym.rust.typed_join_sparse(a_idx, a_val, b_idx, b_val, shapes, types) -> (idx, val)
- neurosym.rust.fixed_point_forward(state, params, cfg) -> (state, meta)
- neurosym.rust.fixed_point_vjp(state, params, vjp_seed, cfg) -> (grad_state, grad_params)
- These are wrapped inside autograd Functions in [src/neurosym/logic/quantifiers.py](src/neurosym/logic/quantifiers.py), [src/neurosym/kernels/sparse.py](src/neurosym/kernels/sparse.py), and [src/neurosym/engine/implicit.py](src/neurosym/engine/implicit.py).

Work breakdown additions to TODO (to be added)
- Create crates and maturin config; add CI jobs for building wheels.
- Implement RC1 kernels and wrappers; wire autograd Functions; parity tests.
- Implement RC2 implicit VJP and integrate backward; gradient checks.
- Explore zero-copy in RC3; document GPU path decision memo.

References
- PyO3 and maturin docs for building Python extensions in Rust.
- sprs and ndarray for sparse and dense representations.
- nalgebra and rayon for linear algebra and parallelism.
- PyTorch custom autograd and extension docs for integration patterns.

End of plan.