Title: Kernel Selection: Dense, Sparse, and Rust Acceleration

Kernels
- Dense composition: [python.compose_binary_dense()](src/neurosym/kernels/dense.py:18)
- Sparse composition: [python.compose_binary_sparse()](src/neurosym/kernels/sparse.py:24)
- Rust acceleration entry point: [docs/rust-core.md](docs/rust-core.md:1), [src/neurosym/kernels/rust_accel.py](src/neurosym/kernels/rust_accel.py:1)

Stability and Clamping
- EPS defaults in [python.EPS_DEFAULT](src/neurosym/kernels/dense.py:10) and [python.EPS_DEFAULT](src/neurosym/kernels/sparse.py:10)
- Numeric stability via log1p/expm1 patterns in aggregations.

Selection Guidance
- Dense for small/mid N with moderate density.
- Sparse for large N with structured sparsity in relations.

Integration Notes
- Interoperates with fixed-point update in [python.ImplicitEngine._apply_once_static()](src/neurosym/engine/implicit.py:337) and convergence controls in [python.ImplicitEngine](src/neurosym/engine/implicit.py:292).
