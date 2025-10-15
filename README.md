# NeuroSym: Differentiable Neuro-Symbolic Reasoning Scaffold

This repository provides a PyTorch-first developer experience with a Rust-accelerated core for critical kernels (e.g., stabilized LogSumExp, typed sparse joins, fixed-point solvers).

Quick start (development)
1) Ensure Python 3.10+ and Rust (stable) are installed.
2) Install maturin:
   pip install -U maturin
3) Build and install the Rust extension into your environment:
   maturin develop -m crates/neurosym-ffi/Cargo.toml
4) Run tests:
   pytest -q

Notes
- The Python package lives under ./src; the Rust extension crate is ./crates/neurosym-ffi exposing the module neurosym_rust.
- The initial RC0 exposes a stabilized LSE in Rust with a Python wrapper; more kernels follow per the roadmap in docs/rust-core.md.
