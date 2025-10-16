# Changelog

## v0.1.0 (2025-10-15)
### Added
- Differentiable Datalog-style MVP with semiring connectives and soft quantifiers
- Unrolled and implicit fixed-point engines with tests (monotonicity, gradcheck, parity)
- Dense and typed-sparse kernels with selector; optional Rust-accelerated backend
- Proof tracer with stable hashing and replay
- Perception adapters and end-to-end notebook
- Soft unification prototype; differentiable e-graphs (exploratory)
- Causal do-operators (interventions)
- Benchmarks harness; developer docs (MkDocs)

### Notes
- Default backend remains Python with autograd; Rust path is forward-only

## v0.1.0 (unreleased)
- MVP differentiable logic primitives (semiring, quantifiers)
- UnrolledEngine with fixed-point convergence
- Rust RC0 stabilized LSE and Python autograd wrapper
- CI for tests and wheel builds
