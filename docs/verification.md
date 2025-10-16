# Verification and Test Strategy

This project emphasizes correctness and reproducibility with a CPU-first verification plan spanning symbolic, differentiable, and systems aspects. Tests live under [tests/](tests:1) and are designed to be fast and deterministic.

## Test matrix (high-level)
- Monotonicity of inference over semirings.
- Quantifier consistency (∀/∃ semantics and reduction to ground cases).
- Gradient correctness:
  - Autograd gradcheck for unrolled engine.
  - Implicit differentiation checks for implicit engine.
- Fixed-point convergence and diagnostics.
- Parity (result equivalence) across:
  - Dense vs Sparse kernels.
  - Unrolled vs Implicit engines.
- Proof integrity (trace and replay).
- Adapter gradient flow (perception bridge).
- Soft unification semantics.
- Rust parity tests for accelerated paths (FFI/wrappers).
- E-Graph engine semantic checks.

Representative tests:
- [tests/test_monotonicity.py](tests/test_monotonicity.py:1)
- [tests/test_quantifiers.py](tests/test_quantifiers.py:1)
- [tests/test_gradcheck_unrolled.py](tests/test_gradcheck_unrolled.py:1)
- [tests/test_implicit_gradients.py](tests/test_implicit_gradients.py:1)
- [tests/test_fixed_point_convergence.py](tests/test_fixed_point_convergence.py:1)
- [tests/test_sparse_dense_parity.py](tests/test_sparse_dense_parity.py:1)
- [tests/test_proof_replay.py](tests/test_proof_replay.py:1)
- [tests/test_perception_adapters.py](tests/test_perception_adapters.py:1)
- [tests/test_soft_unification.py](tests/test_soft_unification.py:1)
- [tests/test_rust_parity.py](tests/test_rust_parity.py:1)
- [tests/test_egraph.py](tests/test_egraph.py:1)

---

## Monotonicity

File: [tests/test_monotonicity.py](tests/test_monotonicity.py:1)

- Ensures program evaluation is monotone w.r.t. fact strengths under the target semiring.
- Perturbations to base facts must not decrease derived predicate scores.
- Guards against non-monotone numerical errors in kernels.

---

## Quantifier consistency

File: [tests/test_quantifiers.py](tests/test_quantifiers.py:1)

- Checks that ∀/∃ quantifiers align with intended aggregations and reduce to ground cases when domains are singleton or empty.
- Confirms shape- and axis-consistent aggregation behavior within the logic program.

---

## Gradient correctness

Files:
- [tests/test_gradcheck_unrolled.py](tests/test_gradcheck_unrolled.py:1)
- [tests/test_implicit_gradients.py](tests/test_implicit_gradients.py:1)

- Unrolled engine is validated via PyTorch gradcheck (double precision, small eps).
- Implicit engine is validated via comparing analytic implicit grads vs finite differences or unrolled references where applicable.
- Use float64 where possible; ensure numerically stable tolerances and seed control.

---

## Fixed-point convergence

File: [tests/test_fixed_point_convergence.py](tests/test_fixed_point_convergence.py:1)

- Verifies convergence under bounded steps and tolerance.
- Engines expose `last_stats` with diagnostics to aid inspection:
  - iterations, converged, residual, tol
  - solver details (e.g., anderson parameters; linear solver method and tolerances)
- Example fields (populated when available):
  - `iterations`, `converged`, `residual`, `tol`
  - `solver`, `anderson_m`, `anderson_damping`
  - `lin_solve`, `max_lin_iters`, `lin_tol`, `lin_damping`
  - `kernel_selection`, `sparse_threshold`

These fields are set by both the unrolled and implicit engines when relevant and can be surfaced in benchmarks and tests.

---

## Parity checks

Files:
- [tests/test_sparse_dense_parity.py](tests/test_sparse_dense_parity.py:1)
- [tests/test_implicit_gradients.py](tests/test_implicit_gradients.py:1)

- Dense vs Sparse kernels must agree within tolerance on identical randomized inputs.
- Unrolled vs Implicit engines must produce consistent forward values and, where defined, similar gradients.

---

## Proof integrity

File: [tests/test_proof_replay.py](tests/test_proof_replay.py:1)

- Validates that trace instrumentation produces a replayable proof and that replay matches original inference.
- Guards the soundness of tracer semantics and edge annotations.

---

## Adapter gradient flow

File: [tests/test_perception_adapters.py](tests/test_perception_adapters.py:1)

- Ensures classification and relation adapters propagate gradients into parameters and upstream tensors.
- Confirms no detached paths in the perception bridge.

---

## Soft unification

File: [tests/test_soft_unification.py](tests/test_soft_unification.py:1)

- Validates soft unifier similarity scores and consistency across argument permutations and symmetry constraints.
- Confirms stability of unification under small perturbations.

---

## Rust parity

File: [tests/test_rust_parity.py](tests/test_rust_parity.py:1)

- Confirms Rust-accelerated kernels (when enabled via FFI) match Python reference implementations.
- Checks shape, dtype, and numerical parity within stable tolerances.

---

## E-Graphs engine checks

File: [tests/test_egraph.py](tests/test_egraph.py:1)

- Ensures rewrite rules preserve program semantics where required and reach expected normal forms.
- Validates engine invariants (e.g., congruence closure properties).

---

## Practical guidance

- Determinism: tests seed random sources; prefer CPU default unless GPU is explicitly needed.
- Tolerances: prefer relative tolerances for parity checks; tighten during regressions to catch drift.
- Debug tooling: leverage `engine.last_stats` and benchmark harness summaries to diagnose convergence and performance anomalies.

Run all tests:
```bash
pytest -q