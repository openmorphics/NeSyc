Title: Implicit Gradients and the Implicit Function Theorem

Overview
- Many NeSyc modules compute equilibria X\* that satisfy a fixed-point relation X\* = f(X\*; θ). Differentiating through these equilibria enables end-to-end training without unrolling many iterations.
- The implicit engine implements inference via equilibrium finding and leverages the Implicit Function Theorem (IFT) to obtain gradients efficiently; see [python.ImplicitEngine.forward()](src/neurosym/engine/implicit.py:576) and its custom backward in [python.ImplicitFixedPoint.backward()](src/neurosym/engine/implicit.py:120).

Mathematical Background
- Suppose a loss ℒ depends on the equilibrium X\* that solves F(X\*, θ) = X\* − f(X\*; θ) = 0. Under regularity assumptions (invertibility of I − J\_f(X\*)), the IFT gives:
  $$
  \frac{\partial X^\*}{\partial \theta}
  \;=\;
  \left(I - J_f(X^\*;\theta)\right)^{-1}
  \frac{\partial f(X^\*;\theta)}{\partial \theta}.
  $$
- For backpropagation, it is more practical to solve the linear system for the vector-Jacobian product:
  $$
  \left(I - J_f(X^\*;\theta)^\top\right) v
  \;=\;
  \frac{\partial \mathcal{L}}{\partial X^\*},
  $$
  and then propagate to parameters via
  $$
  \frac{\partial \mathcal{L}}{\partial \theta}
  \;=\;
  \left(\frac{\partial f(X^\*;\theta)}{\partial \theta}\right)^\top v.
  $$
  The implementation follows this approach in [python.ImplicitFixedPoint.backward()](src/neurosym/engine/implicit.py:120).

Practical Solvers and Acceleration
- Fixed-point computation: iterate X ← f(X; θ) with damping and convergence checks.
- Anderson acceleration (history length m) often improves convergence for near-contractive mappings and is used in [python.ImplicitEngine.forward()](src/neurosym/engine/implicit.py:576).
- Numerical stability:
  - Clamp probabilities/logits where appropriate (see semiring and quantifier modules: [python.prod_and()](src/neurosym/logic/semiring.py:23), [python.prob_sum_or()](src/neurosym/logic/semiring.py:36), [python.forall_product()](src/neurosym/logic/quantifiers.py:20), [python.exists_prob_sum()](src/neurosym/logic/quantifiers.py:38)).
  - Use well-conditioned kernels (dense vs sparse selection) as in [python.compose_binary_dense()](src/neurosym/kernels/dense.py:18) and [python.compose_binary_sparse()](src/neurosym/kernels/sparse.py:24).

Comparison to Unrolled Differentiation
- Unrolled approach differentiates through T explicit iterations, trading compute for simplicity. This may suffer from vanishing/exploding gradients if T is large.
- Implicit gradients avoid backpropagating through all iterations and instead rely on one linear solve at the fixed point; this can be faster and more stable when f is well-behaved.
- Both engines coexist in NeSyc for benchmarking and validation; see [docs/rust-core.md](docs/rust-core.md:1) for performance notes and [docs/benchmarks.md](docs/benchmarks.md:1) for empirical comparisons.

Worked Example (Sketch)
- Consider a transitive-closure-style recurrence X = σ(X @ A) with σ a smooth nonlinearity and A a graph structure. The implicit engine finds X\* with Anderson acceleration and computes gradients by solving the linear system above.
- Relevant APIs:
  - Forward equilibrium evaluation: [python.ImplicitEngine.forward()](src/neurosym/engine/implicit.py:576)
  - Backward pass via IFT: [python.ImplicitFixedPoint.backward()](src/neurosym/engine/implicit.py:120)

Tips for Robust Training
- Initialize near feasible/contractive regimes (damping).
- Monitor residual norms ∥X\_{k+1} − X\_k∥ and stop when below tolerance.
- Prefer sparse kernels for large, low-density relations to reduce memory pressure; see [python.compose_binary_sparse()](src/neurosym/kernels/sparse.py:24).
- Validate results against an unrolled baseline on small instances.

Reproducibility Hooks
- Use the benchmark harness [benchmarks/harness.py](benchmarks/harness.py:1) with configs under [configs/benchmarks](configs/benchmarks/:1) to run end-to-end experiments including implicit gradients.
- Document seeds, hardware, and dependency versions in experiment logs; see guidance appended in [CONTRIBUTING.md](CONTRIBUTING.md:1).

References
- Classic IFT-based differentiation, fixed-point acceleration (e.g., Anderson), and recent implicit-layer literature. [References to be curated]