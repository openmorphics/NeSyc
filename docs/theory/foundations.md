Title: Neurosymbolic Computing Foundations

Overview
- Neurosymbolic computing combines differentiable numerical components with symbolic structures for reasoning under uncertainty.
- In NeSyc, probabilistic semantics and soft logic are implemented via:
  - Semiring operators: [python.prod_and()](src/neurosym/logic/semiring.py:23), [python.prob_sum_or()](src/neurosym/logic/semiring.py:36).
  - Smooth quantifiers: [python.forall_product()](src/neurosym/logic/quantifiers.py:20), [python.exists_prob_sum()](src/neurosym/logic/quantifiers.py:38), [python.exists_lse_truth()](src/neurosym/logic/quantifiers.py:49).
  - Fixed-point inference with IFT gradients: [python.ImplicitEngine.forward()](src/neurosym/engine/implicit.py:576), [python.ImplicitFixedPoint.backward()](src/neurosym/engine/implicit.py:120).

Problem Classes
- Perception-to-logic bridging (classification and relations): [src/neurosym/perception/adapters.py](src/neurosym/perception/adapters.py:1)
- Algebraic rewriting over e-graphs: [src/neurosym/egraph/engine.py](src/neurosym/egraph/engine.py:1), [src/neurosym/egraph/rewrite.py](src/neurosym/egraph/rewrite.py:1)
- Reachability and relational reasoning: kernels [python.compose_binary_dense()](src/neurosym/kernels/dense.py:18), [python.compose_binary_sparse()](src/neurosym/kernels/sparse.py:24)

Formalism Summary
- Truth values t ∈ [0,1], with soft conjunction and disjunction:
  $$
  a \otimes b = a \cdot b,\quad
  a \oplus b = a + b - ab.
  $$
- Existential quantification via noisy-OR:
  $$
  \exists x:\;P(x) \approx 1 - \prod_x (1 - P(x)).
  $$
- Equilibria via fixed points X^\* = f(X^\*; \theta); gradients via solving
  $$
  (I - J_f(x^\*)^\top) v = \frac{\partial \mathcal{L}}{\partial x^\*},
  $$
  as in [python.ImplicitFixedPoint.backward()](src/neurosym/engine/implicit.py:120).

Citations
- Canonical references for t-norms, probabilistic logic, e-graphs, and implicit differentiation. [References to be curated]