Title: Semiring Logic: Operators, Properties, and Derivations

Definitions
- Product T-norm (conjunction): [python.prod_and()](src/neurosym/logic/semiring.py:23)
- Probabilistic Sum T-conorm (disjunction): [python.prob_sum_or()](src/neurosym/logic/semiring.py:36)
- Clamping for stability: [python.clamp01()](src/neurosym/logic/semiring.py:18)

Key Properties
- Commutativity, associativity, and identity elements for ⊗ and ⊕ in [0,1].
- De Morgan dualities under probabilistic semantics:
  $$
  1 - (a \oplus b) = (1 - a)(1 - b),\quad
  1 - (ab) = (1 - a) \oplus (1 - b) - (1 - a)(1 - b).
  $$

Quantifiers as Aggregations
- Universal (product):
  $$
  \forall i:\;P_i \;\approx\; \prod_i P_i
  $$
  implemented in [python.forall_product()](src/neurosym/logic/quantifiers.py:20).
- Existential (noisy-OR):
  $$
  \exists i:\;P_i \;\approx\; 1 - \prod_i (1 - P_i)
  $$
  implemented in [python.exists_prob_sum()](src/neurosym/logic/quantifiers.py:38).
- Smoothed existential via logit-domain LSE:
  $$
  \mathrm{sigmoid}\!\left(\tau \cdot \log \sum_i \exp(\mathrm{logit}(P_i)/\tau)\right)
  $$
  implemented in [python.exists_lse_truth()](src/neurosym/logic/quantifiers.py:49).

Derivation Sketch for Noisy-OR
- From independence assumptions on Bernoulli events, the probability of at least one true event is 1 minus the product of complements.

Notes on Stability
- Clamping to (ε,1−ε) is used throughout kernels and adapters; see [src/neurosym/perception/adapters.py](src/neurosym/perception/adapters.py:1) and kernel eps defaults [python.EPS_DEFAULT](src/neurosym/kernels/dense.py:10), [python.EPS_DEFAULT](src/neurosym/kernels/sparse.py:10).

Citations
- Soft logic, probabilistic t-conorms, smooth max (LSE), and related literature. [References to be curated]