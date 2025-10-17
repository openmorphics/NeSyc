Title: Case Study — Knowledge-Graph Reasoning with E-Graphs

Context
- Link prediction with soft logic constraints.

Data
- Small KGs with typed relations.

Methodology
- Sparse kernel [python.compose_binary_sparse()](src/neurosym/kernels/sparse.py:24); existential aggregation [python.exists_prob_sum()](src/neurosym/logic/quantifiers.py:38).

Experiments and Ablations
- Metrics and controlled factors.

Reproducibility
- Manifest with configs, seeds, versions.
