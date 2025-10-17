Title: Perception Adapters: Patterns, Calibration, and Store Semantics

Overview
- Adapters bridge neural outputs to logic-level predicates.
- Unary predicates via [python.ClassificationAdapter](src/neurosym/perception/adapters.py:93) and binary predicates via [python.BinaryRelationAdapter](src/neurosym/perception/adapters.py:198).

Adapter Patterns
- Unary (class→entity mapping): [python.ClassificationAdapter.to_store()](src/neurosym/perception/adapters.py:172)
- Binary pairwise (logits to N×M probabilities): [python.BinaryRelationAdapter.forward()](src/neurosym/perception/adapters.py:237), [python.BinaryRelationAdapter.to_store()](src/neurosym/perception/adapters.py:297)
- Rectangular domains (N×M) with asymmetric embeddings (E_left, E_right).
- Batched pairwise logits supported in forward; to_store requires unbatched tensors.

Calibration
- Temperature/scale α in [python.BinaryRelationAdapter](src/neurosym/perception/adapters.py:216) for calibration.
- Values clamped to (ε,1−ε) by [python._ensure_clamped01()](src/neurosym/perception/adapters.py:23).

to_store Semantics
- Device/dtype alignment and shape checks in [python.ClassificationAdapter.to_store()](src/neurosym/perception/adapters.py:172) and [python.BinaryRelationAdapter.to_store()](src/neurosym/perception/adapters.py:297).
- Accumulation behavior for many-to-one label→entity mappings.

Example
```python
# Unary mapping with explicit class->entity alignment
from neurosym.perception.adapters import ClassificationAdapter  # [python.ClassificationAdapter](src/neurosym/perception/adapters.py:93)

store = {}
adapter = ClassificationAdapter(module=my_logits_net, mode="multiclass", label_to_entity={0:2, 1:0, 2:1})
probs = adapter(x)  # [C]
u = adapter.to_store(store, predicate="is_door", domain_size=3)  # [N], see [python.ClassificationAdapter.to_store()](src/neurosym/perception/adapters.py:172)
```

Troubleshooting
- Ensure logits are finite. Verify shapes: [N] for unary, [N,M] for binary in to_store.
- For batched pairwise, slice to unbatched before to_store.

References
- See tutorials: [docs/tutorials/perception-bridge-101.md](docs/tutorials/perception-bridge-101.md:1)
