Title: Perception Bridge 101

Learning Outcomes
- Map neural logits to unary/binary predicates.
- Understand clamping, calibration, and to_store semantics.
- Integrate predicate tensors into downstream reasoning.

Setup
- Notebook reference: [examples/perception_bridge.ipynb](examples/perception_bridge.ipynb:1)
- Modules: [python.ClassificationAdapter](src/neurosym/perception/adapters.py:93), [python.BinaryRelationAdapter](src/neurosym/perception/adapters.py:198)

Step-by-Step
1) Wrap a classifier with [python.ClassificationAdapter](src/neurosym/perception/adapters.py:93).
2) Produce probabilities via [python.ClassificationAdapter.forward()](src/neurosym/perception/adapters.py:134).
3) Write to store with [python.ClassificationAdapter.to_store()](src/neurosym/perception/adapters.py:172).
4) For relations, construct [python.BinaryRelationAdapter](src/neurosym/perception/adapters.py:198) and compute pairwise scores via [python.BinaryRelationAdapter.forward()](src/neurosym/perception/adapters.py:237).
5) Clamp and inspect values for numerical sanity.

Checkpoint
- Verify store["is_object"] shape is [N] and values in (ε,1−ε).
- Create and visualize a small [N,M] relation matrix.

Assessment Rubric (outline)
- Correct adapter usage (30%)
- Proper mapping and shape checks (30%)
- Interpretation and analysis (40%)
