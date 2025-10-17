Title: Differentiable E-Graph API: Saturation, Rules, and Extraction

Core Types
- Nodes and classes: [python.ENode](src/neurosym/egraph/engine.py:20), [python.EClass](src/neurosym/egraph/engine.py:28)
- Configuration: [python.SoftMergeConfig](src/neurosym/egraph/engine.py:37)
- Graph: [python.EGraph](src/neurosym/egraph/engine.py:47)

Saturation and Rules
- Saturation loop: [python.EGraph.saturate()](src/neurosym/egraph/engine.py:227)
- Rule authoring and matching: [python.Var](src/neurosym/egraph/rewrite.py:25), [python.RewriteRule](src/neurosym/egraph/rewrite.py:31), [python.RewriteRule.match()](src/neurosym/egraph/rewrite.py:43), [python.RewriteRule.apply()](src/neurosym/egraph/rewrite.py:79)

Extraction
- Greedy selection with a probabilistic cost model: [python.EGraph.extract()](src/neurosym/egraph/engine.py:326)

Analysis Metrics
- Per-iteration stats including mean embedding norms in [python.EGraph.saturate()](src/neurosym/egraph/engine.py:227)

Example
```python
from neurosym.egraph.engine import EGraph, SoftMergeConfig  # [python.EGraph](src/neurosym/egraph/engine.py:47)
from neurosym.egraph.rewrite import Var, RewriteRule          # [python.RewriteRule](src/neurosym/egraph/rewrite.py:31)

eg = EGraph({"+":0, "0":1}, dim=8, merge_cfg=SoftMergeConfig())
a = eg.add_enode("0", ())
b = eg.add_enode("+", (a, a))
r = RewriteRule(lhs=("+", (Var("x"), Var("x"))), rhs=(Var("x").name, ()))
eg.saturate([r], max_iters=4)     # [python.EGraph.saturate](src/neurosym/egraph/engine.py:227)
post = eg.extract(b)              # [python.EGraph.extract](src/neurosym/egraph/engine.py:326)
```

See also
- Foundations: [docs/egraph.md](docs/egraph.md:1)
- Tutorials: [docs/tutorials/egraph-rewriting-101.md](docs/tutorials/egraph-rewriting-101.md:1)
