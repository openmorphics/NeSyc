Title: E-Graph Rewriting 101

Learning Outcomes
- Author rewrite rules using [python.RewriteRule](src/neurosym/egraph/rewrite.py:31) and [python.Var](src/neurosym/egraph/rewrite.py:25).
- Run saturation with [python.EGraph.saturate()](src/neurosym/egraph/engine.py:227).
- Extract canonical representatives via [python.EGraph.extract()](src/neurosym/egraph/engine.py:326).

Setup
- Notebook: [examples/family_relations.ipynb](examples/family_relations.ipynb:1)

Step-by-Step
1) Construct minimal ops and nodes.
2) Write idempotent/additive rules and run saturation.
3) Explore soft merges via [python.SoftMergeConfig](src/neurosym/egraph/engine.py:37).

Checkpoint
- Demonstrate reduction in applied_per_iter over iterations and analyze [analysis_per_iter] from [python.EGraph.saturate()](src/neurosym/egraph/engine.py:227).

Assessment Rubric (outline)
- Rule correctness (40%)
- Saturation behavior analysis (30%)
- Extraction consistency (30%)
