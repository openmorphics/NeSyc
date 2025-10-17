Title: NeSyc Academic Resource Suite Blueprint and Core Documentation Framework

1. Objectives {#objectives}
- Establish NeSyc as an education-first, peer-review-ready platform for neurosymbolic computing.
- Provide a coherent framework spanning theory, systems/architecture, tutorials, datasets, experiments, and comparative analyses.
- Elevate API documentation with formal mathematics and runnable examples referencing core modules such as [docs/api.md](docs/api.md:1), [src/neurosym/engine/implicit.py](src/neurosym/engine/implicit.py:1), [src/neurosym/egraph/engine.py](src/neurosym/egraph/engine.py:1), [src/neurosym/perception/adapters.py](src/neurosym/perception/adapters.py:1), and [src/neurosym/logic/semiring.py](src/neurosym/logic/semiring.py:1).

2. Audience {#audience}
- Undergraduate and graduate students in ML, PL, and formal methods.
- Researchers focused on interpretable ML, program induction, and differentiable reasoning.
- Practitioners building hybrid reasoning-learning systems.

3. Pillars {#pillars}
- Foundations: rigorous theory with proofs and derivations, grounded to APIs such as [python.semiring.prob_sum_or()](src/neurosym/logic/semiring.py:36) and [python.quantifiers.exists_prob_sum()](src/neurosym/logic/quantifiers.py:38).
- Systems/Architecture: deep-dives on perception adapters ([python.ClassificationAdapter.to_store()](src/neurosym/perception/adapters.py:172)), e-graph rewriting ([python.EGraph.saturate()](src/neurosym/egraph/engine.py:227)), and kernel selection ([python.compose_binary_dense()](src/neurosym/kernels/dense.py:18), [python.compose_binary_sparse()](src/neurosym/kernels/sparse.py:24)).
- Tutorials: education-first narratives built on notebooks [examples/perception_bridge.ipynb](examples/perception_bridge.ipynb:1), [examples/reachability.ipynb](examples/reachability.ipynb:1), [examples/family_relations.ipynb](examples/family_relations.ipynb:1).
- Experiments & Reproducibility: end-to-end harnesses leveraging [benchmarks/harness.py](benchmarks/harness.py:1) and configs in [configs/benchmarks](configs/benchmarks/:1).
- Comparative Analysis: taxonomy, baselines, and leaderboards against state-of-the-art pipelines.
- Governance: contribution standards, citation and artifact policies.

4. Repository Docs Architecture {#repo-docs-architecture}
- Home and orientation: [docs/index.md](docs/index.md:1), [docs/getting-started.md](docs/getting-started.md:1).
- Core architecture: [docs/architecture.md](docs/architecture.md:1), [docs/egraph.md](docs/egraph.md:1), [docs/rust-core.md](docs/rust-core.md:1).
- New pillars:
  - Foundations: docs/theory/foundations.md; docs/theory/semiring-logic.md; docs/theory/implicit-gradients-and-ift.md
  - Systems/Architecture: docs/perception/adapters.md; docs/egraph/api.md; docs/kernels/dense-sparse-rust.md
  - Tutorials: docs/tutorials/...
  - Experiments: docs/experiments/...
  - Case Studies: docs/case-studies/...
  - Comparisons: docs/comparisons/...

5. Curriculum Overview (Undergraduate and Graduate) {#curriculum}
- Undergraduate (UG): emphasis on conceptual understanding, practical exercises, and lightweight proofs. Assessed with rubric-based assignments and a mini-project.
- Graduate (Grad): formal derivations, deeper ablations, and research-style reporting. Assessed with a project aligned to case study templates.
- Integration with tests for autograding, drawing from repository tests such as [tests/test_quantifiers.py](tests/test_quantifiers.py:1) and [tests/test_egraph.py](tests/test_egraph.py:1).

6. Tutorials Plan {#tutorials-plan}
- Perception Bridge 101: classification and relation adapters, data-to-logic flow with [python.ClassificationAdapter.forward()](src/neurosym/perception/adapters.py:134) and [python.BinaryRelationAdapter.forward()](src/neurosym/perception/adapters.py:237).
- E-Graph Rewriting 101: pattern rules with [python.RewriteRule.match()](src/neurosym/egraph/rewrite.py:43), greedy extraction [python.EGraph.extract()](src/neurosym/egraph/engine.py:326).
- Fixed Point and Gradients: equilibrium computation [python.ImplicitEngine.forward()](src/neurosym/engine/implicit.py:576) and IFT gradients [python.ImplicitFixedPoint.backward()](src/neurosym/engine/implicit.py:120).

7. Datasets and Cards {#datasets}
- Registry (YAML) with schema enforcement: name, version, license, checksum, source, task, splits.
- Dataset cards (e.g., perception-bridge, reachability) with provenance, ethics, and constraints.

8. Reproducible Experiments {#reproducible-experiments}
- Environment pinning, seeds, logging standards, artifact capture.
- Standardized harness usage: configs under [configs/benchmarks](configs/benchmarks/:1) executed via [benchmarks/harness.py](benchmarks/harness.py:1).

9. Theoretical Foundations {#theory}
- Semirings for probabilistic t-norms/t-conorms: e.g., product t-norm and probabilistic sum modeled by [python.prod_and()](src/neurosym/logic/semiring.py:23) and [python.prob_sum_or()](src/neurosym/logic/semiring.py:36).
- Quantifiers as smooth aggregations: [python.forall_product()](src/neurosym/logic/quantifiers.py:20), [python.exists_lse_truth()](src/neurosym/logic/quantifiers.py:49).
- Implicit Function Theorem (IFT) for equilibria: gradients via linear solves in [python.ImplicitFixedPoint.backward()](src/neurosym/engine/implicit.py:120).

10. Implementation Guides {#implementation-guides}
- Perception adapters: semantics of to_store, clamping, mapping labels to entities [python.ClassificationAdapter.to_store()](src/neurosym/perception/adapters.py:172).
- E-graph rewriting: saturation loop [python.EGraph.saturate()](src/neurosym/egraph/engine.py:227), rule authoring [python.RewriteRule](src/neurosym/egraph/rewrite.py:31).
- Kernel selection and stability: dense vs sparse composition operators [python.compose_binary_dense()](src/neurosym/kernels/dense.py:18), [python.compose_binary_sparse()](src/neurosym/kernels/sparse.py:24).

11. Assessment Framework {#assessment}
- Outcomes aligned to tutorials; checkpoints with minimal working examples; rubric templates for UG and Grad; autograder harness mirroring internal tests.

12. Research Templates {#research-templates}
- Protocol, paper, and review-checklist templates; reproducibility checklist.

13. Publication-Ready Case Studies {#case-studies}
- Robotics Navigation, Semantic Scene Understanding, Knowledge Graph Reasoning; each includes methodology, experiments, ablations, comparisons, and reproductions.

14. API Docs with Mathematics {#api-with-math}
- Docstring uplift standard; examples applied to [python.EGraph.saturate()](src/neurosym/egraph/engine.py:227) and [python.ClassificationAdapter.to_store()](src/neurosym/perception/adapters.py:172) with equations.

15. Comparative Analysis Framework {#comparisons}
- Taxonomy (logic types, differentiable kernels, inference regimes), baselines, leaderboard templates and submission rules.

16. Governance and Contribution Standards {#governance}
- Research data/artifacts policy, doc expectations, and citation guidance; anchored to [CONTRIBUTING.md](CONTRIBUTING.md:1), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md:1), [LICENSE](LICENSE:1).

17. CI and Quality Gates {#ci}
- Pre-commit, formatting, type checks, unit/integration tests; docs build via MkDocs; link PR checks to math rendering and docstring compliance; see [.github/workflows/ci.yml](.github/workflows/ci.yml:1) for integration points.

18. Roadmap and Resourcing {#roadmap}
- Phase 1: Foundations + Tutorials + API uplift
- Phase 2: Experiments + Datasets + Case Studies
- Phase 3: Comparative analysis + Publication packaging
- Resource needs: doc writers, maintainers, TA hours, CI minutes.

19. Success Metrics {#success-metrics}
- Education: course adoption, tutorial completion rates, rubric outcomes.
- Research: paper citations, case-study reproductions, benchmark submissions.
- Engineering: CI pass rates, doc coverage, API docstring compliance, issue closure times.

Short runnable pseudo-snippet (cross-referencing code):
```python
# Build a tiny graph and saturate using one rewrite rule
import torch
from neurosym.egraph.rewrite import Var, RewriteRule  # see [RewriteRule](src/neurosym/egraph/rewrite.py:31)
from neurosym.egraph.engine import EGraph, SoftMergeConfig  # see [EGraph](src/neurosym/egraph/engine.py:47)

ops = {"+": 0, "0": 1}
eg = EGraph(ops, dim=16, merge_cfg=SoftMergeConfig())
z = eg.add_enode("0", ())
x = eg.add_enode("+", (z, z))

# idempotence: (+ a a) -> a
rule = RewriteRule(lhs=("+", (Var("a"), Var("a"))), rhs=(Var("a").name, ()))
stats = eg.saturate([rule], max_iters=4)  # see [EGraph.saturate()](src/neurosym/egraph/engine.py:227)