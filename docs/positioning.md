# Comparative Positioning and Decision Memo: PyTorch Neuro-Symbolic Reasoning Scaffold

Executive summary
- Purpose: position the proposed scaffold versus TensorLog, DeepProbLog, NeurASP, PyNeuraLogic, and Scallop, identify differentiation, and recommend near‑term bets.
- Bottom line: the scaffold’s unique value is the combination of implicit fixed‑point differentiation for deep recursion, a compiler‑inspired multi‑level IR for extensibility and portability, and a verification‑first methodology. Competitors cover parts of this space but none integrate all three at a first‑class level.

Scope and target segments
- Primary: research groups needing scalable, end‑to‑end trainable reasoning on recursive first‑order programs with verifiable properties.
- Secondary: applied ML teams in domains demanding interpretability and correctness guarantees beyond typical deep learning workflows.
- Exclusions for now: heavy non‑monotonic ASP, full probabilistic programming with exact inference, and massive closed‑world KB ingestion pipelines beyond typed sparse joins.

Evaluation dimensions
- Reasoning semantics and expressivity: positive Horn clauses, recursion, aggregation, support for types, optional non‑monotonic features.
- Differentiability and training regime: where gradients flow, handling of deep recursion, stability, and memory footprint.
- Inference strategy: explicit unrolling versus fixed‑point solvers with implicit differentiation and acceleration.
- Data representation and scale: dense versus sparse, type‑aware block structures, GPU friendliness.
- Integration with perception: adapters that map neural model outputs to soft predicates for end‑to‑end learning.
- Interpretability: proof objects, replay, and attribution.
- Verification and CI: tests for monotonicity, quantifier duality, gradient correctness, convergence, and differential testing across engines.
- Compiler and IR: multi‑level lowering, optimization passes, and potential to retarget to heterogeneous accelerators.
- Maturity and community: stability, docs, examples, adoption.

Competitor briefs
1) TensorLog
- Positioning: early differentiable logic over databases with Datalog‑style rules compiled into tensor operations.
- Strengths: simple differentiable joins, well‑known reference point for soft rule execution, established examples.
- Limitations: primarily explicit unrolling, limited modern IR or typed sparse joins, no implicit differentiation, minimal proof‑level interpretability and formal verification.
- Fit versus scaffold: good historical baseline; scaffold aims to exceed on scalability, IR design, and verification depth.

2) DeepProbLog
- Positioning: integrates neural predictions as probabilistic facts within the ProbLog ecosystem.
- Strengths: principled probabilistic semantics, mature logic tooling, clean neural predicate interface for perception tasks.
- Limitations: reliance on probabilistic logic inference not designed as end‑to‑end differentiable fixed‑point computation; gradient paths often terminate at parameterized facts rather than the full reasoning operator; recursion depth scaling driven by solver internals rather than DEQ‑style methods.
- Fit versus scaffold: excellent for probabilistic programming workflows; scaffold emphasizes differentiable fixed‑point reasoning and IR‑driven extensibility over general probabilistic inference.

3) NeurASP
- Positioning: combines neural networks with Answer Set Programming to handle rich non‑monotonic constraints.
- Strengths: expressive constraints and optimization over answer sets; suitable when non‑monotonicity is essential.
- Limitations: discrete solver core is not differentiable in the same sense as a continuous fixed‑point; backpropagation is indirect; scaling on deep recursion differs from continuous DEQ‑style training; verification properties like monotonicity do not apply due to semantics.
- Fit versus scaffold: complementary. The scaffold starts with monotonic differentiable logic and defer non‑monotonic semantics; NeurASP excels when non‑monotonic reasoning is fundamental.

4) PyNeuraLogic
- Positioning: expressive neural‑symbolic relational learning with weighted rules and GPU‑friendly execution.
- Strengths: rich relational constructs, practical GPU usage, active development in neural logic programming.
- Limitations: no first‑class implicit differentiation for infinite‑depth reasoning; less emphasis on multi‑level IR and formal property verification; sparse typing and block structures are not the core differentiator.
- Fit versus scaffold: overlapping goals. The scaffold differentiates with fixed‑point implicit gradients, typed sparse joins as a first‑class optimization, and a verification‑heavy CI.

5) Scallop
- Positioning: a logic programming language and system for differentiable and probabilistic computation with database‑style evaluation.
- Strengths: strong emphasis on typed relations, aggregates, and performance via compilation strategies; bridges differentiable and discrete modes.
- Limitations: different abstraction stack and compiler toolchain; implicit fixed‑point differentiation and DEQ training are not central; proof replay and gradient attribution features are not primary emphasis.
- Fit versus scaffold: closest in spirit on typed relational modeling and compilation; scaffold differentiates with DEQ‑style training, a MLIR‑inspired IR strategy, and verification‑first practices.

Side‑by‑side positioning
- Differentiable fixed‑point with implicit gradients: only the scaffold targets this as a core primitive for recursion depth scalability.
- Typed sparse joins and block structures: scaffold proposes first‑class typed sparsity to reduce memory and accelerate joins; others vary in emphasis.
- Compiler‑inspired, multi‑level IR: scaffold uniquely treats lowering and optimization as a primary architectural axis with future hardware retargeting in mind.
- Verification as a product feature: scaffold elevates monotonicity, fixed‑point convergence, gradient checks, and differential testing into CI; competitors focus more on task metrics and examples.
- Interpretability: scaffold plans explicit proof objects with replay and gradient‑based attribution at the proof level; most competitors offer limited or no proof replay under gradient.
- Non‑monotonic semantics: NeurASP leads; scaffold defers to later phases by design.
- Probabilistic semantics: DeepProbLog leads; scaffold supports soft truth and semiring choices but is not a full probabilistic programming environment in phase one.

Trade‑offs and conscious exclusions
- Engineering complexity: implicit solvers, Jacobian‑vector products, and IR passes increase complexity and learning curve.
- Research risk: differentiable e‑graphs and soft unification at scale remain frontier areas; milestones must be staged and validated against baselines.
- Scope discipline: start monotonic and differentiable; add non‑monotonic and causal features only after scalability and verification foundations are solid.
- Performance uncertainty: real‑world throughput will hinge on high‑quality sparse kernels and careful algebraic choices for t‑norms and quantifiers.

Decision matrix (qualitative)
- TensorLog: Baseline differentiable joins; low complexity; limited scalability on deep recursion; minimal verification; good for pedagogy and small‑scale tasks.
- DeepProbLog: Strong probabilistic reasoning and neural facts; less suited to DEQ‑style fixed‑point training; best for probabilistic logic tasks with learned perceptions.
- NeurASP: High expressivity with non‑monotonic logic; not targeted for continuous differentiable fixed‑point training; fit when stable model semantics are required.
- PyNeuraLogic: Practical relational modeling and GPU use; lacks first‑class implicit differentiation and IR‑heavy extensibility focus.
- Scallop: Typed relations and compilation performance; different compiler stack; not centered on implicit fixed‑point gradients or proof replay.
- Scaffold: Integrates implicit fixed‑point differentiation, typed sparse joins, MLIR‑like IR, and verification‑first CI; optimized for scalable, interpretable differentiable reasoning.

Near‑term bets and milestones
- M1 MVP: differentiable Datalog with soft connectives, unrolled fixed‑point, soft quantifiers, and core verification (monotonicity, quantifier duality, gradient check).
- M2 Scalability: implicit differentiation for fixed points with Anderson‑style acceleration; typed sparse joins and block layouts.
- M3 Interpretability: proof objects with stable hashing, replay, and gradient attribution over proof paths.
- M4 Integration: perception adapters for vision and text; end‑to‑end training demos on reachability and simple QA.
- M5 Research extensions: soft unification via embeddings; exploratory differentiable e‑graphs; causal intervention operators after core stabilizes.

Recommended positioning statement
The scaffold is a verification‑first, compiler‑inspired, differentiable reasoning engine that scales deep recursion via implicit fixed‑point differentiation, scales data via typed sparse joins, and future‑proofs extensibility through a multi‑level IR. It complements probabilistic and non‑monotonic systems but focuses phase one on monotonic, end‑to‑end trainable logic with interpretable proof artifacts.

Risks and mitigations
- Solver stability: mitigate with line search, damping, and rigorous convergence tests; cross‑validate against deep unrolling.
- Sparse kernel bottlenecks: invest early in benchmark‑driven profiling and block‑sparse layouts; fall back to dense paths for small instances.
- Overreach in expressivity: gate non‑monotonic and causal features behind green tests and performance budgets.
- Usability: ship starter templates, clear examples, and configuration‑first workflows to lower the adoption barrier.

Go‑forward decision
- Proceed with the scaffold as defined, prioritizing M1 through M3 before tackling higher‑risk research features.
- Use TensorLog and Scallop tasks as cross‑framework baselines; require parity within tolerance for comparable workloads.
- Treat DeepProbLog and NeurASP as complementary for probabilistic and non‑monotonic problem classes; document interop opportunities in future work.

Appendix: evaluation criteria checklist for future comparisons
- Semantics: recursion, aggregation, negation, types.
- Training: gradient flow coverage, depth scalability, stability and memory.
- Inference: solver classes, convergence behavior, acceleration methods.
- Data: density versus sparsity, typing, device placement.
- Interpretability: proofs, replay, attribution, audit trails.
- Verification: monotonicity, quantifier duality, gradient checks, differential testing, reproducibility.
- Tooling and IR: lowering strategy, optimization passes, backend portability.
- Documentation and community: tutorials, examples, API stability, adoption signals.

End of memo.