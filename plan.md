# Implementation Blueprint and Execution Plan: PyTorch Neuro-Symbolic Reasoning Scaffold

Executive summary
- Goal: deliver a verifiable, scalable, differentiable reasoning substrate with a clear MVP→extensions path.
- Scope: monotonic differentiable Datalog, typed tensors, fixed-point inference, verification-first CI; defer non-monotonic and causal features.
- Deliverables in this plan: repository skeleton, module boundaries, IR design outline, verification matrix, risks, and a prioritized backlog.
- Related artifacts: [docs/positioning.md](docs/positioning.md), [paper.md](paper.md), forthcoming [docs/architecture.md](docs/architecture.md).

Objectives and non-goals
- Objectives: end-to-end trainable reasoning, constant-memory gradients (via implicit differentiation), typed sparse joins, interpretable proofs, rigorous testing.
- Non-goals (phase 1–2): full probabilistic programming; full ASP non-monotonic semantics; accelerator backends beyond PyTorch; large KB ingestion pipelines.

Repository skeleton (proposed)
- Root
  - [README.md](README.md)
  - [paper.md](paper.md)
  - [plan.md](plan.md)
  - [configs/](configs/)
  - [docs/](docs/)
    - [docs/positioning.md](docs/positioning.md)
    - [docs/architecture.md](docs/architecture.md)
    - [docs/figures/](docs/figures/)
  - [src/](src/)
    - [src/neurosym/](src/neurosym/)
      - [src/neurosym/engine/](src/neurosym/engine/)
        - [src/neurosym/engine/base.py](src/neurosym/engine/base.py)
        - [src/neurosym/engine/unrolled.py](src/neurosym/engine/unrolled.py)
        - [src/neurosym/engine/implicit.py](src/neurosym/engine/implicit.py)
      - [src/neurosym/logic/](src/neurosym/logic/)
        - [src/neurosym/logic/semiring.py](src/neurosym/logic/semiring.py)
        - [src/neurosym/logic/quantifiers.py](src/neurosym/logic/quantifiers.py)
        - [src/neurosym/logic/program.py](src/neurosym/logic/program.py)
      - [src/neurosym/ir/](src/neurosym/ir/)
        - [src/neurosym/ir/logic_dialect.py](src/neurosym/ir/logic_dialect.py)
        - [src/neurosym/ir/tensor_dialect.py](src/neurosym/ir/tensor_dialect.py)
        - [src/neurosym/ir/execution_dialect.py](src/neurosym/ir/execution_dialect.py)
        - [src/neurosym/ir/passes/](src/neurosym/ir/passes/)
      - [src/neurosym/kernels/](src/neurosym/kernels/)
        - [src/neurosym/kernels/dense.py](src/neurosym/kernels/dense.py)
        - [src/neurosym/kernels/sparse.py](src/neurosym/kernels/sparse.py)
      - [src/neurosym/data/](src/neurosym/data/)
        - [src/neurosym/data/types.py](src/neurosym/data/types.py)
        - [src/neurosym/data/store.py](src/neurosym/data/store.py)
      - [src/neurosym/proof/](src/neurosym/proof/)
        - [src/neurosym/proof/tracer.py](src/neurosym/proof/tracer.py)
      - [src/neurosym/perception/](src/neurosym/perception/)
        - [src/neurosym/perception/adapters.py](src/neurosym/perception/adapters.py)
      - [src/neurosym/cli.py](src/neurosym/cli.py)
  - [tests/](tests/)
    - [tests/test_monotonicity.py](tests/test_monotonicity.py)
    - [tests/test_quantifiers.py](tests/test_quantifiers.py)
    - [tests/test_gradcheck_unrolled.py](tests/test_gradcheck_unrolled.py)
    - [tests/test_implicit_gradients.py](tests/test_implicit_gradients.py)
    - [tests/test_fixed_point_convergence.py](tests/test_fixed_point_convergence.py)
    - [tests/test_sparse_dense_parity.py](tests/test_sparse_dense_parity.py)
    - [tests/test_proof_replay.py](tests/test_proof_replay.py)
  - [examples/](examples/)
    - [examples/reachability.ipynb](examples/reachability.ipynb)
    - [examples/family_relations.ipynb](examples/family_relations.ipynb)

Module boundaries and responsibilities
- Engine: base lifecycle (build, forward, iterate/solve, explain), with concrete unrolled and implicit engines. Swappable via config.
- Logic: semiring ops (AND/OR), quantifiers (∀/∃), and rule/program representation; numeric stability and clamping.
- IR: dialects and lowering passes from logic to tensor to execution; optimization and device planning.
- Kernels: dense and sparse joins, projections, aggregations; dispatch by density and type layout.
- Data: typed domains, shapes, and predicate stores (dense/sparse).
- Proof: proof DAGs, stable hashing, replay, and attribution scoring.
- Perception: adapters that map external model outputs to neural predicates.
- Config/CLI: experiment configuration and runnable entry points.

IR design outline (MLIR-inspired)
- Dialects
  - Logic dialect: operations for rule, predicate, body, head, forall, exists; attributes for weights, types, and semiring choice.
  - Tensor dialect: join, project, aggregate, union, clamp; density and block metadata.
  - Execution dialect: concrete PyTorch kernels with device/precision annotations.
- Lowering pipeline
  1) Normalize rules (flatten bodies, inline macros, resolve types).
  2) Type check and shape inference for predicate tensors.
  3) Density planning (dense vs sparse) and block partitioning by types.
  4) Kernel selection and fusion (e.g., join+project).
  5) Proof hook insertion to emit derivation edges.
  6) Emit execution plan (PyTorch ops) with determinism guards.
- Analysis and passes
  - Dead rule elimination; common subexpression elimination across rule bodies.
  - Join order optimization using simple cost models over density and block sizes.
  - Differential testing hooks to compare alternative lowerings.

Verification matrix (properties → tests → CI gates)
- Monotonicity: positive Horn clauses and monotone t-(co)norms; enforce via [tests/test_monotonicity.py](tests/test_monotonicity.py).
- Quantifier duality and identities: ∀/∃ coherence for chosen semiring; [tests/test_quantifiers.py](tests/test_quantifiers.py).
- Gradient correctness (MVP): autograd gradcheck on unrolled engine; [tests/test_gradcheck_unrolled.py](tests/test_gradcheck_unrolled.py).
- Implicit gradients (M2): finite differences and cross-check vs deep unrolling; [tests/test_implicit_gradients.py](tests/test_implicit_gradients.py).
- Fixed-point convergence: f(X*) ≈ X* within tolerance, iteration caps; [tests/test_fixed_point_convergence.py](tests/test_fixed_point_convergence.py).
- Dense↔sparse parity: numerical agreement within ε; [tests/test_sparse_dense_parity.py](tests/test_sparse_dense_parity.py).
- Interpretability integrity: proof hash stability and replay parity; [tests/test_proof_replay.py](tests/test_proof_replay.py).
- Reproducibility: fixed seeds, determinism where available; CI environment pinning.

Milestones, acceptance criteria, and exit checks
- M1 (MVP, Weeks 1–3)
  - Deliver: semiring ops, quantifiers, rule store, unrolled engine, reachability example.
  - Tests: monotonicity, quantifier identities, gradcheck (unrolled), convergence (bounded K).
  - Docs: quickstart in [README.md](README.md); API sketch in [docs/architecture.md](docs/architecture.md).
  - Exit: pass CI gates; reachability ≥ baseline; deterministic runs with fixed seeds.
- M2 (Scalability, Weeks 4–7)
  - Deliver: implicit engine (equilibrium solver + Anderson), JVP/VJP gradients, typed sparse joins.
  - Tests: implicit gradcheck vs unrolled; dense↔sparse parity; larger graph scalability benchmarks.
  - Docs: solver internals and tuning guide in [docs/architecture.md](docs/architecture.md).
  - Exit: O(1) memory w.r.t effective depth; parity within ε on canonical tasks.
- M3 (Interpretability, Weeks 8–9)
  - Deliver: proof DAGs, stable hashes, replay, attribution.
  - Tests: proof integrity, symmetric attribution parity.
  - Docs: explanation guide and audit workflow.
  - Exit: reproducible proofs; replay within ε of original evaluation.
- M4 (Perception integration, Weeks 10–11)
  - Deliver: adapters for vision/text; multimodal demo notebook.
  - Tests: end-to-end gradient flow; smoke tests with pretrained models.
  - Exit: end-to-end training runs; example demonstrates improvement with logic.
- M5 (Research extensions, Weeks 12+)
  - Deliver: soft unification; exploratory differentiable e-graphs; causal do(·).
  - Tests: targeted evaluations and ablations; stability experiments.
  - Exit: research prototypes behind feature flags and docs on limitations.

Risk register and mitigations
- Implicit solver instability → damping/line search; convergence monitors; fallback to deep unrolling for debugging.
- Sparse kernel performance variance → density heuristics; block-sparse layouts; microbenchmarks and profiling.
- Numerical fragility (under/overflow) → clamping, stabilized LSE, eps in products, mixed-precision tests.
- Scope creep → milestone gates; feature flags; defer non-monotonic and causal until M3+ passes.
- Usability/documentation debt → starter configs in [configs/](configs/), expanded narrative in [docs/architecture.md](docs/architecture.md), examples in [examples/](examples/).

Operational guidelines
- Configuration-first: all experiments via YAML in [configs/](configs/); avoid hard-coded knobs.
- Differential testing: always compare alternative engines/quantifiers/kernels in CI before merging.
- Reproducibility: fixed seeds; documented hardware/precision; deterministic flags where supported.
- Style and quality: typed APIs where feasible; linting/formatting; small modules with explicit responsibilities.

Key design defaults (subject to change with evidence)
- T-norm/co-norm: product and probabilistic sum by default.
- Quantifier ∃: LSE with temperature; ∀: product/min selectable.
- Value range: clamp to [0,1]; store as float32; test float16 where possible.
- Devices: CPU and CUDA; target PyTorch ≥ 2.2.

Backlog (prioritized epics → tasks)
- E1 MVP kernel
  - Implement semiring ops and clamps in [src/neurosym/logic/semiring.py](src/neurosym/logic/semiring.py) and quantifiers in [src/neurosym/logic/quantifiers.py](src/neurosym/logic/quantifiers.py).
  - Rule/program representation in [src/neurosym/logic/program.py](src/neurosym/logic/program.py); parser optional after hand-built tests.
  - Unrolled engine in [src/neurosym/engine/unrolled.py](src/neurosym/engine/unrolled.py); reachability demo in [examples/reachability.ipynb](examples/reachability.ipynb).
  - Tests in [tests/](tests/): monotonicity, quantifiers, gradcheck, convergence.
- E2 Scalability
  - Implicit engine in [src/neurosym/engine/implicit.py](src/neurosym/engine/implicit.py) with Anderson acceleration.
  - JVP/VJP utilities; cross-check gradients; typed sparse joins in [src/neurosym/kernels/sparse.py](src/neurosym/kernels/sparse.py).
- E3 Interpretability
  - Proof tracer in [src/neurosym/proof/tracer.py](src/neurosym/proof/tracer.py); stable hashing and replay API.
  - Attribution metrics and example visualizations.
- E4 Integration
  - Perception adapters in [src/neurosym/perception/adapters.py](src/neurosym/perception/adapters.py); smoke tests.
- E5 Research features
  - Soft unification; differentiable e-graphs; causal operators behind flags and separate tests.

Documentation deliverables
- [docs/architecture.md](docs/architecture.md): detailed architecture and IR dialects/passes; solver tuning; data typing.
- [README.md](README.md): quickstart, installation, minimal example.
- [docs/positioning.md](docs/positioning.md): competitive context and positioning.
- [paper.md](paper.md): publication-ready whitepaper.

Acceptance metrics
- M1: CI green on semantic/grad tests; reachability matches hand-crafted baseline within ε; deterministic runs.
- M2: constant-memory gradients vs effective depth; parity between engines; scale to ≥100k edges in sparse mode on a single GPU.
- M3: proof replay fidelity ≥ 0.999 within ε; attribution symmetry on symmetric inputs.

Execution cadence
- Weekly milestone reviews; CI status as merge gate.
- Benchmarks and ablations logged to versioned configs in [configs/](configs/).
- Issue labels for epics E1–E5 and tests/benchmarks/docs.

Dependencies and tooling
- PyTorch (≥2.2), Python (≥3.10), CUDA (optional); testing via pytest; linting via ruff/black; type checking via mypy.
- Optional: Lightning/Fabric for training orchestration; Hydra/OmegaConf for configs in [configs/](configs/).

Closing note
This plan sequences delivery from a robust MVP to scalable, interpretable, and research-extensible capabilities, with verification embedded as a product feature from day one.