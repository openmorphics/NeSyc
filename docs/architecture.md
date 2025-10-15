# Neuro-Symbolic Reasoning Scaffold: Architecture and IR

Purpose
- Define the end-to-end architecture for a differentiable reasoning scaffold in PyTorch.
- Specify module boundaries, data model, execution engines, and the IR-based lowering pipeline.
- Encode verification as a first-class concern and map properties to concrete tests.
- Cross-reference planning and positioning documents: [plan.md](plan.md), [docs/positioning.md](docs/positioning.md), [paper.md](paper.md).

Design principles
- Differentiable by design: smooth semantics (soft connectives, quantifiers) and fixed-point inference compatible with gradient-based training.
- Modular and progressive: MVP first, then scalable and expressive extensions along a clear roadmap.
- Verification-first: semantic and numerical properties enforced in CI; differential testing across alternative implementations.
- Compiler-inspired: multi-level IR with progressive lowering and optimization; future portability to heterogeneous backends.

High-level architecture
- Logic front-end: rule sets (positive Horn), typed predicates, and soft semantics.
- IR core: multi-level representation that separates high-level logic from tensor execution.
- Execution engines: unrolled fixed-point (MVP) and implicit fixed-point (DEQ-style) for scalability.
- Data layer: typed domains and stores; dense and sparse predicate representations with block layouts.
- Kernel layer: density-aware joins, projections, aggregations for GPUs/CPUs.
- Interpretability: proof graph construction, stable hashing, replay, and attribution.
- Perception adapters: bridges from vision/text models into neural predicates.
- Verification suite: monotonicity, quantifier coherence, gradient correctness, convergence, parity checks.
- Configuration and CLI: reproducible experiments via config files and a simple entry-point.

Repository layout (proposed)
- Root:
  - [README.md](README.md)
  - [plan.md](plan.md)
  - [paper.md](paper.md)
  - [configs/](configs/)
  - [docs/](docs/)
    - [docs/positioning.md](docs/positioning.md)
    - [docs/architecture.md](docs/architecture.md)
    - [docs/figures/](docs/figures/)
- Source:
  - [src/neurosym/engine/base.py](src/neurosym/engine/base.py)
  - [src/neurosym/engine/unrolled.py](src/neurosym/engine/unrolled.py)
  - [src/neurosym/engine/implicit.py](src/neurosym/engine/implicit.py)
  - [src/neurosym/logic/semiring.py](src/neurosym/logic/semiring.py)
  - [src/neurosym/logic/quantifiers.py](src/neurosym/logic/quantifiers.py)
  - [src/neurosym/logic/program.py](src/neurosym/logic/program.py)
  - [src/neurosym/ir/logic_dialect.py](src/neurosym/ir/logic_dialect.py)
  - [src/neurosym/ir/tensor_dialect.py](src/neurosym/ir/tensor_dialect.py)
  - [src/neurosym/ir/execution_dialect.py](src/neurosym/ir/execution_dialect.py)
  - [src/neurosym/ir/passes/](src/neurosym/ir/passes/)
  - [src/neurosym/kernels/dense.py](src/neurosym/kernels/dense.py)
  - [src/neurosym/kernels/sparse.py](src/neurosym/kernels/sparse.py)
  - [src/neurosym/data/types.py](src/neurosym/data/types.py)
  - [src/neurosym/data/store.py](src/neurosym/data/store.py)
  - [src/neurosym/proof/tracer.py](src/neurosym/proof/tracer.py)
  - [src/neurosym/perception/adapters.py](src/neurosym/perception/adapters.py)
  - [src/neurosym/cli.py](src/neurosym/cli.py)
- Tests:
  - [tests/test_monotonicity.py](tests/test_monotonicity.py)
  - [tests/test_quantifiers.py](tests/test_quantifiers.py)
  - [tests/test_gradcheck_unrolled.py](tests/test_gradcheck_unrolled.py)
  - [tests/test_implicit_gradients.py](tests/test_implicit_gradients.py)
  - [tests/test_fixed_point_convergence.py](tests/test_fixed_point_convergence.py)
  - [tests/test_sparse_dense_parity.py](tests/test_sparse_dense_parity.py)
  - [tests/test_proof_replay.py](tests/test_proof_replay.py)
- Examples:
  - [examples/reachability.ipynb](examples/reachability.ipynb)
  - [examples/family_relations.ipynb](examples/family_relations.ipynb)

Component responsibilities
- Engine
  - Base engine defines lifecycle hooks for building execution plans, running forward reasoning, and exposing explanation artifacts.
  - Unrolled engine realizes finite-step forward-chaining with K iterations; suitable for MVP and debugging.
  - Implicit engine solves for an equilibrium; gradients computed at the fixed point with constant memory overhead in depth.
- Logic
  - Semirings provide soft connectives (e.g., product for conjunction and probabilistic sum for disjunction) with value clamping and epsilon safeguards.
  - Quantifiers implement soft universal and existential aggregation with stable numerical formulations (e.g., stabilized LSE).
  - Program model maps typed predicates, facts, and rules to IR constructs; parsing can be incremental after hand-authored programs.
- IR
  - High-level logic constructs preserved for analysis, verification, and proof extraction.
  - Mid-level tensor abstractions encode joins, projections, aggregations with density metadata and type blocks.
  - Low-level execution plan binds to device-specific PyTorch kernels with deterministic options where available.
- Kernels
  - Dense path leverages batched matmul and fused elementwise ops.
  - Sparse path uses CSR/COO and block-sparse patterns; dispatch depends on density heuristics.
- Data
  - Typed domains define per-argument sets (e.g., Person, Location), enabling shaped predicate tensors and block partitioning.
  - Stores maintain dense and sparse variants and support incremental updates during fixed-point iteration.
- Proof
  - Trace derivations as DAGs; compute stable content hashes for memoization and convergence checks.
  - Replay proofs to audit conclusions and compute attribution with gradient-based measures.
- Perception
  - Adapters transform outputs of external models into neural predicates, enabling end-to-end training across perception and reasoning.

Data model and typing
- Domains
  - Enumerated finite sets underpin predicate argument types (e.g., Person, Location).
  - Cardinalities drive tensor shapes and block sizes; domain registries validate consistency.
- Predicates
  - Unary predicates as vectors; binary as matrices; higher arity as tensors with type-aware axes.
  - Sparse representations store only non-zero confidence entries; dense for small or dense relations.
- Types and blocks
  - Argument types define block layouts (e.g., Person×Person for kinship); prevent ill-typed joins.

Soft semantics
- Value range
  - Truth values in continuous [0,1], clamped after each operation to preserve invariants.
- Connectives (default)
  - Conjunction via product for smooth credit assignment under independence assumptions; alternative norms configurable.
  - Disjunction via probabilistic sum; optional LSE approximation of max for existential aggregation.
- Quantifiers
  - Universal quantification via product or min over the domain; existential via probabilistic sum or LSE with a temperature.

Inference flow (unrolled)
- Initialize predicate stores from base facts (and optional neural predicates).
- For step 1 to K, evaluate rule bodies with typed joins and projections; merge head contributions via disjunction.
- Check for stabilization under a tolerance; stop early if no significant change.
- Train against supervised query values by minimizing a loss defined over target predicates.

Inference flow (implicit)
- Define the update operator as the composition of all rule applications and merges.
- Solve for an equilibrium using fixed-point methods with optional Anderson acceleration, damping, and stopping tolerances.
- Backpropagate via the implicit function theorem using Jacobian-vector products for constant-memory gradients.

IR overview and lowering
- Logic level
  - Represents rules, predicates, and quantifiers along with types and optional weights.
  - Amenable to dead rule elimination, common subexpression elimination, and proof extraction.
- Tensor level
  - Expresses typed joins, projections, unions, and clamps with explicit density and block metadata.
  - Facilitates cost-based join ordering and kernel selection independent of concrete device APIs.
- Execution level
  - Binds to specific PyTorch kernels and device placements; encodes deterministic flags and precision choices.
- Lowering pipeline
  - Normalize and type-check logic constructs.
  - Infer shapes and select density (dense vs sparse) per op using heuristics based on block sizes and observed sparsity.
  - Choose and fuse kernels where profitable (e.g., join plus project).
  - Inject proof hooks to capture derivation edges.
  - Emit executable plans for the selected engine.

Optimization considerations
- Join ordering
  - Simple cost models based on intermediate result sizes and sparsity; prune dominated plans.
- Kernel fusion
  - Fuse compatible elementwise operations into producer or consumer kernels to minimize memory traffic.
- Density switching
  - Threshold-based selection between dense and sparse representations; allow dynamic overrides in configs.

Numerical stability
- Clamp values to [0,1] after each connective and quantifier application.
- Use stabilized LSE by subtracting the maximum input before exponentiation.
- Introduce small epsilons in multiplicative chains to avoid underflow.
- Provide mixed-precision guidelines and tests to guard against precision-induced regressions.

Verification matrix (properties → tests)
- Monotonicity
  - Increasing premise values must not reduce any conclusion; verify via [tests/test_monotonicity.py](tests/test_monotonicity.py).
- Quantifier coherence
  - Validate identities expected under chosen norms; test in [tests/test_quantifiers.py](tests/test_quantifiers.py).
- Gradient correctness (unrolled)
  - Compare autograd gradients with numerical checks; see [tests/test_gradcheck_unrolled.py](tests/test_gradcheck_unrolled.py).
- Implicit gradients
  - Cross-check implicit gradients against deep unrolling and finite differences; see [tests/test_implicit_gradients.py](tests/test_implicit_gradients.py).
- Fixed-point convergence
  - Assert equivalence f(X*) ≈ X* within tolerance and cap iterations; see [tests/test_fixed_point_convergence.py](tests/test_fixed_point_convergence.py).
- Dense and sparse parity
  - Ensure agreement within a tolerance across density choices; see [tests/test_sparse_dense_parity.py](tests/test_sparse_dense_parity.py).
- Proof integrity
  - Hash stability and replay parity; see [tests/test_proof_replay.py](tests/test_proof_replay.py).
- Reproducibility
  - Fixed seeds and deterministic options where available; document exceptions.

Configuration and CLI
- Configuration files live under [configs/](configs/) and control:
  - Engine choice and parameters (e.g., iteration caps, tolerances).
  - Semiring and quantifier selections and their hyperparameters.
  - Density policies and sparse thresholds.
  - Device and precision settings.
  - Experiment seeds, logging, and profiling toggles.
- CLI entry point at [src/neurosym/cli.py](src/neurosym/cli.py) orchestrates runs from a config file path.

Interpretability and attribution
- Proof objects
  - Construct derivation DAGs for each derived fact, with nodes for base facts and rule applications.
- Stable hashing
  - Assign content-based identifiers to proof graphs to enable memoization and convergence checks.
- Replay and attribution
  - Recompute conclusions along individual proof paths and quantify contributions with gradient measures over inputs.

Perception adapters
- Adapters (vision/text)
  - Map external model outputs into soft predicate tensors; provide normalization and calibration controls.
- End-to-end learning
  - Allow gradients from logical losses to update perception modules; isolate via modular adapters to maintain decoupling.

Scalability notes
- Typed sparse joins
  - Use block-structured sparse matrices for binary predicates; consider hybrid sparse-dense evaluation where beneficial.
- Memory footprint
  - Prefer implicit gradients for deep recursion; for shallow tasks, unrolling remains a pragmatic baseline.

Figures

![System architecture](docs/figures/architecture.svg)
<em>System architecture: solid lines = forward data/truth tensor flow; dashed lines = backward gradients; dotted = future/prototype path.</em>

![IR lowering pipeline](docs/figures/ir-lowering.svg)
<em>IR lowering pipeline: Logic dialect → Tensor dialect → Execution dialect; typed sparse joins and backend selection at the mid-level.</em>

Cross-references
- Planning and milestones: [plan.md](plan.md)
- Positioning and competitive context: [docs/positioning.md](docs/positioning.md)
- Conceptual narrative and references: [paper.md](paper.md)

Glossary
- Domain: finite set of entities used to type predicate arguments.
- Predicate: relation over one or more domains represented as a tensor or sparse matrix.
- Semiring: algebraic structure defining soft connectives for conjunction and disjunction.
- Fixed point: stable state of predicate valuations under the update operator.
- IR: intermediate representation used to progressively lower logic to executable tensor programs.

Change log
- v0.1 (initial): MVP architecture, IR outline, verification mapping, and file layout references.