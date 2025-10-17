Rigorous scaffold for **Differentiable Neuro-Symbolic Reasoning**, tightly integrating **symbolic logic** with **differentiable computation** using PyTorch. Aims to make **logical inference as trainable as a neural net**—a fixed-point computation with gradients—while preserving the **structured rigor of symbolic reasoning**, all layered over a **compiler-style intermediate representation (IR)** and a verification-first design.

---

## 🔧 HIGH-LEVEL ARCHITECTURE: What's Being Built?

Imagine the system as a **logical reasoning engine** that behaves like a **deep neural network**: you feed it symbolic rules and facts, and it churns through inference steps, where **each logical rule is just another layer** in the network. Except here, the **"layers"** are not convolutions or attention blocks—they're **logical rules** implemented as **join-project-aggregate operations** on tensors.

Think of it like this:

> **Analogy: A Reasoning Refinery**
>
> Picture a **factory** where crude symbolic data (facts and rules) enters on one side and refined logical conclusions emerge from the other. Each factory station applies a rule or transformation. The clever trick: the entire factory is made of **soft gears**—every operation is smooth, differentiable, and gradient-aware. So you can **tune the behavior of the whole factory** based on desired outputs, just like you would a neural network.
>
> At its core, this factory keeps cycling data through the reasoning loop until no new conclusions arise—a **logical fixed point**—and gradients can be pushed back through every station, influencing earlier steps and even upstream perception models.

---

## 📐 KEY COMPONENTS AND CONCEPTS

Let’s build intuition and detail around the most important pieces:

---

### 1. **Semantics: Logic Meets Real Numbers**

**Soft Logic** replaces binary (true/false) logic with **truth values in [0,1]**.

> **Analogy: Temperature, not Switches**
>
> Traditional logic is like a light switch—either on or off. But here, facts are more like **dimmer switches**—they can be 0.3 true, 0.9 true, etc. This allows **differentiability** and **uncertainty** to flow through the system.

**T-norms and T-conorms**:

* AND: Use **product t-norm**: `a ⋅ b`
* OR: Use **probabilistic sum**: `a + b − ab`

Why these? Because they are **differentiable**, **monotonic**, and have **neutral elements** (`1` for AND, `0` for OR), enabling gradient-based optimization.

---

### 2. **Quantifiers: ∀ and ∃ as Differentiable Aggregates**

* **Universal quantification (∀)** → implemented as **product** or **min** over all domain values.
* **Existential quantification (∃)** → approximated via:

  [
  \text{LSE}(x) = \log \sum_i e^{x_i - \max x} + \max x
  ]

  This acts like a **"soft max"**, smooth and differentiable, giving credit to partially true contributors.

> **Analogy: Voting Systems**
>
> Think of ∃ as a **popular vote**—as long as **one member of the group votes "yes"** (even partially), the group vote is "yes-ish". ∀ is more like **a committee requiring unanimous agreement**—all must vote "yes" (or close to it).

---

### 3. **Fixed-Point Inference: Forward-Chaining Logic as Iteration**

Define an **update function** `f` that applies all rules and aggregates their effects.

* **UnrolledEngine**: Apply `f` for `K` steps, like a standard RNN/Transformer unrolling.
* **ImplicitEngine**: Solve for the **equilibrium** `X* = f(X*)`, and compute gradients **via the Implicit Function Theorem**.

> **Analogy: A Bowl of Marbles**
>
> Imagine placing marbles on a rubber sheet. Each step adjusts the shape of the sheet based on marble positions (rule effects), and the marbles roll accordingly (truth updates). Eventually, the system **settles into a configuration** where the surface no longer shifts—this is the **fixed point**.

Why go implicit?

* **Unrolled**: More interpretable but expensive in memory (especially for deep recursions).
* **Implicit**: Constant memory w.r.t. depth and **exact gradients at equilibrium**, making it more scalable for deep logical chains.

This parallels **Deep Equilibrium Models (DEQs)** used in neural nets.

---

### 4. **Typed Sparse Joins: Scaling with Semantics**

* Join predicates with well-typed constraints → prevents nonsense like `Person × City = City` joins.
* Use **sparse tensors** (COO/CSR) for memory-efficient execution.

> **Analogy: Lego Bricks**
>
> Each fact is like a Lego brick with a particular shape. You can only snap bricks together if the connector types match. Typing ensures only valid constructions happen, and sparsity ensures you're not wasting resources modeling impossible combinations.

---

### 5. **Intermediate Representation (IR): A Compiler for Reasoning**

Inspired by MLIR, the system breaks execution into layers:

* **Logic Dialect** → declarative rules (close to Datalog).
* **Tensor Dialect** → abstract operations like `join`, `project`, `aggregate`.
* **Execution Dialect** → concrete PyTorch ops, device-aware.

> **Analogy: Music Composition to Performance**
>
> * Composer’s score = Logic Dialect
> * MIDI instructions = Tensor Dialect
> * Actual audio waveform = Execution Dialect
>
> You can re-target the MIDI to a violin or a synthesizer (hardware retargeting), but the high-level melody remains invariant. Similarly, the IR allows **reasoning logic to port cleanly across hardware backends** in the future.

---

### 6. **Verification: Formal Confidence in Learning**

Verification is treated as a **first-class concern**.

CI pipeline ensures:

* Monotonicity: more input cannot yield less output.
* Quantifier duality (e.g. ∃¬x ≈ ¬∀x).
* Gradient correctness: autograd matches finite differences.
* Convergence of fixed-point: `||f(X) − X|| < ε`.

> **Analogy: An Engineering Stress Test**
>
> Like testing a bridge under simulated loads before letting people cross, the system is **continuously stress-tested for mathematical correctness**, stability, and gradient reliability—every time a change is made.

---

### 7. **Interpretability via Proof Objects and Attribution**

* Each fact can come with a **proof DAG** (directed acyclic graph).
* Gradients can be **attributed along proof paths**, like a logical SHAP value.

> **Analogy: Source Tracing in Journalism**
>
> Every conclusion has a **trail of sources**—you can trace which facts influenced it, how much, and whether any were misleading. You can even **replay** a proof to verify its logic.

---

## 🚀 ADVANCED FEATURES ROADMAP (BRIEFLY)

* **Soft Unification**: Replace exact matching with embedding similarity (e.g., Gaussian kernels).
* **Differentiable E-Graphs**: Relax hard equality saturation into soft merges via continuous embeddings.
* **Perception Adapters**: Let neural nets (e.g. vision models) populate logical facts; gradients flow all the way through.
* **Causal Interventions**: Add `do(x)` style operators to test counterfactuals; inspired by Pearl.

---

## 📊 SUMMARY OF SYSTEM BENEFITS

| Feature                  | Benefit                                      |
| ------------------------ | -------------------------------------------- |
| Differentiable Logic     | End-to-end training with gradient flow       |
| IR Stack                 | Optimization, verification, backend-flexible |
| Implicit Inference       | Memory and depth scalability                 |
| Verification Framework   | Trustworthy, reproducible reasoning          |
| Proof DAGs + Attribution | Interpretability and auditability            |
| Typed Sparse Joins       | Scalability to real-world KGs                |
| Modular Design           | Expandable to causality, perception, etc.    |

---


## Overview NeuroSym: Differentiable Neuro-Symbolic Reasoning ScaffoldNeuroSym is a PyTorch-first scaffold for differentiable neuro-symbolic reasoning with typed predicates, semiring connectives, and fixed-point evaluation. It pairs a clear Python API with optional Rust-accelerated kernels for stabilized LogSumExp, typed-sparse joins, and composition.

For conceptual background, see theepaper [paper.md](paper.md:1) and the high-level architecture diagrams [docs/figures/architecture.svg](docs/figures/architecture.svg:1). The codebase includes both an explicitly unrolled fixed-point engine and an implicit engine with Anderson acceleration, plus dense and typed-sparse kernels with an automatic selector.

## Quickstart

### Environment
Use CPU-first instructions by default.
```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -U pip wheel
pip install -e .
pip install -U torch pytest
```

### Optional Rust FFI build (CPU)
Install the Rust-accelerated extension locally. This path is forward-only for now.
```sh
python -m maturin develop --release -m crates/neurosym-ffi/Cargo.toml
```

### Run tests
```sh
pytest -q
```

### Basic usage
Create a small program with Copy and Compose rules, then run both engines.
- Create Program and rules via [python.Program()](src/neurosym/logic/program.py:41), [python.CopyRule()](src/neurosym/logic/program.py:24), [python.ComposeRule()](src/neurosym/logic/program.py:31)
- Run [python.UnrolledEngine()](src/neurosym/engine/unrolled.py:20) and [python.ImplicitEngine()](src/neurosym/engine/implicit.py:297) on a tiny example

```python
import torch
from neurosym.logic.program import Program, CopyRule, ComposeRule
from neurosym.engine.unrolled import UnrolledEngine
from neurosym.engine.implicit import ImplicitEngine

# Tiny graph: 0->1->2->3
N = 4
edge = torch.tensor([
    [0., 1., 0., 0.],
    [0., 0., 1., 0.],
    [0., 0., 0., 1.],
    [0., 0., 0., 0.],
], dtype=torch.float32)

pred_shapes = {"edge": (N, N), "path": (N, N)}
facts = {"edge": edge}
rules = [
    CopyRule(head="path", source="edge"),
    ComposeRule(head="path", left="path", right="edge"),  # transitive closure pattern
]

prog = Program(predicate_shapes=pred_shapes, facts=facts, rules=rules)

# Unrolled fixed-point (explicit iterations + early stopping)
u = UnrolledEngine(max_steps=32, tol=1e-6, kernel_selection="auto", sparse_threshold=0.05)
store_u = u.forward(prog)
print("Unrolled path:\n", store_u["path"])

# Implicit fixed-point (Anderson acceleration + implicit gradients)
imp = ImplicitEngine(max_iters=200, tol=1e-6, solver="anderson", anderson_m=5)
store_i = imp.forward(prog)
print("Implicit path:\n", store_i["path"])
```

## Configuration
Reference the canonical configuration in [configs/mvp.yaml](configs/mvp.yaml:1). Key tips:
- engine: unrolled | implicit
  - implicit.{solver,anderson_m,tol,...} tune fixed-point and linear-solve particulars
- kernels: selection (auto|dense|sparse), backend (auto|python|rust), sparse_threshold
- causal: interventions stub (see [python.InterventionSet](src/neurosym/logic/causal.py:60))

Example (YAML):
```yaml
engine: implicit
implicit:
  solver: anderson
  anderson_m: 5
  tol: 1e-6
kernels:
  selection: auto
  backend: auto   # python|rust|auto
  sparse_threshold: 0.05
```

## Examples
- Notebooks: [examples/reachability.ipynb](examples/reachability.ipynb:1), [examples/family_relations.ipynb](examples/family_relations.ipynb:1), [examples/perception_bridge.ipynb](examples/perception_bridge.ipynb:1)

## Developer docs
Serve the MkDocs site locally:
```sh
pip install -r docs/requirements-docs.txt && mkdocs serve
```
See navigation in [mkdocs.yml](mkdocs.yml:1) and API pages in [docs/api.md](docs/api.md:1).

## Release process (manual)
No CI or publishing changes in this subtask; manual steps only.

- Pre-release checks
  ```sh
  pytest -q
  cargo test -p neurosym-core
  # Optional, not in CI:
  cargo bench -p neurosym-core
  ```
  Also open/run example notebooks to sanity-check end-to-end paths.

- Version bump
  - Update [CHANGELOG.md](CHANGELOG.md:1)
  - Set version in [pyproject.toml](pyproject.toml:1) if applicable

- Tag and push
  ```sh
  git tag v0.1.0
  git push --tags
  ```

- Optional: local wheels for test install (Python + Rust FFI)
  ```sh
  python -m maturin build --release -m crates/neurosym-ffi/Cargo.toml
  ```

- No automated publish in this subtask; future CI can add release workflows.
