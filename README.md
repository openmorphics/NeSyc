# NeuroSym: Differentiable Neuro-Symbolic Reasoning Scaffold

## Overview
NeuroSym is a PyTorch-first scaffold for differentiable neuro-symbolic reasoning with typed predicates, semiring connectives, and fixed-point evaluation. It pairs a clear Python API with optional Rust-accelerated kernels for stabilized LogSumExp, typed-sparse joins, and composition.

For conceptual background, see the whitepaper [paper.md](paper.md:1) and the high-level architecture diagram [docs/figures/architecture.svg](docs/figures/architecture.svg:1). The codebase includes both an explicitly unrolled fixed-point engine and an implicit engine with Anderson acceleration, plus dense and typed-sparse kernels with an automatic selector.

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
