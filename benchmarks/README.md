# NeuroSym Benchmark Harness

Lightweight, opt-in benchmarking to compare:
- Kernel composition: dense vs sparse ([python.compose_binary_dense()](src/neurosym/kernels/dense.py:1) vs [python.compose_binary_sparse()](src/neurosym/kernels/sparse.py:1)) via selector [python.compose_binary_select()](src/neurosym/kernels/__init__.py:35)
- Engine inference: [python.UnrolledEngine](src/neurosym/engine/unrolled.py:20) vs [python.ImplicitEngine](src/neurosym/engine/implicit.py:289)

The harness uses the public engine factory [python.make_engine()](src/neurosym/engine/__init__.py:7) to match config shapes and records minimal run statistics from `engine.last_stats` without changing public APIs.

IMPORTANT
- Benchmarks are NOT executed in CI by default.
- Intended for local runs or ad-hoc GitHub workflow_dispatch workflows only.

## Quick start

1) Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
```

2) Install the package in editable mode and required deps
```bash
pip install -e .
pip install pyyaml
# CPU-only PyTorch wheels fallback:
pip install -U torch || pip install --index-url https://download.pytorch.org/whl/cpu torch
```

3) Run a benchmark
```bash
# Engine + kernel microbench (small dense)
python benchmarks/harness.py --config configs/benchmarks/small_dense.yaml --trials 5 --out benchmarks/results/small_dense.json

# Sparse, medium-size (engine + kernel)
python benchmarks/harness.py --config configs/benchmarks/medium_sparse.yaml --trials 3 --out benchmarks/results/medium_sparse.json
```

4) Optional: kernel-only microbench
```bash
python benchmarks/harness.py --config configs/benchmarks/small_sparse.yaml --task kernel --trials 10
```

5) Optional: engine-only
```bash
python benchmarks/harness.py --config configs/benchmarks/small_sparse.yaml --task engine --trials 5
```

6) Self-check (very fast)
```bash
python benchmarks/harness.py --selftest --out benchmarks/results/selftest.json
```

## Configuration

YAML files live under `configs/benchmarks/`. The harness expects the following top-level keys:

- `task`: `kernel` | `engine` | `both`
- `sizes`: `X`, `Z`, `Y` (ints)
- `sparsity`: `p_r`, `p_s` (floats in [0,1], only meaningful for sparse; omitted implies dense/uniform facts)
- `engine`: `unrolled` | `implicit`
- `implicit`: `solver`, `anderson_m`, `anderson_damping`, `max_iters`, `tol`, `lin_solve`, `max_lin_iters`, `lin_tol`, `lin_damping`
- `kernels`: `selection` (`auto|dense|sparse`), `sparse_threshold` (float)
- `trials`: default trial count override
- `dtype`: e.g., `"float32"`
- `device`: `"cpu"` or `"cuda"` (if available)

Examples provided:
- [configs/benchmarks/small_dense.yaml](configs/benchmarks/small_dense.yaml)
- [configs/benchmarks/small_sparse.yaml](configs/benchmarks/small_sparse.yaml)
- [configs/benchmarks/medium_sparse.yaml](configs/benchmarks/medium_sparse.yaml)

## How it works

- Program construction: The harness builds a simple reachability-like program with base relations `R[X,Z]` and `S[Z,Y]` sampled by Bernoulli mask then uniform values. It derives `T[X,Y]` via a single compose rule:
  - [python.ComposeRule](src/neurosym/logic/program.py:31) and [python.Program](src/neurosym/logic/program.py:41) are used.
- Engine benchmark:
  - Chooses engine via [python.make_engine()](src/neurosym/engine/__init__.py:7) using the same config shape as `configs/mvp.yaml`.
  - Calls `engine.forward(program, device=..., dtype=...)`.
  - Collects wall time per trial with `time.perf_counter()`.
  - Reads `engine.last_stats` when present:
    - Unrolled: iterations, converged, residual, tol, kernel_selection, sparse_threshold.
    - Implicit: adds solver, anderson params, linear-solve params.
- Kernel microbench:
  - Directly times [python.compose_binary_select()](src/neurosym/kernels/__init__.py:35) with `selection="dense"` and `selection="sparse"` on random matrices of the requested sizes and sparsity.
- Reproducibility:
  - Seed order: `NS_BENCH_SEED` environment variable (if present) overrides any config-provided seed; else defaults to a fixed seed.

## Output

JSON written under `benchmarks/results/` by default, including a config snapshot.

Schema example (abbreviated):
```json
{
  "schema_version": 1,
  "created_at": "2025-01-01T00:00:00Z",
  "config": {
    "task": "both",
    "sizes": {"X": 128, "Z": 128, "Y": 128},
    "sparsity": {"p_r": 1.0, "p_s": 1.0},
    "engine": "unrolled",
    "implicit": {"solver": "anderson", "anderson_m": 5, "anderson_damping": 1.0, "max_iters": 200, "tol": 1e-6,
                 "lin_solve": "neumann", "max_lin_iters": 64, "lin_tol": 1e-6, "lin_damping": 1.0},
    "kernels": {"selection": "auto", "sparse_threshold": 0.05},
    "trials": 5,
    "dtype": "float32",
    "device": "cpu",
    "seed": 123
  },
  "engine": {
    "trials": [
      {"time_s": 0.0123, "iterations": 7, "converged": true, "residual": 1e-7, "kernel_selection": "auto", "sparse_threshold": 0.05}
    ],
    "summary": {"mean_time_s": 0.0123, "std_time_s": 0.0005}
  },
  "kernel": {
    "dense": {"trials": [{"time_s": 0.0012}], "summary": {"mean_time_s": 0.0012, "std_time_s": 0.0}},
    "sparse": {"trials": [{"time_s": 0.0009}], "summary": {"mean_time_s": 0.0009, "std_time_s": 0.0}}
  }
}
```

- Engine stats source:
  - [python.UnrolledEngine.forward()](src/neurosym/engine/unrolled.py:70) sets `self.last_stats` with iterations/residual/converged and kernel settings.
  - [python.ImplicitEngine.forward()](src/neurosym/engine/implicit.py:529) sets `self.last_stats` including solver and acceleration details.

## Determinism

- Use `NS_BENCH_SEED=...` to make samples repeatable:
```bash
NS_BENCH_SEED=2025 python benchmarks/harness.py --config configs/benchmarks/small_sparse.yaml --trials 3
```

## CI policy

- Benchmarks are not part of the pytest suite and are not executed in default CI ([yaml](.github/workflows/ci.yml:1)).
- To run in CI manually, create a separate workflow with `workflow_dispatch` and call the harness with a conservative config to avoid timeouts. Do not add long-running benches to required checks.

## Notes

- No GPU-specific instrumentation is included.
- No memory profiling is performed.
- If `pyyaml` is missing, install with `pip install pyyaml`.
- If PyTorch is not installed, install CPU wheels as noted above.