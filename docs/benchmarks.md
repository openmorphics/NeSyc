# Benchmarks

The benchmark harness ([benchmarks/harness.py](benchmarks/harness.py:1)) runs two kinds of measurements:
- Engine-level end-to-end runs (unrolled/implicit engines).
- Kernel microbenchmarks (dense vs sparse matrix composition).

Benchmarks are not run in CI by default.

## Configs

Sample YAML configs live under `configs/benchmarks/`:
- [configs/benchmarks/small_dense.yaml](configs/benchmarks/small_dense.yaml:1)
- [configs/benchmarks/small_sparse.yaml](configs/benchmarks/small_sparse.yaml:1)
- [configs/benchmarks/medium_sparse.yaml](configs/benchmarks/medium_sparse.yaml:1)
- [configs/benchmarks/baseline.yaml](configs/benchmarks/baseline.yaml:1)

Each config may specify:
- task: kernel | engine | both
- sizes: X, Z, Y
- sparsity: p_r, p_s (Bernoulli fill probability)
- engine: unrolled | implicit
- implicit: solver/tolerance options (if using implicit)
- kernels: selection/sparse_threshold
- dtype: float32|float64|...
- device: cpu|cuda
- trials: integer

## Usage

Install dependencies (CPU-first):
```bash
pip install -e .
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install pyyaml
```

Run with a config:
```bash
# Engine+kernel (default task: both)
python benchmarks/harness.py --config configs/benchmarks/small_dense.yaml

# Override trial count and write to a specific output path
python benchmarks/harness.py --config configs/benchmarks/small_sparse.yaml --trials 3 --out benchmarks/results/small_sparse-override.json

# Only kernel microbenchmarks
python benchmarks/harness.py --config configs/benchmarks/medium_sparse.yaml --task kernel

# Only engine runs
python benchmarks/harness.py --config configs/benchmarks/baseline.yaml --task engine

# Minimal self-test (writes a tiny JSON)
python benchmarks/harness.py --selftest
```

Outputs are written to `benchmarks/results/NAME-YYYYMMDD-HHMMSS.json` by default (auto-created).

## Output JSON schema (summary)

Top-level:
```json
{
  "schema_version": 1,
  "created_at": "2025-01-01T12:00:00Z",
  "config": {
    "task": "both",
    "sizes": {"X": 128, "Z": 128, "Y": 128},
    "sparsity": {"p_r": 1.0, "p_s": 1.0},
    "engine": "unrolled",
    "implicit": {...},
    "kernels": {"sparse_threshold": 0.05},
    "trials": 5,
    "dtype": "float32",
    "device": "cpu",
    "seed": 123
  },
  "engine": {
    "trials": [
      {
        "time_s": 0.0123,
        "iterations": 7,
        "converged": true,
        "residual": 1e-7,
        "tol": 1e-6,
        "solver": "anderson",
        "anderson_m": 5,
        "anderson_damping": 0.5,
        "lin_solve": "cg",
        "max_lin_iters": 64,
        "lin_tol": 1e-5,
        "lin_damping": 1e-3,
        "kernel_selection": "auto",
        "sparse_threshold": 0.05
      }
    ],
    "summary": {
      "mean_time_s": 0.0123,
      "std_time_s": 0.0011
    }
  },
  "kernel": {
    "dense": {
      "trials": [{"time_s": 0.0012}, {"time_s": 0.0011}],
      "summary": {"mean_time_s": 0.00115, "std_time_s": 0.00007}
    },
    "sparse": {
      "trials": [{"time_s": 0.0008}, {"time_s": 0.0009}],
      "summary": {"mean_time_s": 0.00085, "std_time_s": 0.00007}
    }
  }
}
```

Notes:
- `engine.trials[*]` includes timing plus diagnostic fields populated from `engine.last_stats` when available.
- `kernel.dense` and `kernel.sparse` compare implementations of composition under the same random draws.
- Device selection follows config; if `"cuda"` is chosen and not available, the harness falls back to CPU.

## Reproducibility and seeding

- The harness seeds Python, NumPy (if available), and PyTorch. You can override with environment variable `NS_BENCH_SEED` or config `seed`.
- Each run reports the resolved seed in the output JSON (`config.seed`).

## Caveats

- Benchmarks are CPU-first; use `device: "cpu"` unless you explicitly want CUDA and have a compatible install.
- Results vary with BLAS/PyTorch versions and hardware; prefer relative comparisons between configs on the same machine.
- Not executed in CI by default; run locally when needed.

## Rust benches

Rust microbenchmarks for the probabilistic-OR composition kernels live in [crates/neurosym-core/benches/compose.rs](crates/neurosym-core/benches/compose.rs:1). They benchmark the dense and typed-sparse kernels [rust.fn compose_binary_dense_prob_or()](crates/neurosym-core/src/lib.rs:69) and [rust.fn compose_binary_sparse_prob_or()](crates/neurosym-core/src/lib.rs:102) over small/medium sizes. Run locally:

```bash
# from workspace root
cargo bench -p neurosym-core

# or from the crate directory
cd crates/neurosym-core && cargo bench
```

Notes:
- Criterion settings are tuned for short runs (small sample sizes and sub-second measurement windows).
- CI does not run `cargo bench` by design.
## v0.1 baseline

v0.1.0 baseline: results captured at [benchmarks/results/v0.1-small.json](benchmarks/results/v0.1-small.json:1) from [configs/benchmarks/small_dense.yaml](configs/benchmarks/small_dense.yaml:1) on CPU.