This directory is where benchmark result JSON files are written by the harness.

- Results are NOT committed to the repository.
- Each run should write a new JSON named with the config stem and timestamp, e.g., `small_dense-20250101-120045.json`.

Schema (example, abbreviated):
{
  "schema_version": 1,
  "created_at": "2025-01-01T00:00:00Z",
  "config": {
    "task": "both",
    "sizes": {"X": 128, "Z": 128, "Y": 128},
    "sparsity": {"p_r": 1.0, "p_s": 1.0},
    "engine": "unrolled",
    "implicit": {
      "solver": "anderson",
      "anderson_m": 5,
      "anderson_damping": 1.0,
      "max_iters": 200,
      "tol": 1e-6,
      "lin_solve": "neumann",
      "max_lin_iters": 64,
      "lin_tol": 1e-6,
      "lin_damping": 1.0
    },
    "kernels": {"selection": "auto", "sparse_threshold": 0.05},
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
        "anderson_damping": 1.0,
        "lin_solve": "neumann",
        "max_lin_iters": 64,
        "lin_tol": 1e-6,
        "lin_damping": 1.0,
        "kernel_selection": "auto",
        "sparse_threshold": 0.05
      }
    ],
    "summary": {"mean_time_s": 0.0123, "std_time_s": 0.0005}
  },
  "kernel": {
    "dense": {
      "trials": [{"time_s": 0.0012}],
      "summary": {"mean_time_s": 0.0012, "std_time_s": 0.0}
    },
    "sparse": {
      "trials": [{"time_s": 0.0009}],
      "summary": {"mean_time_s": 0.0009, "std_time_s": 0.0}
    }
  }
}

Notes
- Do not check in numeric results. This file documents the format only.
- Files are produced by the harness at [benchmarks/harness.py](benchmarks/harness.py) using `--out` if specified, otherwise defaulting to this directory.