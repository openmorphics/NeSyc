Title: Reproducible Workflows

Environment Pinning
- Use Python/PyTorch version pinning; capture docs deps from [docs/requirements-docs.txt](docs/requirements-docs.txt:1).

Seeds and Determinism
- Fix global seeds for PyTorch/NumPy; note nondeterministic kernels if any.

Logging and Artifacts
- Save JSON/CSV under [benchmarks/results](benchmarks/results/README.md:1) with metadata.

Harness Usage
- Orchestrate runs using [benchmarks/harness.py](benchmarks/harness.py:1) with configs [configs/benchmarks](configs/benchmarks/:1).
- Standardize CLI flags: --config, --seed; store summary metrics.

Reporting
- Provide result cards and ablation diffs; include commit SHA and env summary.
