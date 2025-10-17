# Contributing

- Use a local venv: \`python3 -m venv .venv && . .venv/bin/activate\`
- Install dev deps: \`pip install -e .[dev]\`
- Build Rust ext locally: \`maturin develop -m crates/neurosym-ffi/Cargo.toml --release\`
- Run checks: \`pre-commit run --all-files && pytest -q\`

Please open an issue before large changes. See [docs/architecture.md](docs/architecture.md) and [docs/rust-core.md](docs/rust-core.md).


## Research Contributions and Artifacts

This project welcomes research-oriented contributions. To ensure reproducibility and clarity, please follow the policies below when contributing research code, data, results, or documentation.

- Scope and alignment
  - Contributions should align with the documented pillars in [docs/blueprints/academic-suite.md](docs/blueprints/academic-suite.md:1) and theory pages under [docs/theory](docs/theory/:1).
  - For core APIs and semantics, cross-reference public modules, e.g., [python.ImplicitEngine.forward()](src/neurosym/engine/implicit.py:576), [python.ImplicitFixedPoint.backward()](src/neurosym/engine/implicit.py:120), [python.forall_product()](src/neurosym/logic/quantifiers.py:20), [python.prob_sum_or()](src/neurosym/logic/semiring.py:36).

- Datasets and dataset cards
  - Provide a dataset registry entry (YAML/JSON) including: name, version, license, checksum, source, task, splits. Place registry files under a clearly named directory and reference them in docs.
  - Include a dataset card (markdown) describing provenance, intended use, limitations, and ethics.

- Experiments and configs
  - Use the standard harness [benchmarks/harness.py](benchmarks/harness.py:1) with configuration files under [configs/benchmarks](configs/benchmarks/:1) for reproducibility.
  - Pin all random seeds and log environment details (OS, Python, CUDA, package versions).

- Artifacts and results
  - Store machine-readable results under [benchmarks/results](benchmarks/results/:1). Prefer JSON/CSV with schema notes.
  - Include minimal plots or tables in [docs/benchmarks.md](docs/benchmarks.md:1) or a related page, referencing the exact config and commit SHA.

- Reproducibility checklist
  - Provide exact commands and steps to reproduce results, including any hardware requirements.
  - Pin documentation dependencies in [docs/requirements-docs.txt](docs/requirements-docs.txt:1) when docs are required to render math, diagrams, or API references with mkdocstrings.
  - Ensure MkDocs configuration remains valid; additions should be appended without breaking existing navigation in [mkdocs.yml](mkdocs.yml:1).

- Citation and attribution
  - Add or update the repository citation metadata in [CITATION.cff](CITATION.cff:1).
  - In papers and reports, cite the appropriate modules and pages using canonical references or permalinks.

- Ethics and licensing
  - Verify licenses of any included third-party assets and document restrictions.
  - Include statements on data privacy, bias, and limitations for new datasets or benchmarks.

- Submission checklist
  - [ ] Code passes CI (formatting, type checks, unit/integration tests).
  - [ ] Experiments are reproducible with provided configs and seeds.
  - [ ] Results and plots are stored and referenced in docs.
  - [ ] Documentation builds locally via `mkdocs build` with the dependencies in [docs/requirements-docs.txt](docs/requirements-docs.txt:1).
  - [ ] Citation metadata updated: [CITATION.cff](CITATION.cff:1).

If in doubt, open a draft PR early and link to the relevant design notes or blueprint sections.
