# Contributing

- Use a local venv: \`python3 -m venv .venv && . .venv/bin/activate\`
- Install dev deps: \`pip install -e .[dev]\`
- Build Rust ext locally: \`maturin develop -m crates/neurosym-ffi/Cargo.toml --release\`
- Run checks: \`pre-commit run --all-files && pytest -q\`

Please open an issue before large changes. See [docs/architecture.md](docs/architecture.md) and [docs/rust-core.md](docs/rust-core.md).
