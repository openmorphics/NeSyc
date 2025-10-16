# Getting Started

CPU-first setup for development, testing, and docs.

## 1) Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## 2) Install the package (editable) and core tools

```bash
pip install -e .
pip install pytest
```

## 3) Install PyTorch (CPU wheels)

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

## 4) Optional: build the Rust FFI with maturin

```bash
pip install maturin
python -m maturin develop --release -m crates/neurosym-ffi/Cargo.toml
```

This compiles the optional Rust bindings in [crates/neurosym-ffi/Cargo.toml](crates/neurosym-ffi/Cargo.toml:1) and makes them available to Python.

## 5) Run the test suite

```bash
pytest -q
```

## 6) Run the example notebooks

You can explore the examples:

- [examples/reachability.ipynb](examples/reachability.ipynb)
- [examples/family_relations.ipynb](examples/family_relations.ipynb)
- [examples/perception_bridge.ipynb](examples/perception_bridge.ipynb)

(Optional) If you need a notebook server:

```bash
pip install jupyter
jupyter lab
```

## 7) Build and serve the docs locally

```bash
pip install -r docs/requirements-docs.txt
mkdocs serve
```

Open http://127.0.0.1:8000/

---

## Troubleshooting

- maturin: command not found
  - Ensure your venv is active (`source .venv/bin/activate`) and run `pip install maturin`.
  - If you plan to build the Rust FFI, ensure a Rust toolchain is installed (e.g., `rustup toolchain install stable`).

- PyTorch install issues
  - Use the CPU wheels index shown above to avoid GPU/CUDA builds.
  - Verify your interpreter/venv: `which python` should point inside `.venv`.

- pytest or mkdocs not found
  - Install pytest with `pip install pytest`.
  - Install MkDocs tooling with `pip install -r docs/requirements-docs.txt`.

- Virtual environment not activating
  - Recreate it and re-activate:
    ```bash
    rm -rf .venv
    python3 -m venv .venv
    source .venv/bin/activate