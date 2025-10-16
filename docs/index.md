# Neuro-Symbolic Reasoning Scaffold

A minimal, CPU-first scaffold unifying differentiable logic, e-graphs, and Rust-accelerated kernels.

Whitepaper: [paper.md](../paper.md)

![System architecture](figures/architecture.svg)

## What's inside

- Differentiable logic engines (unrolled and implicit) with proof tracing.
- E-graph-based symbolic rewriting for program optimization.
- Rust-core kernels with optional Python FFI via maturin.
- Perception adapters to bridge neural models and logic.

Use the left navigation to jump to Architecture, E-Graphs, Rust Core, Benchmarks, Verification, Positioning, and the API Reference.

## Build and serve docs manually

```bash
pip install -r docs/requirements-docs.txt
mkdocs serve
```

Open http://127.0.0.1:8000/.

## Quick links

- Getting Started: getting-started.md
- Architecture: architecture.md
- E-Graphs (Prototype): egraph.md
- Rust Core: rust-core.md
- Benchmarks: benchmarks.md
- Verification: verification.md
- Positioning: positioning.md
- API Reference: api.md