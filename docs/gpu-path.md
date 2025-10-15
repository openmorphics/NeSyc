# GPU Path Decision Memo

Initial focus is CPU correctness and parity:
- Use PyO3/maturin for CPU wheels and PyTorch CPU builds in CI.
- For GPU kernels, prefer PyTorch C++/CUDA custom ops for numerical heavy paths (joins, reductions).
- Rust remains orchestration/control for CPU; GPU kernels integrated via PyTorch extension API.

Milestones:
- RC1/RC2 on CPU.
- Re-evaluate GPU after typed sparse joins and implicit differentiation stabilize with clear benchmarks.
