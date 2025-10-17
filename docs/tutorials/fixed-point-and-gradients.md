Title: Fixed Point & Gradients via IFT

Learning Outcomes
- Build MVP programs with compositional kernels.
- Run [python.ImplicitEngine.forward()](src/neurosym/engine/implicit.py:576) and interpret convergence metrics.
- Understand gradient flow via [python.ImplicitFixedPoint.backward()](src/neurosym/engine/implicit.py:120).

Setup
- Notebook: [examples/reachability.ipynb](examples/reachability.ipynb:1)
- Kernels: [python.compose_binary_dense()](src/neurosym/kernels/dense.py:18), [python.compose_binary_sparse()](src/neurosym/kernels/sparse.py:24)

Step-by-Step
1) Create predicate facts/program in [python.program](src/neurosym/logic/program.py:1).
2) Apply one-step updates using [python.ImplicitEngine._apply_once_static()](src/neurosym/engine/implicit.py:337).
3) Compare dense vs sparse kernels.
4) Inspect last_stats for convergence signals from [python.ImplicitEngine](src/neurosym/engine/implicit.py:292).

Checkpoint
- Confirm residual ≤ tol within max_iters for a small graph.

Assessment Rubric (outline)
- Correct setup and kernel use (40%)
- Convergence diagnostics (30%)
- Explanation of gradient pathway (30%)
