# Differentiable e-graphs (exploratory)

This document introduces a lightweight, research-oriented prototype of a differentiable e-graph with soft merges, limited rewriting, and greedy extraction. It is self-contained and does not modify or integrate with existing engines.

## Background: e-graphs and equality saturation

An e-graph represents a set of expressions compactly by grouping equivalent expressions into equivalence classes (e-classes). Each e-class contains one or more e-nodes (operator and child references). Traditional equality saturation repeatedly applies rewrite rules, adding equivalent expressions into the e-graph until a fixpoint or resource bound is reached, then extracts a “best” expression according to a cost model.

## Prototype overview

This prototype replaces discrete union operations in the forward pass with a differentiable “soft merge.” Rather than collapsing two e-classes into one, we update their internal soft weights and embeddings based on a similarity score, allowing gradients to flow through the structure.

Core APIs live in:
- Engine and data structures: [src/neurosym/egraph/engine.py](../src/neurosym/egraph/engine.py)
- Pattern-based rewrites: [src/neurosym/egraph/rewrite.py](../src/neurosym/egraph/rewrite.py)
- Convenience exports: [src/neurosym/egraph/__init__.py](../src/neurosym/egraph/__init__.py)

Key public objects:
- EGraph: differentiable e-graph module with op embeddings and e-classes.
- ENode: single expression node referencing child e-class IDs.
- EClass: container with member nodes, a soft confidence, and a learned embedding.
- RewriteRule, Var: minimal matcher with unary/binary support and simple templates.
- SoftMergeConfig: hyperparameters for similarity, thresholds, and iterations.

## Design details

- Class embedding
  - Node embedding: op_embed + mean(child_embeddings)
  - Class embedding: blended across member node embeddings using child-derived weights. We use a normalized weighted average. The prototype also computes a noisy-OR style aggregate confidence (not directly returned) for numerical stability context.
- Similarity
  - Cosine: sim = sigmoid(tau · cos(u, v)), clamped to (eps, 1−eps).
  - RBF: sim = exp(−||u − v||² / (2σ²)), clamped to (eps, 1−eps).
- Soft merge
  - For e-classes e1, e2 with similarity α:
    - embedding ← (1−α)·emb + α·other_emb  (applied symmetrically to both)
    - soft_weight ← noisy_or(soft_weight, α) using a stable log1p form
  - No discrete union-find changes are used in forward computation (union-find is kept only for bookkeeping).
- Saturation
  - Iteratively match rules, instantiate RHS templates, and soft-merge source e-class with the template e-class while the similarity exceeds a threshold.
  - Stop when reaching max iterations or no merges above the threshold.
- Extraction (greedy)
  - For each e-class, choose the member node minimizing:
      cost = −log(soft_weight + ε) − mean_i log(child_soft_weight_i + ε)
  - Recurse deterministically over chosen children and return a post-order list.

## Limitations

- Soft merges approximate equivalence but do not guarantee confluence or exact equality.
- Matcher supports unary and binary operators; constants are modeled as 0-arity ops.
- Saturation is capped by iteration and threshold; it is not an optimality procedure.
- Extraction is a greedy heuristic. No global cost optimality is guaranteed.
- This is intended for experimentation; do not rely on it for production equivalence.

## Usage example

```python
import torch
from neurosym.egraph import EGraph, SoftMergeConfig, RewriteRule, Var

# Fixed seed and CPU usage for determinism
torch.manual_seed(0)

# Define an operator vocabulary
ops = {"add": 0, "a": 1, "b": 2}

# Configure soft merges (cosine similarity with high temperature)
cfg = SoftMergeConfig(similarity="cosine", tau=20.0, merge_thresh=1e-6, max_iters=4)

# Create the e-graph
eg = EGraph(ops_table=ops, dim=16, merge_cfg=cfg)

# Add constants and compound nodes
ea = eg.add_enode("a", ())
eb = eg.add_enode("b", ())
eab = eg.add_enode("add", (ea, eb))
eba = eg.add_enode("add", (eb, ea))

# Define a commutativity rule
comm = RewriteRule(
    lhs=("add", (Var("x"), Var("y"))),
    rhs=("add", (Var("y"), Var("x"))),
    commutative=True,
)

# Saturate (soft)
stats = eg.saturate([comm], max_iters=3)

# Extract a single representative from a root e-class
representative_nodes = eg.extract(eab)  # post-order list of ENode
print("Extraction (post-order):", [(n.op, n.children) for n in representative_nodes])
```

## Numerics and stability

- All calculations are CPU-first, pure PyTorch.
- Probabilistic OR uses log1p on complements for stability.
- Similarities are clamped to (eps, 1−eps).
- Embedding and weight updates are convex, preventing explosions.
- Determinism: seed torch and keep dtype=float32 on CPU in tests.

## Future work

- Differentiable union-find or relaxed hard merges for better global coherence.
- Batched pattern matching on GPU for throughput.
- Learned scorers for cost-based extraction instead of greedy local heuristics.
- Integration with the logic engine and IR lowering flow once the design settles.

## Stats returned by saturation

Calling `stats = eg.saturate(rules, max_iters=...)` returns a summary dictionary with:

- `iters`: number of outer iterations executed
- `applied_per_iter`: list with the number of rewrites applied at each iteration
- `analysis_per_iter`: list of analysis snapshots per iteration, each containing:
  - `mean_embed_norm`: mean L2 norm of e-class embeddings after refresh
  - `mean_soft_weight`: mean soft weight across e-classes

These metrics are intended for diagnostics and do not affect forward computation.