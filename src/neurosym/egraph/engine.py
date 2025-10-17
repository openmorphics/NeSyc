from __future__ import annotations

"""
Exploratory differentiable e-graph with soft merges, minimal rewrite engine,
and greedy extraction. CPU-first, pure PyTorch.

This module is intentionally small and self-contained. It does not change any
existing engines or logic modules.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional, Literal, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS_DEFAULT: float = 1e-7

@dataclass(frozen=True)
class ENode:
    """An expression node referencing child e-class IDs."""
    op: str
    children: Tuple[int, ...] = field(default_factory=tuple)


@dataclass
class EClass:
    """An equivalence class of e-nodes with a soft confidence and a representation."""
    id: int
    nodes: List[ENode]
    soft_weight: torch.Tensor  # scalar in (0,1)
    embedding: torch.Tensor    # representation (dim,)


@dataclass
class SoftMergeConfig:
    """Hyperparameters for soft merges and saturation."""
    similarity: Literal["cosine", "rbf"] = "cosine"
    tau: float = 10.0   # cosine temperature
    sigma: float = 0.5  # rbf bandwidth
    clamp_eps: float = EPS_DEFAULT
    max_iters: int = 8
    merge_thresh: float = 1e-3


class EGraph(nn.Module):
    """
    Lightweight differentiable e-graph with:
      - op embeddings
      - discrete union-find for bookkeeping (not used for soft merges)
      - e-classes storing member nodes, a soft confidence, and a representation
    """

    def __init__(self, ops_table: Dict[str, int], dim: int, merge_cfg: SoftMergeConfig):
        """
        Args:
            ops_table: mapping from op-name to index (fixed vocabulary)
            dim: embedding dimension
            merge_cfg: SoftMergeConfig
        """
        super().__init__()
        if not ops_table:
            raise ValueError("ops_table must be non-empty")
        self.ops_table: Dict[str, int] = dict(ops_table)
        self.idx2op: List[str] = [None] * len(self.ops_table)
        for k, v in self.ops_table.items():
            if not (0 <= v < len(self.ops_table)):
                raise ValueError(f"op index out of range for {k}={v}")
            self.idx2op[v] = k
        self.dim = int(dim)
        self.merge_cfg = merge_cfg

        self.op_embed = nn.Embedding(len(self.ops_table), self.dim)

        # Storage
        self.classes: List[EClass] = []
        self._enode2eclass: Dict[Tuple[int, Tuple[int, ...]], int] = {}

        # Union-Find (bookkeeping only)
        self.parent: List[int] = []
        self.rank: List[int] = []

        # Numeric helpers
        self.eps: float = float(self.merge_cfg.clamp_eps)

    # ------------------------- Core helpers -------------------------
    def _device(self) -> torch.device:
        return self.op_embed.weight.device

    def _dtype(self) -> torch.dtype:
        return self.op_embed.weight.dtype

    def _tensor(self, x: float) -> torch.Tensor:
        return torch.tensor(x, device=self._device(), dtype=self._dtype())

    @staticmethod
    def _prob_or(p: torch.Tensor, q: torch.Tensor, eps: float) -> torch.Tensor:
        """
        Stable probabilistic OR: 1 - (1-p)*(1-q)
        Implemented via log1p on complements for stability.
        """
        p = torch.clamp(p, eps, 1.0 - eps)
        q = torch.clamp(q, eps, 1.0 - eps)
        logc = torch.log1p(-p) + torch.log1p(-q)
        return 1.0 - torch.exp(logc)

    def _embed_enode(self, enode: ENode) -> torch.Tensor:
        """Compute embedding(enode) = op_embed + mean(child_embeds)."""
        if enode.op not in self.ops_table:
            raise KeyError(f"Unknown op '{enode.op}' not in ops_table")
        op_idx = self.ops_table[enode.op]
        op_vec = self.op_embed.weight[op_idx]
        if len(enode.children) == 0:
            child_mean = torch.zeros_like(op_vec)
        else:
            child_vecs = []
            for c in enode.children:
                if not (0 <= c < len(self.classes)):
                    raise IndexError(f"child eclass id {c} out of range")
                child_vecs.append(self.classes[c].embedding)
            child_mean = torch.stack(child_vecs, dim=0).mean(dim=0)
        return op_vec + child_mean

    # ------------------------- Public API -------------------------
    def add_enode(self, op: str, children: Tuple[int, ...]) -> int:
        """
        Add or intern an e-node. Returns the e-class id containing it
        (creating a new e-class if not already present).
        """
        if op not in self.ops_table:
            raise KeyError(f"op '{op}' not in ops_table")
        key = (self.ops_table[op], tuple(int(c) for c in children))
        if key in self._enode2eclass:
            return self._enode2eclass[key]

        # Validate children
        for c in children:
            if not (0 <= c < len(self.classes)):
                raise IndexError(f"child eclass id {c} out of range")

        enode = ENode(op=op, children=tuple(children))
        emb = self._embed_enode(enode).clone()
        w = self._tensor(0.5)

        eid = len(self.classes)
        self.classes.append(EClass(id=eid, nodes=[enode], soft_weight=w, embedding=emb))
        self._enode2eclass[key] = eid
        self.parent.append(eid)
        self.rank.append(0)
        return eid

    def eclass_embed(self, eid: int) -> torch.Tensor:
        """
        Compute a structure-driven class embedding by blending member node
        embeddings with weights derived from child confidences.
        """
        if not (0 <= eid < len(self.classes)):
            raise IndexError(f"eclass id {eid} out of range")
        ecl = self.classes[eid]
        if len(ecl.nodes) == 0:
            return torch.zeros(self.dim, device=self._device(), dtype=self._dtype())

        node_embeds: List[torch.Tensor] = []
        node_weights: List[torch.Tensor] = []
        for n in ecl.nodes:
            vec = self._embed_enode(n)
            node_embeds.append(vec)
            if len(n.children) == 0:
                w_child = self._tensor(1.0)
            else:
                w_child = torch.stack([self.classes[c].soft_weight for c in n.children]).mean()
            node_weights.append(torch.clamp(w_child, self.eps, 1.0 - self.eps))

        W = torch.stack(node_weights)  # (k,)
        V = torch.stack(node_embeds)   # (k, dim)
        # Noisy-OR aggregate weight (not returned, but computed per spec)
        _ = 1.0 - torch.exp(torch.log1p(-W).sum())
        Wn = W / (W.sum() + self._tensor(self.eps))
        blended = (Wn[:, None] * V).sum(dim=0)
        return blended

    def _repr(self, eid: int) -> torch.Tensor:
        """Current representation used for similarity: blend learned and structural."""
        ecl = self.classes[eid]
        struct = self.eclass_embed(eid)
        return 0.5 * (ecl.embedding + struct)

    def similarity(self, e1: int, e2: int) -> torch.Tensor:
        """
        Similarity in (0,1): cosine -> sigmoid(tau * cos); rbf -> exp(-||d||^2 / (2 sigma^2))
        """
        a = self._repr(e1)
        b = self._repr(e2)
        if self.merge_cfg.similarity == "cosine":
            # Use explicit cosine to avoid functional aliasing issues under some linters
            denom = torch.norm(a) * torch.norm(b) + self._tensor(self.eps)
            cos = torch.dot(a, b) / denom
            s = torch.sigmoid(self._tensor(self.merge_cfg.tau) * cos)
        elif self.merge_cfg.similarity == "rbf":
            diff = a - b
            dist2 = torch.dot(diff, diff)
            denom = 2.0 * (self.merge_cfg.sigma ** 2)
            s = torch.exp(-dist2 / self._tensor(denom))
        else:
            raise ValueError(f"Unknown similarity '{self.merge_cfg.similarity}'")
        return torch.clamp(s, self.eps, 1.0 - self.eps)

    def soft_merge(self, e1: int, e2: int) -> torch.Tensor:
        """
        Softly merge two e-classes by convexly blending their embeddings and
        increasing their soft weights via probabilistic OR. Discrete union-find
        is not modified.
        """
        alpha = self.similarity(e1, e2)
        a = self.classes[e1]
        b = self.classes[e2]
        # Blend embeddings
        a.embedding = (1.0 - alpha) * a.embedding + alpha * b.embedding
        b.embedding = (1.0 - alpha) * b.embedding + alpha * a.embedding
        # Update weights via noisy-OR
        a.soft_weight = self._prob_or(a.soft_weight, alpha, self.eps)
        b.soft_weight = self._prob_or(b.soft_weight, alpha, self.eps)
        return alpha

    # ------------------------- Saturation & Extraction -------------------------
    def saturate(self, rules: List["RewriteRule"], max_iters: Optional[int] = None) -> Dict[str, object]:
        """
        Iteratively apply rewrites and soft-merge sources with instantiated templates
        while similarity >= merge_thresh.

        Additionally runs a lightweight e-class analysis after each iteration to
        refresh class embeddings based on current members/children and report
        summary metrics. Returns a summary dict with per-iteration counts and analysis.
        """
        cap = int(max_iters) if max_iters is not None else int(self.merge_cfg.max_iters)
        thresh = float(self.merge_cfg.merge_thresh)
        stats_applied: List[int] = []
        analysis_per_iter: List[Dict[str, float]] = []

        for _it in range(cap):
            applied = 0
            # Snapshot of current classes; rules may add more
            eids = list(range(len(self.classes)))
            for eid in eids:
                for rule in rules:
                    matches = rule.match(self, eid)
                    for bind in matches:
                        tgt_eid = rule.apply(self, bind)
                        sim = self.similarity(eid, tgt_eid)
                        if sim.item() < thresh:
                            continue
                        self.soft_merge(eid, tgt_eid)
                        applied += 1
                        # Augment source e-class with the instantiated template node (for variety)
                        templ_enode = self._instantiate_rhs_enode(rule.rhs, bind)
                        if templ_enode not in self.classes[eid].nodes:
                            self.classes[eid].nodes.append(templ_enode)

            # Run a simple analysis pass to refresh embeddings and collect metrics
            with torch.no_grad():
                norms: List[float] = []
                weights: List[float] = []
                for _eid, ecl in enumerate(self.classes):
                    # Recompute structure-driven representation and cache it
                    ecl.embedding = self.eclass_embed(_eid)
                    norms.append(float(torch.norm(ecl.embedding).item()))
                    weights.append(float(ecl.soft_weight.item()))
                if norms:
                    mean_norm = float(sum(norms) / len(norms))
                else:
                    mean_norm = 0.0
                if weights:
                    mean_soft = float(sum(weights) / len(weights))
                else:
                    mean_soft = 0.0
                analysis_per_iter.append(
                    {"mean_embed_norm": mean_norm, "mean_soft_weight": mean_soft}
                )

            stats_applied.append(applied)
            if applied == 0:
                break

        return {
            "iters": len(stats_applied),
            "applied_per_iter": stats_applied,
            "analysis_per_iter": analysis_per_iter,
            "num_classes": len(self.classes),
            "num_nodes": sum(len(c.nodes) for c in self.classes),
        }

    def _instantiate_rhs_enode(self, rhs: Tuple[object, Tuple[object, ...]], bindings: Dict[str, int]) -> ENode:
        """
        Build the RHS ENode structure (without interning) from a pattern and bindings.
        """
        op, args = rhs
        child_eids: List[int] = []
        for a in args:
            if isinstance(a, Var):
                child_eids.append(bindings[a.name])
            elif isinstance(a, tuple):
                sub_eid = self._instantiate_rhs_eclass(a, bindings)
                child_eids.append(sub_eid)
            elif isinstance(a, str):
                child_eids.append(self.add_enode(a, ()))
            else:
                raise TypeError(f"Unsupported RHS arg type: {type(a)}")
        return ENode(op=str(op), children=tuple(child_eids))

    def _instantiate_rhs_eclass(self, rhs: Tuple[object, Tuple[object, ...]], bindings: Dict[str, int]) -> int:
        """Intern the RHS subtree and return its e-class id."""
        op, args = rhs
        child_eids: List[int] = []
        for a in args:
            if isinstance(a, Var):
                child_eids.append(bindings[a.name])
            elif isinstance(a, tuple):
                child_eids.append(self._instantiate_rhs_eclass(a, bindings))
            elif isinstance(a, str):
                child_eids.append(self.add_enode(a, ()))
            else:
                raise TypeError(f"Unsupported RHS arg type: {type(a)}")
        return self.add_enode(str(op), tuple(child_eids))

    def extract(self, root_eid: int) -> List[ENode]:
        """
        Greedy extraction of a single representative expression.
        For each e-class, pick the member node minimizing:
            cost = -log(soft_weight + eps) - mean_i log(child_soft_weight_i + eps)
        Recurses over chosen children and returns a deterministic post-order list.
        """
        visited: set[int] = set()
        result: List[ENode] = []

        def choose_node(eid: int) -> ENode:
            ecl = self.classes[eid]
            eps_t = self._tensor(self.eps)
            best_cost: float = float("inf")
            best_tie: Tuple[int, ...] | None = None
            best_node: Optional[ENode] = None
            for n in ecl.nodes:
                if len(n.children) == 0:
                    cost = float(-torch.log(ecl.soft_weight + eps_t).item())
                else:
                    child_ws = torch.stack([self.classes[c].soft_weight for c in n.children])
                    cost_children = -torch.log(child_ws + eps_t).mean().item()
                    cost = float(-torch.log(ecl.soft_weight + eps_t).item() + cost_children)
                tie = (self.ops_table[n.op],) + n.children
                key_cost = cost
                key_tie = tie
                if best_node is None or (key_cost, key_tie) < (best_cost, best_tie if best_tie is not None else ()):
                    best_cost = key_cost
                    best_tie = key_tie
                    best_node = n
            assert best_node is not None
            return best_node

        def dfs(eid: int):
            if eid in visited:
                return
            visited.add(eid)
            node = choose_node(eid)
            for c in node.children:
                dfs(c)
            result.append(node)

        dfs(root_eid)
        return result


# Local import to avoid circular types at module import time
from .rewrite import Var  # noqa: E402