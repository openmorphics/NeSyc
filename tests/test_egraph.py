from __future__ import annotations

import math
from typing import List, Tuple

import torch
import pytest

from neurosym.egraph import (
    EGraph,
    ENode,
    SoftMergeConfig,
    RewriteRule,
    Var,
)


def _to_struct(seq: List[ENode]) -> List[Tuple[str, Tuple[int, ...]]]:
    return [(n.op, n.children) for n in seq]


def test_commutativity_soft_merge():
    torch.manual_seed(0)

    ops = {"add": 0, "a": 1, "b": 2}
    cfg = SoftMergeConfig(similarity="cosine", tau=20.0, merge_thresh=1e-6, max_iters=4)
    eg = EGraph(ops_table=ops, dim=16, merge_cfg=cfg)

    ea = eg.add_enode("a", ())
    eb = eg.add_enode("b", ())
    eab = eg.add_enode("add", (ea, eb))
    eba = eg.add_enode("add", (eb, ea))

    rule = RewriteRule(
        lhs=("add", (Var("x"), Var("y"))),
        rhs=("add", (Var("y"), Var("x"))),
        commutative=True,
    )

    sim_before = eg.similarity(eab, eba).item()
    stats = eg.saturate([rule], max_iters=3)
    sim_after = eg.similarity(eab, eba).item()

    # Expect high similarity and non-decreasing after saturation
    assert sim_after >= 0.9
    assert sim_after + 1e-6 >= sim_before

    # Extraction should pick a consistent representative across both roots
    ext1 = eg.extract(eab)
    ext2 = eg.extract(eba)

    s1 = _to_struct(ext1)
    s2 = _to_struct(ext2)
    # Compare roots (last in post-order)
    assert s1[-1][0] == "add" and s2[-1][0] == "add"
    # Children should be the same ordered pair due to deterministic tie-break
    assert s1[-1][1] == s2[-1][1]


def test_associativity_saturation():
    torch.manual_seed(42)

    ops = {"add": 0, "a": 1, "b": 2, "c": 3}
    cfg = SoftMergeConfig(similarity="cosine", tau=20.0, merge_thresh=1e-6, max_iters=6)
    eg = EGraph(ops_table=ops, dim=16, merge_cfg=cfg)

    ea = eg.add_enode("a", ())
    eb = eg.add_enode("b", ())
    ec = eg.add_enode("c", ())

    eab = eg.add_enode("add", (ea, eb))
    e1 = eg.add_enode("add", (eab, ec))  # add(add(a,b), c)

    ebc = eg.add_enode("add", (eb, ec))
    e2 = eg.add_enode("add", (ea, ebc))  # add(a, add(b,c))

    # Associativity both ways
    assoc_lr = RewriteRule(
        lhs=("add", (("add", (Var("x"), Var("y"))), Var("z"))),
        rhs=("add", (Var("x"), ("add", (Var("y"), Var("z"))))),
        commutative=False,
    )
    assoc_rl = RewriteRule(
        lhs=("add", (Var("x"), ("add", (Var("y"), Var("z"))))),
        rhs=("add", (("add", (Var("x"), Var("y"))), Var("z"))),
        commutative=False,
    )

    sim_before = eg.similarity(e1, e2).item()
    stats = eg.saturate([assoc_lr, assoc_rl], max_iters=6)
    sim_after = eg.similarity(e1, e2).item()

    # Ensure similarity increased substantially and is reasonably high
    assert sim_after + 1e-6 >= sim_before
    assert sim_after >= 0.7

    # Both e-classes should contain both shapes as members
    lhs_node = ENode("add", (eab, ec))
    rhs_node = ENode("add", (ea, ebc))
    assert lhs_node in eg.classes[e1].nodes
    assert rhs_node in eg.classes[e1].nodes
    assert lhs_node in eg.classes[e2].nodes
    assert rhs_node in eg.classes[e2].nodes


def test_soft_synonym_merge_with_embeddings():
    torch.manual_seed(7)

    ops = {"USA": 0, "United_States": 1}
    cfg = SoftMergeConfig(similarity="cosine", tau=3.0, merge_thresh=1e-6, max_iters=2)
    eg = EGraph(ops_table=ops, dim=16, merge_cfg=cfg)

    # Manually nudge op embeddings to be close in vector space
    with torch.no_grad():
        base = torch.randn(eg.dim, dtype=eg.op_embed.weight.dtype)
        eg.op_embed.weight[ops["USA"]].copy_(base)
        eg.op_embed.weight[ops["United_States"]].copy_(base + 0.01 * torch.randn_like(base))

    e1 = eg.add_enode("USA", ())
    e2 = eg.add_enode("United_States", ())

    s_before = eg.similarity(e1, e2).item()
    w1_before = eg.classes[e1].soft_weight.item()
    w2_before = eg.classes[e2].soft_weight.item()

    eg.soft_merge(e1, e2)

    s_after = eg.similarity(e1, e2).item()
    w1_after = eg.classes[e1].soft_weight.item()
    w2_after = eg.classes[e2].soft_weight.item()

    assert s_after + 1e-6 >= s_before
    assert w1_after > w1_before
    assert w2_after > w2_before


def test_extract_greedy_is_stable():
    torch.manual_seed(123)

    ops = {"add": 0, "a": 1, "b": 2, "c": 3, "d": 4}
    cfg = SoftMergeConfig(similarity="cosine", tau=20.0, merge_thresh=1e-6, max_iters=6)
    eg = EGraph(ops_table=ops, dim=16, merge_cfg=cfg)

    ea = eg.add_enode("a", ())
    eb = eg.add_enode("b", ())
    ec = eg.add_enode("c", ())
    ed = eg.add_enode("d", ())

    eab = eg.add_enode("add", (ea, eb))
    ecd = eg.add_enode("add", (ec, ed))
    root1 = eg.add_enode("add", (eab, ecd))
    # Add an alternate form to create choice during extraction
    root2 = eg.add_enode("add", (ea, eg.add_enode("add", (eb, ecd))))

    # Rules: commutativity and associativity to populate alternatives
    comm = RewriteRule(lhs=("add", (Var("x"), Var("y"))), rhs=("add", (Var("y"), Var("x"))), commutative=True)
    assoc_lr = RewriteRule(
        lhs=("add", (("add", (Var("x"), Var("y"))), Var("z"))),
        rhs=("add", (Var("x"), ("add", (Var("y"), Var("z"))))),
    )
    assoc_rl = RewriteRule(
        lhs=("add", (Var("x"), ("add", (Var("y"), Var("z"))))),
        rhs=("add", (("add", (Var("x"), Var("y"))), Var("z"))),
    )

    eg.saturate([comm, assoc_lr, assoc_rl], max_iters=5)

    ext1_a = _to_struct(eg.extract(root1))
    ext1_b = _to_struct(eg.extract(root1))
    ext2_a = _to_struct(eg.extract(root2))
    ext2_b = _to_struct(eg.extract(root2))

    # Deterministic per-root with fixed seed
    assert ext1_a == ext1_b
    assert ext2_a == ext2_b


def test_saturate_returns_analysis_metrics():
   torch.manual_seed(0)

   ops = {"add": 0, "a": 1, "b": 2}
   cfg = SoftMergeConfig(similarity="cosine", tau=10.0, merge_thresh=1e-6, max_iters=2)
   eg = EGraph(ops_table=ops, dim=8, merge_cfg=cfg)

   ea = eg.add_enode("a", ())
   eb = eg.add_enode("b", ())
   eg.add_enode("add", (ea, eb))

   rule = RewriteRule(
       lhs=("add", (Var("x"), Var("y"))),
       rhs=("add", (Var("y"), Var("x"))),
       commutative=True,
   )

   stats = eg.saturate([rule], max_iters=2)
   assert "applied_per_iter" in stats and "analysis_per_iter" in stats and "iters" in stats
   assert stats["iters"] == len(stats["applied_per_iter"]) == len(stats["analysis_per_iter"])
   for entry in stats["analysis_per_iter"]:
       assert "mean_embed_norm" in entry and "mean_soft_weight" in entry