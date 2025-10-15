import math
import torch
import torch.nn.functional as F

from neurosym.logic.unification import (
    SoftUnifier,
    SoftSymbolTable,
    Var,
)


def _build_table(const_names, pred_names, dim=8):
    table = SoftSymbolTable(dim=dim, dtype=torch.float32)
    table.add_constants(const_names)
    table.add_predicates(pred_names)
    return table


def test_similarity_bounds_and_symmetry():
    torch.manual_seed(0)
    uni = SoftUnifier(dim=8, similarity="cosine", tau=10.0, predicate_weight=1.0)
    table = _build_table(["a", "b", "c"], ["p", "q"], dim=8)

    a = table.idx_of_const("a")
    b = table.idx_of_const("b")
    p = table.idx_of_pred("p")
    q = table.idx_of_pred("q")

    s_ab = uni.score_constants(torch.tensor(a), torch.tensor(b), table)
    s_ba = uni.score_constants(torch.tensor(b), torch.tensor(a), table)
    eps = uni.clamp_eps

    assert s_ab.item() >= eps and s_ab.item() <= 1.0 - eps + 1e-6
    assert torch.allclose(s_ab, s_ba, atol=1e-6)

    spq = uni.score_predicates(torch.tensor(p), torch.tensor(q), table)
    sqp = uni.score_predicates(torch.tensor(q), torch.tensor(p), table)
    assert spq.item() >= eps and spq.item() <= 1.0 - eps + 1e-6
    assert torch.allclose(spq, sqp, atol=1e-6)


def test_atom_unify_parity_with_one_hot_embeddings():
    # Construct embeddings so identical symbols align, differing symbols are opposite.
    # This yields cosine = 1 for identical and cosine = -1 for differing.
    table = SoftSymbolTable(dim=2, dtype=torch.float32)
    table.add_constants(["c1", "c2"])
    table.add_predicates(["p", "q"])
    with torch.no_grad():
        table.constants.weight.data = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float32)
        table.predicates.weight.data = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float32)

    uni = SoftUnifier(dim=2, similarity="cosine", tau=1000.0, predicate_weight=1.0)
    with torch.no_grad():
        uni.tau.data.fill_(1000.0)

    p = table.idx_of_pred("p")
    q = table.idx_of_pred("q")
    c1 = table.idx_of_const("c1")
    c2 = table.idx_of_const("c2")

    # Identical atoms
    s_same = uni.score_atoms(
        torch.tensor(p),
        torch.tensor([c1]),
        torch.tensor(p),
        torch.tensor([c1]),
        table,
    )
    # Differing only in argument (cos = -1 for constants, -> sigmoid(-tau) ~ 0)
    s_diff_arg = uni.score_atoms(
        torch.tensor(p),
        torch.tensor([c1]),
        torch.tensor(p),
        torch.tensor([c2]),
        table,
    )
    # Differing only in predicate (cos = -1 for predicates, -> sigmoid(-tau) ~ 0)
    s_diff_pred = uni.score_atoms(
        torch.tensor(p),
        torch.tensor([c1]),
        torch.tensor(q),
        torch.tensor([c1]),
        table,
    )

    assert s_same.item() > 1.0 - 1e-4
    assert s_diff_arg.item() < 1e-4
    assert s_diff_pred.item() < 1e-4


def test_pattern_vs_ground_distributions_shape_and_sum():
    torch.manual_seed(0)
    C = 4
    consts = [f"c{i}" for i in range(C)]
    table = SoftSymbolTable(dim=4, dtype=torch.float32)
    table.add_constants(consts)
    table.add_predicates(["parent"])

    uni = SoftUnifier(dim=4, similarity="cosine", tau=10.0)

    parent = table.idx_of_pred("parent")
    # Pattern: parent(Var(0), Var(1))
    pat_args = [Var(0), Var(1)]
    # Ground atom: parent(c1, c2)
    g_args = torch.tensor([table.idx_of_const("c1"), table.idx_of_const("c2")], dtype=torch.long)

    out = uni.score_pattern_vs_ground(
        torch.tensor(parent), pat_args, torch.tensor(parent), g_args, table
    )
    score = out["score"]
    arg_dists = out["arg_dists"]

    assert isinstance(score, torch.Tensor)
    assert score.ndim == 0
    assert score.item() > 0.0 and score.item() < 1.0

    assert isinstance(arg_dists, list) and len(arg_dists) == 2
    for d in arg_dists:
        assert d.shape == (table.num_constants,)
        s = d.sum().item()
        assert abs(s - 1.0) < 1e-6
        assert (d >= 0).all() and (d <= 1).all()


def test_soft_unify_grad_flow_training_pairs():
    torch.manual_seed(42)
    # Positive synonym pairs and negatives
    pos_pairs = [("USA", "United States"), ("NYC", "New York City")]
    neg_pairs = [("USA", "NYC"), ("United States", "New York City")]

    # Build table
    names = sorted(set([x for p in pos_pairs + neg_pairs for x in p]))
    table = SoftSymbolTable(dim=8, dtype=torch.float32)
    table.add_constants(names)
    table.add_predicates(["name_eq"])  # unused but available

    uni = SoftUnifier(dim=8, similarity="cosine", tau=10.0)
    # Freeze tau for stable training of embeddings
    uni.tau.requires_grad_(False)

    def pair_score(a, b):
        ai = torch.tensor(table.idx_of_const(a))
        bi = torch.tensor(table.idx_of_const(b))
        return uni.score_constants(ai, bi, table)

    # Initial scores
    with torch.no_grad():
        pos0 = torch.stack([pair_score(a, b) for a, b in pos_pairs]).mean().item()
        neg0 = torch.stack([pair_score(a, b) for a, b in neg_pairs]).mean().item()
        gap0 = pos0 - neg0

    # Gradient check (nonzero grads)
    table.zero_grad(set_to_none=True)
    ps = torch.stack([pair_score(a, b) for a, b in pos_pairs]).mean()
    ps.backward()
    grad_sum = table.constants.weight.grad.abs().sum().item()
    assert grad_sum > 0.0

    # Train embeddings with a simple margin loss
    opt = torch.optim.Adam([table.constants.weight], lr=0.1)
    margin_pos = 0.8
    margin_neg = 0.2
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        pos = torch.stack([pair_score(a, b) for a, b in pos_pairs]).mean()
        neg = torch.stack([pair_score(a, b) for a, b in neg_pairs]).mean()
        loss = F.relu(margin_pos - pos) + F.relu(neg - margin_neg)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pos1 = torch.stack([pair_score(a, b) for a, b in pos_pairs]).mean().item()
        neg1 = torch.stack([pair_score(a, b) for a, b in neg_pairs]).mean().item()
        gap1 = pos1 - neg1

    # Assert improvement in margin
    assert gap1 > gap0 + 0.05


def test_rbf_mode_operational():
    torch.manual_seed(1)
    table = SoftSymbolTable(dim=4, dtype=torch.float32)
    table.add_constants(["x", "y"])
    table.add_predicates(["rel"])

    uni = SoftUnifier(dim=4, similarity="rbf", sigma=0.5)

    x = torch.tensor(table.idx_of_const("x"))
    y = torch.tensor(table.idx_of_const("y"))

    # Bounds
    s_xy = uni.score_constants(x, y, table)
    s_yx = uni.score_constants(y, x, table)
    assert s_xy.item() > 0.0 and s_xy.item() <= 1.0
    assert torch.allclose(s_xy, s_yx, atol=1e-6)

    # Differentiability: ensure nonzero grads on different constants
    table.zero_grad(set_to_none=True)
    s = uni.score_constants(x, y, table)
    s.sum().backward()
    grad_sum = table.constants.weight.grad.abs().sum().item()
    assert grad_sum > 0.0