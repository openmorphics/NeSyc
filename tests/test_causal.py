import pytest

torch = pytest.importorskip("torch")

from neurosym.logic.program import Program, CopyRule, ComposeRule
from neurosym.engine import UnrolledEngine, ImplicitEngine
from neurosym.logic.causal import InterventionSpec, InterventionSet


def build_unary_copy_program(N: int, cause: "torch.Tensor") -> Program:
    predicate_shapes = {"cause": (N,), "effect": (N,)}
    facts = {"cause": cause}
    rules = [CopyRule(head="effect", source="cause")]
    return Program(predicate_shapes=predicate_shapes, facts=facts, rules=rules)


def build_reachability_program(N: int, edge_tensor: "torch.Tensor") -> Program:
    predicate_shapes = {"edge": (N, N), "reachable": (N, N)}
    facts = {"edge": edge_tensor}
    rules = [
        CopyRule(head="reachable", source="edge"),
        ComposeRule(head="reachable", left="edge", right="reachable"),
    ]
    return Program(predicate_shapes=predicate_shapes, facts=facts, rules=rules)


def _boolean_mask_from_indices(N: int, idx: "torch.Tensor") -> "torch.Tensor":
    mask = torch.zeros(N, dtype=torch.bool)
    mask[idx] = True
    return mask


def test_do_overrides_rules_unrolled():
    torch.manual_seed(0)
    N = 6
    z = torch.randn(N)
    cause = torch.sigmoid(z)  # (0,1)
    prog = build_unary_copy_program(N, cause)

    eng = UnrolledEngine(max_steps=64, tol=1e-7)

    # Baseline without interventions
    store_no_do = eng.forward(prog)
    effect_no_do = store_no_do["effect"]

    # Intervene on a subset of entries of "effect"
    idx = torch.tensor([1, 3, 4], dtype=torch.long)
    iset = InterventionSet([InterventionSpec(predicate="effect", indices=(idx,), value=0.0, requires_grad=False)])

    store_do = eng.forward(prog, interventions=iset)
    effect_do = store_do["effect"]

    # Overridden indices forced to ~0 (clamped to eps internally); allow atol=1e-7
    assert torch.allclose(effect_do[idx], torch.zeros_like(effect_do[idx]), atol=1e-7, rtol=0.0)

    # Non-intervened indices remain equal to baseline
    mask = _boolean_mask_from_indices(N, idx)
    others = (~mask).nonzero(as_tuple=True)[0]
    assert torch.allclose(effect_do[others], effect_no_do[others], atol=1e-7, rtol=0.0)


def test_do_partial_indices_and_broadcast():
    torch.manual_seed(1)
    N = 7
    cause = torch.sigmoid(torch.randn(N))
    prog = build_unary_copy_program(N, cause)

    eng = UnrolledEngine(max_steps=64, tol=1e-7)

    # Slice [2:5] set to 1.2 (will be clamped to 1 - 1e-7)
    high_slice = slice(2, 5)
    # Boolean mask on disjoint indices [0,1,6] set to 0.0 (will be clamped to 1e-7)
    low_mask = torch.tensor([True, True, False, False, False, False, True], dtype=torch.bool)

    specs = [
        InterventionSpec(predicate="effect", indices=(high_slice,), value=1.2, requires_grad=False),
        InterventionSpec(predicate="effect", indices=(low_mask,), value=0.0, requires_grad=False),
    ]
    iset = InterventionSet(specs)

    store = eng.forward(prog, interventions=iset)
    effect = store["effect"]

    # Check clamping bounds
    eps = 1e-7
    hi = 1.0 - eps
    lo = eps

    # Slice [2:5] near upper clamp
    assert torch.allclose(effect[high_slice], torch.full((3,), hi, dtype=effect.dtype), atol=1e-8, rtol=0.0)
    # Masked positions near lower clamp
    assert torch.allclose(effect[low_mask], torch.full((low_mask.sum().item(),), lo, dtype=effect.dtype), atol=1e-8, rtol=0.0)

    # Others unaffected equal to baseline
    store_base = eng.forward(prog)  # no interventions
    effect_base = store_base["effect"]
    others_mask = torch.ones(N, dtype=torch.bool)
    others_mask[high_slice] = False
    others_mask[low_mask] = False
    assert torch.allclose(effect[others_mask], effect_base[others_mask], atol=1e-7, rtol=0.0)


def test_do_blocks_grad_through_overridden_indices():
    torch.manual_seed(2)
    N = 5
    # Parameters generating cause
    z_do = torch.randn(N, requires_grad=True)
    cause_do = torch.sigmoid(z_do)
    prog_do = build_unary_copy_program(N, cause_do)

    # Select a subset to supervise; these will be overridden
    sel = torch.tensor([True, False, True, False, False], dtype=torch.bool)
    iset = InterventionSet([InterventionSpec(predicate="effect", indices=(sel,), value=0.3, requires_grad=False)])

    eng = UnrolledEngine(max_steps=64, tol=1e-7)
    store_do = eng.forward(prog_do, interventions=iset)
    loss_do = store_do["effect"][sel].sum()
    loss_do.backward()
    assert z_do.grad is not None
    # No gradient should flow back to parameters through overridden entries
    assert torch.allclose(z_do.grad, torch.zeros_like(z_do.grad), atol=1e-12, rtol=0.0)

    # Baseline without do: gradients should be non-zero in general
    z_nodo = torch.randn(N, requires_grad=True)
    cause_nodo = torch.sigmoid(z_nodo)
    prog_nodo = build_unary_copy_program(N, cause_nodo)
    store_nodo = eng.forward(prog_nodo)  # no interventions
    loss_nodo = store_nodo["effect"][sel].sum()
    loss_nodo.backward()
    assert z_nodo.grad is not None
    assert float(torch.max(torch.abs(z_nodo.grad))) > 0.0


def test_do_parity_unrolled_vs_implicit():
    torch.manual_seed(3)
    N = 5
    edge = torch.sigmoid(0.5 * torch.randn(N, N))  # soft edges
    prog = build_reachability_program(N, edge)

    # Intervene on columns [1,4] for all rows of 'reachable'
    col_idx = torch.tensor([1, 4], dtype=torch.long)
    iset = InterventionSet([
        InterventionSpec(predicate="reachable", indices=(slice(None), col_idx), value=0.31, requires_grad=False)
    ])

    eng_u = UnrolledEngine(max_steps=256, tol=1e-8)
    eng_i = ImplicitEngine(max_iters=500, tol=1e-8, solver="anderson", anderson_m=5, interventions=iset)

    store_u = eng_u.forward(prog, interventions=iset)
    store_i = eng_i.forward(prog)

    Ru = store_u["reachable"]
    Ri = store_i["reachable"]
    assert torch.allclose(Ru, Ri, atol=1e-6, rtol=0.0)


def test_do_value_requires_grad_true_allows_flow():
    torch.manual_seed(4)
    N = 6
    z = torch.randn(N, requires_grad=True)
    cause = torch.sigmoid(z)
    prog = build_unary_copy_program(N, cause)

    # Learnable do-value
    v = torch.nn.Parameter(torch.tensor(0.5))
    idx = torch.tensor([2, 5], dtype=torch.long)
    iset = InterventionSet([
        InterventionSpec(predicate="effect", indices=(idx,), value=v, requires_grad=True)
    ])

    eng = UnrolledEngine(max_steps=64, tol=1e-7)
    store = eng.forward(prog, interventions=iset)
    loss = store["effect"][idx].sum()
    loss.backward()

    # Gradient should flow to the learnable intervention value
    assert v.grad is not None
    # Each selected entry contributes d/dv = 1; total equals number of selected indices
    assert torch.allclose(v.grad, torch.tensor(float(idx.numel())))
