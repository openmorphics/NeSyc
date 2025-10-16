import math
import pytest

torch = pytest.importorskip("torch")
from torch.autograd import gradcheck

from neurosym.logic.program import Program, CopyRule, ComposeRule
from neurosym.engine import UnrolledEngine, ImplicitEngine


def build_reachability_program(N: int, edge_tensor: "torch.Tensor") -> Program:
    predicate_shapes = {"edge": (N, N), "reachable": (N, N)}
    facts = {"edge": edge_tensor}
    rules = [
        CopyRule(head="reachable", source="edge"),
        ComposeRule(head="reachable", left="edge", right="reachable"),
    ]
    return Program(predicate_shapes=predicate_shapes, facts=facts, rules=rules)


def derived_heads(program: Program):
    heads = []
    for r in program.rules:
        if isinstance(r, (CopyRule, ComposeRule)):
            if r.head not in heads:
                heads.append(r.head)
    return heads


def sup_norm_store_diff(a: dict, b: dict, names):
    vals = []
    for n in names:
        vals.append(torch.max(torch.abs(a[n] - b[n])))
    if not vals:
        return torch.tensor(0.0)
    return torch.stack(vals).max()


def test_fixed_point_correctness():
    N = 5
    # Chain graph 0->1->2->3->4
    edge = torch.zeros(N, N)
    for i in range(N - 1):
        edge[i, i + 1] = 1.0

    prog = build_reachability_program(N, edge)
    eng = ImplicitEngine(max_iters=200, tol=1e-6, solver="anderson", anderson_m=5)
    store_star = eng.forward(prog)

    # Check f(X*) == X* within tolerance
    f_store = eng.apply_once(prog, store_star)
    heads = derived_heads(prog)
    resid = sup_norm_store_diff(f_store, store_star, heads)
    assert float(resid) <= 1e-6


def test_gradient_parity_vs_unrolled():
    torch.manual_seed(0)
    N = 4
    z_unrolled = torch.randn(N, N, requires_grad=True)
    z_impl = z_unrolled.detach().clone().requires_grad_(True)

    edge_unrolled = torch.sigmoid(z_unrolled)  # map to (0,1)
    edge_impl = torch.sigmoid(z_impl)

    prog_u = build_reachability_program(N, edge_unrolled)
    prog_i = build_reachability_program(N, edge_impl)

    # Engines
    eng_u = UnrolledEngine(max_steps=128, tol=1e-7, kernel_selection="auto", sparse_threshold=0.05)
    eng_i = ImplicitEngine(
        max_iters=500, tol=1e-7, solver="anderson", anderson_m=5, lin_solve="neumann", max_lin_iters=128, lin_tol=1e-7
    )

    store_u = eng_u.forward(prog_u)
    store_i = eng_i.forward(prog_i)

    # Scalar loss: sum of squares of reachable
    Ru = store_u["reachable"]
    Ri = store_i["reachable"]
    loss_u = (Ru ** 2).sum()
    loss_i = (Ri ** 2).sum()

    loss_u.backward()
    loss_i.backward()

    # Compare gradients wrt base parameters (through sigmoid)
    g_u = z_unrolled.grad
    g_i = z_impl.grad
    assert g_u is not None and g_i is not None
    max_abs_diff = torch.max(torch.abs(g_u - g_i)).item()
    assert max_abs_diff <= 5e-4


def test_gradcheck_implicit_equilibrium_cpu_double():
    # Gradcheck can be numerically sensitive; run on CPU/double
    device = torch.device("cpu")
    dtype = torch.double

    N = 3
    # Unconstrained parameters; map to (0,1) via sigmoid inside function
    z = torch.randn(N * N, dtype=dtype, device=device, requires_grad=True)

    def func(z_flat):
        # Rebuild edge from flattened z, then compute equilibrium reachable sum
        z_mat = z_flat.view(N, N)
        edge = torch.sigmoid(z_mat)
        prog = build_reachability_program(N, edge)
        eng = ImplicitEngine(
            max_iters=300,
            tol=1e-9,
            solver="anderson",
            anderson_m=5,
            lin_solve="cg_normal",
            max_lin_iters=128,
            lin_tol=1e-9,
        )
        store = eng.forward(prog, device=device, dtype=dtype)
        R = store["reachable"]
        # Return scalar for gradcheck
        return (R.sum(),)

    assert gradcheck(func, (z,), eps=1e-6, atol=1e-4, rtol=1e-4)


def test_anderson_converges_no_worse_than_vanilla():
    torch.manual_seed(1)
    N = 6
    # Random soft edges in (0,1); avoid saturation by scaling
    edge = torch.sigmoid(0.5 * torch.randn(N, N))

    prog = build_reachability_program(N, edge)

    # Vanilla (fallback via anderson_m=0)
    eng_v = ImplicitEngine(max_iters=400, tol=1e-7, solver="anderson", anderson_m=0)
    eng_a = ImplicitEngine(max_iters=400, tol=1e-7, solver="anderson", anderson_m=5, anderson_damping=1.0)

    _ = eng_v.forward(prog)
    it_v = eng_v.last_iters

    _ = eng_a.forward(prog)
    it_a = eng_a.last_iters

    assert it_a <= it_v