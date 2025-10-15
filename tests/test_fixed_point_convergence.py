import pytest

torch = pytest.importorskip("torch")

from neurosym.logic.program import Program, PredicateSpec, CopyRule, ComposeRule
from neurosym.engine import UnrolledEngine


def test_reachability_chain_converges():
    N = 5
    edge = torch.zeros(N, N)
    for i in range(N - 1):
        edge[i, i + 1] = 1.0  # chain: 0->1->2->3->4

    predicate_shapes = {"edge": (N, N), "reachable": (N, N)}
    facts = {"edge": edge}
    rules = [
        CopyRule(head="reachable", source="edge"),
        ComposeRule(head="reachable", left="edge", right="reachable"),
    ]
    prog = Program(predicate_shapes=predicate_shapes, facts=facts, rules=rules)
    eng = UnrolledEngine(max_steps=32, tol=1e-6)
    store = eng.forward(prog)

    R = store["reachable"]
    # Expected: reachable(i,j) == 1 for j > i (strictly upper triangular), else 0 on diag/lower.
    expected = torch.zeros(N, N)
    for i in range(N):
        for j in range(i + 1, N):
            expected[i, j] = 1.0

    assert torch.all(R[expected == 1.0] > 0.9)
    assert torch.all(R[expected == 0.0] < 0.1)
