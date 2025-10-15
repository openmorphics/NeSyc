import math
import random

import pytest

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from neurosym.proof import ProofTracer, stable_hash, prob_or_many


EPS = 1e-7


@pytest.mark.skipif(torch is None, reason="PyTorch required for proof replay tests")
def test_stable_hash_identity_and_difference():
    torch.manual_seed(0)
    random.seed(0)
    t = ProofTracer()

    # Build two identical compose proofs
    l1 = t.fact("R", (1, 2))
    r1 = t.fact("S", (2, 3))
    p1 = t.compose("T", (1, 3), l1, r1, join_var="z", rule_id="r1")

    l2 = t.fact("R", (1, 2))
    r2 = t.fact("S", (2, 3))
    p2 = t.compose("T", (1, 3), l2, r2, join_var="z", rule_id="r1")

    h1 = stable_hash(p1)
    h2 = stable_hash(p2)
    assert h1 == h2, "Identical proofs must have identical stable hashes"

    # Changing join var must change the hash
    p3 = t.compose("T", (1, 3), t.fact("R", (1, 2)), t.fact("S", (2, 3)), join_var="w", rule_id="r1")
    h3 = stable_hash(p3)
    assert h3 != h1, "Changing join variable should change the stable hash"

    # Changing head indices must change the hash
    p4 = t.compose("T", (1, 4), t.fact("R", (1, 2)), t.fact("S", (2, 4)), join_var="z", rule_id="r1")
    h4 = stable_hash(p4)
    assert h4 != h1, "Changing head indices should change the stable hash"


@pytest.mark.skipif(torch is None, reason="PyTorch required for proof replay tests")
def test_replay_copy_matches_semantics():
    torch.manual_seed(123)
    t = ProofTracer()

    # Tiny store with unary predicates P (head), Q (body)
    P = torch.clamp(torch.rand(5, dtype=torch.float64), EPS, 1.0 - EPS)
    Q = torch.clamp(torch.rand(5, dtype=torch.float64), EPS, 1.0 - EPS)
    store = {"P": P, "Q": Q}

    i = 2
    body = t.fact("Q", (i,))
    proof = t.copy("P", (i,), body, rule_id="copy_q_to_p")

    out = t.replay(proof, store)
    assert torch.is_tensor(out) and out.shape == (), "Replay should return a scalar torch tensor"

    # Expected probabilistic sum OR with existing head baseline
    a = P[i]
    b = Q[i]
    expected = torch.clamp(a + b - a * b, 0.0, 1.0)
    assert torch.allclose(out.to(expected.dtype), expected, atol=1e-7, rtol=0), (
        f"Copy replay mismatch: got {out.item():.10f}, expected {expected.item():.10f}"
    )


@pytest.mark.skipif(torch is None, reason="PyTorch required for proof replay tests")
def test_replay_compose_matches_semantics():
    torch.manual_seed(7)
    t = ProofTracer()

    X, Z, Y = 3, 4, 3
    R = torch.clamp(torch.rand(X, Z, dtype=torch.float64), EPS, 1.0 - EPS)
    S = torch.clamp(torch.rand(Z, Y, dtype=torch.float64), EPS, 1.0 - EPS)
    T = torch.zeros(X, Y, dtype=torch.float64)  # optional head baseline
    store = {"R": R, "S": S, "T": T}

    x, y = 1, 2

    # Build a compose proof aggregating over all z via multiple left/right pairs
    node = t.compose("T", (x, y), t.fact("R", (x, 0)), t.fact("S", (0, y)), join_var="z", rule_id="join_rs")
    for z in range(1, Z):
        node.children.extend([t.fact("R", (x, z)), t.fact("S", (z, y))])

    out = t.replay(node, store)
    assert torch.is_tensor(out) and out.shape == (), "Replay should return a scalar torch tensor"

    # Expected: 1 - Π_z (1 - R[x,z] * S[z,y]), with input clamping
    contribs = []
    for z in range(Z):
        rz = torch.clamp(R[x, z], EPS, 1.0 - EPS)
        sz = torch.clamp(S[z, y], EPS, 1.0 - EPS)
        contribs.append((rz * sz).clamp(0.0, 1.0))
    expected = prob_or_many(contribs)
    assert torch.allclose(out.to(expected.dtype), expected, atol=1e-6, rtol=0), (
        f"Compose replay mismatch: got {out.item():.10f}, expected {expected.item():.10f}"
    )


@pytest.mark.skipif(torch is None, reason="PyTorch required for proof replay tests")
def test_monotonicity_of_replay_values():
    torch.manual_seed(99)
    t = ProofTracer()

    X, Z, Y = 2, 5, 2
    R = torch.clamp(torch.rand(X, Z, dtype=torch.float64), EPS, 1.0 - EPS)
    S = torch.clamp(torch.rand(Z, Y, dtype=torch.float64), EPS, 1.0 - EPS)
    T = torch.zeros(X, Y, dtype=torch.float64)
    store = {"R": R.clone(), "S": S.clone(), "T": T.clone()}

    x, y = 0, 1
    node = t.compose("T", (x, y), t.fact("R", (x, 0)), t.fact("S", (0, y)), join_var="z")
    for z in range(1, Z):
        node.children.extend([t.fact("R", (x, z)), t.fact("S", (z, y))])

    old_val = t.replay(node, store)
    # Increase a base fact value in the store
    z0 = 3
    new_store = {"R": store["R"].clone(), "S": store["S"].clone(), "T": store["T"].clone()}
    new_store["R"][x, z0] = torch.clamp(new_store["R"][x, z0] + 0.1, 0.0, 1.0 - EPS)

    new_val = t.replay(node, new_store)

    # Monotonicity: new head value must be >= old head value (within numerical tolerance)
    if torch.is_tensor(old_val):
        old_v = float(old_val.item())
    else:
        old_v = float(old_val)
    if torch.is_tensor(new_val):
        new_v = float(new_val.item())
    else:
        new_v = float(new_val)

    assert new_v + 1e-12 >= old_v, f"Replay should be monotonic in evidence: {new_v} !>= {old_v}"