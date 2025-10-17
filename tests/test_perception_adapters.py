import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosym.perception import ClassificationAdapter, BinaryRelationAdapter
from neurosym.logic.program import Program, CopyRule, ComposeRule
from neurosym.engine import UnrolledEngine

EPS = 1e-7


def _all_in_01(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all() and (t >= 0).all() and (t <= 1).all())


def test_unary_adapter_grad_flow():
    torch.manual_seed(0)
    N, D = 6, 8

    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(D, 16), nn.Tanh(), nn.Linear(16, N))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    model = TinyMLP()
    adapter = ClassificationAdapter(model, mode="multilabel")

    x = torch.randn(D)
    probs = adapter(x)  # [N]
    assert probs.shape == (N,)

    program = Program(
        predicate_shapes={"U": (N,), "V": (N,)},
        rules=[CopyRule(head="V", source="U")],
    )
    # Write unary facts into program so the engine picks them up via Program.empty_store()
    adapter.to_store(program.facts, "U", domain_size=N)

    eng = UnrolledEngine(max_steps=8, tol=0.0)
    store = eng.forward(program)

    assert _all_in_01(store["U"])
    assert _all_in_01(store["V"])

    loss = store["V"].sum()
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()
    loss.backward()

    nonzero = any(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())
    assert nonzero, "Expected nonzero gradients on model parameters"


def test_binary_adapter_grad_flow_compose():
    torch.manual_seed(0)
    N, D = 5, 4

    class EmbeddingNet(nn.Module):
        def __init__(self, n: int, d: int):
            super().__init__()
            # Start at zeros so sigmoid(sim) ~ 0.5 and gradients are nonzero
            self.E = nn.Parameter(0.01 * torch.randn(n, d))

        def forward(self) -> torch.Tensor:
            return self.E

    model = EmbeddingNet(N, D)
    adapter = BinaryRelationAdapter(model, kind="embedding", similarity="cosine", alpha=1.0)

    probs = adapter()  # [N, N]
    assert probs.shape == (N, N)

    program = Program(
        predicate_shapes={"edge": (N, N), "path": (N, N)},
        rules=[ComposeRule(head="path", left="edge", right="edge")],
    )
    adapter.to_store(program.facts, "edge")

    eng = UnrolledEngine(max_steps=8, tol=0.0)
    store = eng.forward(program)

    assert _all_in_01(store["edge"])
    assert _all_in_01(store["path"])

    if model.E.grad is not None:
        model.E.grad.zero_()
    loss = store["path"].mean()
    loss.backward()
    assert model.E.grad is not None and torch.any(model.E.grad != 0), "Expected nonzero gradient on embedding parameters"


def test_label_to_entity_mapping_unary():
    torch.manual_seed(0)
    N, C = 5, 3
    mapping = [3, 1, 4]  # non-identity mapping of labels -> entities

    class Fixed(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.tensor([0.2, -1.0, 2.0], dtype=torch.float32))

        def forward(self) -> torch.Tensor:
            return self.logits

    model = Fixed()
    adapter = ClassificationAdapter(
        model,
        mode="multilabel",
        label_to_entity=torch.tensor(mapping, dtype=torch.long),
    )

    probs = adapter()  # [C]
    assert probs.shape == (C,)

    store = {}
    out = adapter.to_store(store, "U", domain_size=N)  # [N]

    expected = torch.sigmoid(model.logits.detach().clone()).clamp(EPS, 1 - EPS)
    # Check mapped indices carry the class probabilities
    for i, eidx in enumerate(mapping):
        assert torch.isclose(out[eidx], expected[i], atol=1e-6), f"Mismatch at entity {eidx}"

    # Unused indices should be clamped near EPS
    unused = set(range(N)) - set(mapping)
    for j in unused:
        assert out[j] >= EPS - 1e-12 and out[j] <= EPS + 1e-6, f"Unused index {j} not clamped near EPS"

    assert _all_in_01(out)


def test_binary_adapter_rectangular_embeddings_grad_flow():
    torch.manual_seed(0)
    N, M, D = 4, 6, 3

    class RectEmbedNet(nn.Module):
        def __init__(self, n: int, m: int, d: int):
            super().__init__()
            # Small init to keep logits in a sensitive region for sigmoid
            self.El = nn.Parameter(0.01 * torch.randn(n, d))
            self.Er = nn.Parameter(0.01 * torch.randn(m, d))

        def forward(self):
            # Return asymmetric embeddings (N,D) and (M,D)
            return self.El, self.Er

    model = RectEmbedNet(N, M, D)
    adapter = BinaryRelationAdapter(model, kind="embedding", similarity="cosine", alpha=1.0)

    probs = adapter()  # [N, M]
    assert isinstance(probs, torch.Tensor) and probs.shape == (N, M)

    store = {}
    out = adapter.to_store(store, "R")
    assert out.shape == (N, M)
    assert _all_in_01(out)

    # Backprop through the adapter into model parameters
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()
    loss = out.mean()
    loss.backward()
    nonzero = any(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())
    assert nonzero, "Expected nonzero gradients on embedding parameters for rectangular case"


def test_pairwise_batched_logits_to_store_requires_unbatched():
    torch.manual_seed(0)
    B, N, M = 2, 3, 4

    class PairwiseNet(nn.Module):
        def forward(self):
            # Return batched logits [B, N, M]
            return torch.randn(B, N, M)

    model = PairwiseNet()
    adapter = BinaryRelationAdapter(model, kind="pairwise")

    probs = adapter()  # [B, N, M]
    assert isinstance(probs, torch.Tensor) and probs.shape == (B, N, M)

    # to_store should reject batched probabilities
    import pytest  # local import to avoid changing global imports

    with pytest.raises(ValueError):
        adapter.to_store({}, "P")

    # Users can manually select a batch slice to write
    adapter._last_probs = probs[0]
    out = adapter.to_store({}, "P")
    assert out.shape == (N, M)
    assert _all_in_01(out)