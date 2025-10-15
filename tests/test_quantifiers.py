import pytest

torch = pytest.importorskip("torch")
from neurosym.logic import quantifiers


def test_demorgan_product_probsum():
    x = torch.rand(128, 64)
    left = 1.0 - quantifiers.forall_product(x, dim=-1)
    right = quantifiers.exists_prob_sum(1.0 - x, dim=-1)
    assert torch.allclose(left, right, atol=1e-6, rtol=1e-6)


def test_exists_lse_truth_approximates_max():
    x = torch.rand(257)
    val = quantifiers.exists_lse_truth(x, dim=0, tau=0.25)
    m = torch.max(x)
    assert torch.allclose(val, m, atol=0.1, rtol=0)
