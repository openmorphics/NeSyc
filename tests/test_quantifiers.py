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


def test_exists_prob_sum_empty_domain():
    x = torch.rand(0)
    val = quantifiers.exists_prob_sum(x, dim=0)
    assert torch.isclose(val, torch.tensor(0.0, dtype=val.dtype), atol=1e-6)


def test_forall_product_empty_domain_returns_one():
    x = torch.rand(2, 0)
    val = quantifiers.forall_product(x, dim=1)
    expected = torch.ones(2, dtype=val.dtype)
    assert torch.allclose(val, expected, atol=1e-6)


def test_exists_lse_truth_empty_domain_zero():
    x = torch.rand(0)
    val = quantifiers.exists_lse_truth(x, dim=0, tau=0.5)
    assert torch.isclose(val, torch.tensor(0.0, dtype=val.dtype), atol=1e-6)


def test_forall_min_empty_domain_raises():
    x = torch.rand(0)
    with pytest.raises(RuntimeError):
        quantifiers.forall_min(x, dim=0)


def test_exists_prob_sum_bounds_all_zeros_and_ones():
    z = torch.zeros(17)
    o = torch.ones(17) * 0.999  # avoid clamp to 1 creating log(0) internally
    v0 = quantifiers.exists_prob_sum(z, dim=0)
    v1 = quantifiers.exists_prob_sum(o, dim=0)
    assert torch.isclose(v0, torch.tensor(0.0, dtype=v0.dtype), atol=1e-6)
    assert 0.99 <= float(v1) <= 1.0


def test_quantifiers_dtype_preservation():
    for dtype in (torch.float32, torch.float64):
        x = torch.rand(5, dtype=dtype)
        e_sum = quantifiers.exists_prob_sum(x, dim=0)
        a_prod = quantifiers.forall_product(x, dim=0)
        e_lse = quantifiers.exists_lse_truth(x, dim=0, tau=0.5)
        assert e_sum.dtype == dtype
        assert a_prod.dtype == dtype
        assert e_lse.dtype == dtype
