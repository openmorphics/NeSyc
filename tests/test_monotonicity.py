import pytest

torch = pytest.importorskip("torch")
from neurosym.logic import semiring


def test_and_monotone():
    a = torch.rand(1024)
    b = torch.rand(1024)
    a2 = a + (1.0 - a) * torch.rand_like(a)
    out1 = semiring.prod_and(a, b)
    out2 = semiring.prod_and(a2, b)
    assert torch.all(out2 + 1e-8 >= out1)


def test_or_monotone():
    a = torch.rand(1024)
    b = torch.rand(1024)
    b2 = b + (1.0 - b) * torch.rand_like(b)
    out1 = semiring.prob_sum_or(a, b)
    out2 = semiring.prob_sum_or(a, b2)
    assert torch.all(out2 + 1e-8 >= out1)


def test_range_invariant():
    a = torch.rand(1024)
    b = torch.rand(1024)
    assert torch.all((semiring.prod_and(a, b) >= 0) & (semiring.prod_and(a, b) <= 1))
    assert torch.all((semiring.prob_sum_or(a, b) >= 0) & (semiring.prob_sum_or(a, b) <= 1))
