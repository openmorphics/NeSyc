import pytest

torch = pytest.importorskip("torch")
from torch.autograd import gradcheck
from neurosym.logic.quantifiers import exists_lse_truth


def test_gradcheck_exists_lse_truth():
    z = torch.randn(32, dtype=torch.double, requires_grad=True)
    # Map to [0,1] inside the function via sigmoid(logit) equivalence:
    f = lambda t: exists_lse_truth(torch.sigmoid(t), dim=0, tau=0.5)
    assert gradcheck(f, (z,), eps=1e-6, atol=1e-4, rtol=1e-4)
