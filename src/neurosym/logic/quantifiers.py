from __future__ import annotations

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.logic.quantifiers")


def _logit_eps(p: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
    _ensure_torch()
    p = torch.clamp(p, eps, 1.0 - eps)
    return torch.log(p) - torch.log1p(-p)


def forall_product(x: "torch.Tensor", dim: int = -1, eps: float = 0.0) -> "torch.Tensor":
    """
    Universal quantifier via product across dim (soft conjunction over the domain).
    """
    _ensure_torch()
    x = torch.clamp(x, 0.0 + eps, 1.0)
    out = torch.prod(x, dim=dim)
    return torch.clamp(out, 0.0, 1.0)


def forall_min(x: "torch.Tensor", dim: int = -1) -> "torch.Tensor":
    """
    Universal quantifier via min across dim.
    """
    _ensure_torch()
    return torch.min(torch.clamp(x, 0.0, 1.0), dim=dim).values


def exists_prob_sum(x: "torch.Tensor", dim: int = -1) -> "torch.Tensor":
    """
    Existential quantifier via generalized probabilistic sum:
      ∃ x: P(x)  ≈  1 - ∏_x (1 - P(x))
    """
    _ensure_torch()
    x = torch.clamp(x, 0.0, 1.0)
    out = 1.0 - torch.prod(1.0 - x, dim=dim)
    return torch.clamp(out, 0.0, 1.0)


def exists_lse_truth(x: "torch.Tensor", dim: int = -1, tau: float = 1.0, eps: float = 1e-6) -> "torch.Tensor":
    """
    Existential quantifier via LogSumExp in the logit domain (smooth max on truth values):
      logits = logit_eps(x)
      LSE_tau = tau * logsumexp(logits / tau)
      return sigmoid(LSE_tau)
    """
    _ensure_torch()
    logits = _logit_eps(x, eps=eps)
    lse = tau * torch.logsumexp(logits / tau, dim=dim)
    return torch.sigmoid(lse)
