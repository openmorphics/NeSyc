from __future__ import annotations

from typing import Any

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

_EPS: float = 1e-6


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.logic.semiring")


def clamp01(x: "torch.Tensor") -> "torch.Tensor":
    _ensure_torch()
    return torch.clamp(x, 0.0, 1.0)


def prod_and(a: "torch.Tensor", b: "torch.Tensor", eps: float = 0.0) -> "torch.Tensor":
    """
    Soft AND via product t-norm: a ⊗ b = a * b, with optional epsilon guard and clamping to [0,1].
    """
    _ensure_torch()
    a = torch.clamp(a, 0.0, 1.0)
    b = torch.clamp(b, 0.0, 1.0)
    if eps > 0.0:
        a = torch.clamp(a, eps, 1.0)
        b = torch.clamp(b, eps, 1.0)
    return torch.clamp(a * b, 0.0, 1.0)


def prob_sum_or(a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
    """
    Soft OR via probabilistic sum t-conorm: a ⊕ b = a + b - a * b, clamped to [0,1].
    """
    _ensure_torch()
    a = torch.clamp(a, 0.0, 1.0)
    b = torch.clamp(b, 0.0, 1.0)
    return torch.clamp(a + b - a * b, 0.0, 1.0)
