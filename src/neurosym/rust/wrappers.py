from __future__ import annotations

import math
from typing import Any, Tuple

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise RuntimeError("wrappers.py requires torch. Install PyTorch to use autograd wrappers.") from e

import numpy as np
import neurosym_rust  # built by maturin from crates/neurosym-ffi


class _LSEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, tau: float) -> torch.Tensor:
        if x.dim() != 1:
            raise ValueError(f"LSE expects 1D tensor, got shape {tuple(x.shape)}")
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        # Call Rust kernel (copies to numpy on CPU in RC0)
        value: float = float(neurosym_rust.lse(x.detach().cpu().contiguous().numpy().astype(np.float32), float(tau)))
        # Save softmax(x/tau) for backward to avoid recomputation instability
        weights = torch.softmax(x / tau, dim=0)
        ctx.save_for_backward(weights)
        ctx.tau = float(tau)
        # Return scalar on the same device/dtype as input
        out = x.new_tensor(value)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (weights,) = ctx.saved_tensors
        # d/dx LSE_tau(x) = softmax(x / tau)
        grad_x = grad_out * weights
        return grad_x, None


def lse(x: "torch.Tensor", tau: float = 1.0) -> "torch.Tensor":
    """
    Stabilized LogSumExp with temperature tau:
      LSE_tau(x) = tau * logsumexp(x / tau)
    Forward computed by Rust kernel; backward via softmax(x / tau).
    """
    return _LSEFunction.apply(x, float(tau))
