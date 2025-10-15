from __future__ import annotations

"""
Rust-accelerated CPU kernels for binary composition using product t-norm (AND)
and probabilistic-sum t-conorm (OR).

This module requires the neurosym_rust extension. It is NOT autograd-aware.
Use only when tensors do not require gradients.
"""

from typing import Tuple

import numpy as np
try:
    import torch
except Exception as e:  # pragma: no cover
    raise RuntimeError("neurosym.kernels.rust_accel requires PyTorch.") from e

try:
    import neurosym_rust as _rs
except Exception as e:  # pragma: no cover
    raise ImportError(
        "neurosym_rust is not available. Build/install the Rust extension to use rust acceleration."
    ) from e

EPS_DEFAULT: float = 1e-7


def _ensure_2d(t: "torch.Tensor") -> None:
    if t.dim() != 2:
        raise ValueError(f"Expected a 2D tensor, got shape {tuple(t.shape)}")


def _to_numpy_f32(t: "torch.Tensor") -> "np.ndarray":
    return t.detach().to("cpu", torch.float32).contiguous().numpy()


def _return_like(ref: "torch.Tensor", out_np: "np.ndarray") -> "torch.Tensor":
    out = torch.from_numpy(out_np)
    out = out.to(ref.device, dtype=ref.dtype)
    return torch.clamp(out, 0.0, 1.0)


def compose_binary_dense_rust(a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
    """
    Rust-accelerated dense composition:
      T = 1 - prod_z (1 - a[:,z] * b[z,:])
    Notes:
      - Inputs may reside on any device/dtype; they'll be moved to CPU/float32 for compute.
      - Output is returned on a.device with a.dtype.
      - Not autograd-aware; gradients will not flow through this call.
    """
    _ensure_2d(a)
    _ensure_2d(b)
    X, Z = int(a.shape[0]), int(a.shape[1])
    Zb, Y = int(b.shape[0]), int(b.shape[1])
    if Z != Zb:
        raise ValueError(f"Join mismatch: left [X={X}, Z={Z}] vs right [Z'={Zb}, Y={Y}]")
    a_np = _to_numpy_f32(a)
    b_np = _to_numpy_f32(b)
    out_np = _rs.compose_binary_dense_prob_or_py(a_np, b_np)  # returns numpy array
    return _return_like(a, out_np)


def _as_coalesced_coo(t: "torch.Tensor") -> "torch.Tensor":
    if not t.is_sparse:
        raise TypeError("Expected a torch.sparse_coo_tensor")
    return t.coalesce()


def compose_binary_sparse_rust(
    r_coo: "torch.Tensor",
    s_coo: "torch.Tensor",
    x: int,
    z: int,
    y: int,
) -> "torch.Tensor":
    """
    Rust-accelerated sparse composition given coalesced COO inputs for R[X,Z] and S[Z,Y].
    Returns a dense [X,Y] tensor on r_coo.device/dtype.
    """
    r = _as_coalesced_coo(r_coo)
    s = _as_coalesced_coo(s_coo.to(device=r.device, dtype=r.dtype))
    # Basic shape checks
    if tuple(r.shape) != (x, z):
        raise ValueError(f"R shape {tuple(r.shape)} does not match (X={x}, Z={z})")
    if tuple(s.shape) != (z, y):
        raise ValueError(f"S shape {tuple(s.shape)} does not match (Z={z}, Y={y})")
    # Extract COO arrays
    r_idx = r.indices()  # [2, nnz]
    s_idx = s.indices()  # [2, nnz]
    # Cast to platform pointer width (usize/uintp) for PyO3 signature
    r_rows = r_idx[0].detach().to("cpu", torch.long).contiguous().numpy().astype(np.uintp, copy=False)
    r_cols = r_idx[1].detach().to("cpu", torch.long).contiguous().numpy().astype(np.uintp, copy=False)
    s_rows = s_idx[0].detach().to("cpu", torch.long).contiguous().numpy().astype(np.uintp, copy=False)
    s_cols = s_idx[1].detach().to("cpu", torch.long).contiguous().numpy().astype(np.uintp, copy=False)
    r_vals = r.values().detach().to("cpu", torch.float32).contiguous().numpy()
    s_vals = s.values().detach().to("cpu", torch.float32).contiguous().numpy()
    out_np = _rs.compose_binary_sparse_prob_or_py(
        r_rows, r_cols, r_vals, int(x), int(z), s_rows, s_cols, s_vals, int(y)
    )
    return _return_like(r, out_np)