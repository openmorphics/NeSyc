from __future__ import annotations

from typing import Optional

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

EPS_DEFAULT: float = 1e-7


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.kernels.dense")


def compose_binary_dense(
    left: "torch.Tensor",
    right: "torch.Tensor",
    eps: float = EPS_DEFAULT,
    chunk_size: "int | None" = None,
) -> "torch.Tensor":
    """
    Dense kernel for composing two binary relations under MVP semantics.

    Inputs:
      - left:  Tensor of shape [X, Z]
      - right: Tensor of shape [Z, Y]
    Output:
      - Tensor of shape [X, Y] with:
          contrib[x,y,z] = left[x,z] * right[z,y]
          T[x,y] = 1 - prod_z (1 - contrib[x,y,z])

    Numerical stability:
      - Clamp inputs to [eps, 1 - eps]
      - Aggregate using sum_log = sum_z log1p(-contrib) then T = 1 - exp(sum_log)

    Notes:
      - This correctness-first implementation loops over Z and avoids materializing [X, Y, Z].
      - Optional batching over leading dims is not implemented; raise if tensors are not 2D.
      - chunk_size is reserved for future block processing and is unused.
    """
    _ensure_torch()
    if left.dim() != 2 or right.dim() != 2:
        raise NotImplementedError(
            f"compose_binary_dense expects 2D tensors; got left.dim()={left.dim()}, right.dim()={right.dim()}"
        )
    if left.shape[1] != right.shape[0]:
        raise ValueError(f"Compose shape mismatch: left {tuple(left.shape)} right {tuple(right.shape)}")

    # Do not clamp inputs; only clamp the product contributions for stability
    left_c = left
    right_c = right

    X, Z = left_c.shape
    _, Y = right_c.shape
    sum_log = torch.zeros((X, Y), device=left_c.device, dtype=left_c.dtype)

    # Correctness-first accumulation across Z via outer products
    for z in range(Z):
        lz = left_c[:, z].unsqueeze(1)  # [X, 1]
        rz = right_c[z, :].unsqueeze(0)  # [1, Y]
        contrib = torch.clamp(lz * rz, 0.0, 1.0 - eps)
        # Guard potential tiny negative due to FP errors inside log1p
        sum_log = sum_log + torch.log1p(-contrib)

    out = 1.0 - torch.exp(sum_log)
    return torch.clamp(out, 0.0, 1.0)