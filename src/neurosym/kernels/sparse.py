from __future__ import annotations

from typing import Dict, Tuple

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

EPS_DEFAULT: float = 1e-7


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.kernels.sparse")


def _as_coalesced_coo(t: "torch.Tensor") -> "torch.Tensor":
    if not t.is_sparse:
        raise TypeError("Expected a torch.sparse_coo_tensor")
    return t.coalesce()


def compose_binary_sparse(
    left: "torch.Tensor",
    right: "torch.Tensor",
    eps: float = EPS_DEFAULT,
    return_dense: bool = True,
) -> "torch.Tensor":
    """
    Sparse kernel for composing two binary relations under MVP semantics.

    Inputs:
      - left:  COO sparse tensor [X, Z] (coalesced)
      - right: COO sparse tensor [Z, Y] (coalesced)
    Output:
      - Dense [X, Y] tensor with:
          contrib[x,y,z] = left[x,z] * right[z,y]
          T[x,y] = 1 - prod_z (1 - contrib[x,y,z])

    Implementation notes:
      - Correctness-first: iterates over Z segments present in both inputs.
      - Aggregates per (x,y) by accumulating sum_log = sum log1p(-contrib).
      - Complexity O(sum_z nnz(L[:,z]) * nnz(R[z,:])) for forming contributions.
    """
    _ensure_torch()
    if left.dim() != 2 or right.dim() != 2:
        raise ValueError(
            f"compose_binary_sparse expects 2D inputs; got left.dim()={left.dim()}, right.dim()={right.dim()}"
        )

    # Coalesce and align device/dtype
    l = _as_coalesced_coo(left)
    r = _as_coalesced_coo(right.to(device=l.device, dtype=l.dtype))

    X, Z = l.shape
    Zr, Y = r.shape
    if Z != Zr:
        raise ValueError(f"Compose join mismatch: left Z={Z} right Z={Zr}")

    # Fast path: if any side has no non-zeros, return zeros
    if l._nnz() == 0 or r._nnz() == 0:
        return torch.zeros((X, Y), device=l.device, dtype=l.dtype)

    # Extract sorted-by-z segments for left and right
    li = l.indices()  # [2, nnz_L]
    lj = r.indices()  # [2, nnz_R]
    l_rows = li[0]
    l_cols = li[1]
    r_rows = lj[0]
    r_cols = lj[1]
    # Do not clamp inputs; only clamp the product contributions for stability
    l_vals = l.values()
    r_vals = r.values()

    # Sort by the join key z
    l_order = torch.argsort(l_cols)
    r_order = torch.argsort(r_rows)
    l_z_sorted = l_cols[l_order]
    r_z_sorted = r_rows[r_order]
    l_rows_sorted = l_rows[l_order]
    r_cols_sorted = r_cols[r_order]
    l_vals_sorted = l_vals[l_order]
    r_vals_sorted = r_vals[r_order]

    # Unique segments and their ranges
    l_uniq, l_counts = torch.unique_consecutive(l_z_sorted, return_counts=True)
    r_uniq, r_counts = torch.unique_consecutive(r_z_sorted, return_counts=True)

    l_ends = l_counts.cumsum(0)
    l_starts = l_ends - l_counts
    r_ends = r_counts.cumsum(0)
    r_starts = r_ends - r_counts

    l_seg: Dict[int, Tuple[int, int]] = {
        int(z.item()): (int(s.item()), int(e.item()))
        for z, s, e in zip(l_uniq, l_starts, l_ends)
    }
    r_seg: Dict[int, Tuple[int, int]] = {
        int(z.item()): (int(s.item()), int(e.item()))
        for z, s, e in zip(r_uniq, r_starts, r_ends)
    }

    # Intersect z keys
    inter_z = sorted(set(l_seg.keys()).intersection(r_seg.keys()))

    sum_log = torch.zeros((X, Y), device=l.device, dtype=l.dtype)

    for z in inter_z:
        ls, le = l_seg[z]
        rs, re = r_seg[z]
        if ls == le or rs == re:
            continue
        x_idx = l_rows_sorted[ls:le]    # [nL]
        lz = l_vals_sorted[ls:le]       # [nL]
        y_idx = r_cols_sorted[rs:re]    # [nR]
        rz = r_vals_sorted[rs:re]       # [nR]

        nL = lz.numel()
        nR = rz.numel()
        contrib = (lz.view(nL, 1) * rz.view(1, nR)).clamp(0.0, 1.0 - eps)
        logw = torch.log1p(-contrib).reshape(-1)
        x_exp = x_idx.repeat_interleave(nR)
        y_exp = y_idx.repeat(nL)
        sum_log.index_put_((x_exp, y_exp), logw, accumulate=True)

    out = 1.0 - torch.exp(sum_log)
    out = out.clamp(0.0, 1.0)
    if return_dense:
        return out
    return out