from __future__ import annotations

from typing import Optional, Tuple, Dict, Any

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .dense import compose_binary_dense, EPS_DEFAULT as _EPS_DEFAULT
from .sparse import compose_binary_sparse

# Optional Rust acceleration
_RUST_AVAILABLE = False
try:
    from .rust_accel import (
        compose_binary_dense_rust as _compose_binary_dense_rust,
        compose_binary_sparse_rust as _compose_binary_sparse_rust,
    )
    _RUST_AVAILABLE = True
except Exception:
    _RUST_AVAILABLE = False


def _has_grad(a: "torch.Tensor", b: "torch.Tensor") -> bool:
    return bool(getattr(a, "requires_grad", False) or getattr(b, "requires_grad", False))


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.kernels")


def _is_coo_sparse(t: "torch.Tensor") -> bool:
    return isinstance(t, torch.Tensor) and t.is_sparse


def _shape2(t: "torch.Tensor") -> Tuple[int, int]:
    if t.dim() != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(t.shape)}")
    return int(t.shape[0]), int(t.shape[1])


def _density_of_coo(t: "torch.Tensor") -> float:
    X, Y = _shape2(t)
    total = max(1, X * Y)
    return float(t._nnz()) / float(total)


def compose_binary_select(
    left: "torch.Tensor",
    right: "torch.Tensor",
    *,
    selection: str = "auto",
    sparse_threshold: float = 0.05,
    eps: float = _EPS_DEFAULT,
    backend: str = "python",
    cfg: Optional[Dict[str, Any]] = None,
) -> "torch.Tensor":
    """
    Kernel selector for composing two binary relations R(X,Z) and S(Z,Y) -> T(X,Y)
    under MVP semantics (product t-norm conjunction and probabilistic-sum aggregation).

    Parameters:
      - left:  [X, Z] tensor (dense or COO sparse)
      - right: [Z, Y] tensor (dense or COO sparse)
      - selection: "auto" | "dense" | "sparse"
      - backend: "python" | "auto" | "rust"
          - Default is python (keeps autograd-aware path and preserves prior behavior).
          - Prefer python if any input requires grad.
          - Prefer rust when available and no grad and backend in {"auto","rust"}.
      - sparse_threshold: density cutoff for choosing sparse in "auto"
      - eps: clamp epsilon for numerical stability (Python path only)
      - cfg: optional config dict with keys:
          cfg.get("kernels", {}).get("selection")
          cfg.get("kernels", {}).get("backend")
          cfg.get("kernels", {}).get("sparse_threshold")

    Returns:
      - Dense [X, Y] tensor with T[x,y] = 1 - Π_z (1 - R[x,z] * S[z,y]) computed stably.
    """
    _ensure_torch()

    # Optional config override
    if cfg and isinstance(cfg, dict):
        kcfg = cfg.get("kernels", {})
        if isinstance(kcfg, dict):
            selection = str(kcfg.get("selection", selection))
            sparse_threshold = float(kcfg.get("sparse_threshold", sparse_threshold))
            backend = str(kcfg.get("backend", backend))

    sel = selection.lower()
    be = backend.lower()
    if sel not in ("auto", "dense", "sparse"):
        raise ValueError(f"Unknown kernel selection mode: {selection}")
    if be not in ("auto", "python", "rust"):
        raise ValueError(f"Unknown backend: {backend}")

    def _dense_path(ld: "torch.Tensor", rd: "torch.Tensor") -> "torch.Tensor":
        if be in ("rust", "auto") and _RUST_AVAILABLE and not _has_grad(ld, rd):
            try:
                return _compose_binary_dense_rust(ld, rd)
            except Exception:
                # Fallback to python
                pass
        return compose_binary_dense(ld, rd, eps=eps)

    def _sparse_path(ls: "torch.Tensor", rs: "torch.Tensor") -> "torch.Tensor":
        X, Z = _shape2(ls)
        Zr, Y = _shape2(rs)
        if Z != Zr:
            raise ValueError(f"Compose shape mismatch: left {tuple(ls.shape)} right {tuple(rs.shape)}")
        if be in ("rust", "auto") and _RUST_AVAILABLE and not _has_grad(ls, rs):
            try:
                return _compose_binary_sparse_rust(ls.coalesce(), rs.coalesce(), X, Z, Y)
            except Exception:
                # Fallback to python
                pass
        return compose_binary_sparse(ls.coalesce(), rs.coalesce(), eps=eps, return_dense=True)

    # Forced dense
    if sel == "dense":
        l_dense = left.to_dense() if _is_coo_sparse(left) else left
        r_dense = right.to_dense() if _is_coo_sparse(right) else right
        return _dense_path(l_dense, r_dense)

    # Forced sparse
    if sel == "sparse":
        l_coo = left.coalesce() if _is_coo_sparse(left) else left.to_sparse_coo()
        r_coo = right.coalesce() if _is_coo_sparse(right) else right.to_sparse_coo()
        return _sparse_path(l_coo, r_coo)

    # Auto selection
    left_is_sparse = _is_coo_sparse(left)
    right_is_sparse = _is_coo_sparse(right)

    if left_is_sparse and right_is_sparse:
        # Both sparse: use densities to choose path
        try:
            dl = _density_of_coo(left)
            dr = _density_of_coo(right)
        except Exception:
            # Fallback if nnz unavailable
            dl = dr = 1.0
        if dl <= sparse_threshold and dr <= sparse_threshold:
            return _sparse_path(left, right)
        # Otherwise, densify and use dense kernel
        return _dense_path(left.to_dense(), right.to_dense())

    # Mixed or both dense: use dense path
    l_dense = left if not left_is_sparse else left.to_dense()
    r_dense = right if not right_is_sparse else right.to_dense()
    return _dense_path(l_dense, r_dense)