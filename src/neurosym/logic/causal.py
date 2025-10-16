from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.logic.causal")


@dataclass(frozen=True)
class InterventionSpec:
    """
    Specification for a do-intervention on a predicate.

    - predicate: name of predicate to override
    - indices: tuple of per-dimension indexers (int | slice | bool/long tensor), or None for all entries
    - value: scalar or tensor in [0,1]
    - requires_grad: if True, gradients may flow into 'value'
    """
    predicate: str
    indices: Optional[Tuple[Union[int, slice, "torch.Tensor"], ...]] = None
    value: Union[float, "torch.Tensor"] = 0.0
    requires_grad: bool = False


class InterventionSet:
    """
    Collection of InterventionSpec applied as Pearl-style do() during inference.
    Masks and values are materialized on-demand for a given store.
    """
    def __init__(self, specs: List[InterventionSpec]) -> None:
        _ensure_torch()
        self.specs: List[InterventionSpec] = list(specs)
        # Group specs by predicate for faster lookup
        by_pred: Dict[str, List[InterventionSpec]] = {}
        for s in self.specs:
            by_pred.setdefault(s.predicate, []).append(s)
        self._by_pred = by_pred

    def masks_for(self, store: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
        """
        Build boolean masks per predicate, shape-equal to the store tensors.
        Entries selected by any spec for that predicate are True (OR across specs).
        """
        masks: Dict[str, "torch.Tensor"] = {}
        for name, base in store.items():
            m = torch.zeros_like(base, dtype=torch.bool)
            for spec in self._by_pred.get(name, []) :
                idx = _normalize_indices(base, spec.indices)
                # Advanced indexing assignment to build boolean mask
                try:
                    m[idx] = True
                except Exception as e:
                    raise ValueError(f"Invalid indices for predicate '{name}': {spec.indices}") from e
            masks[name] = m
        return masks

    def values_for(self, store: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
        """
        Build per-predicate value tensors on the correct device/dtype.
        Values are detached unless the corresponding spec.requires_grad is True.
        For predicates with multiple specs, later specs overwrite earlier ones at overlapping indices.

        Note: Use masking + torch.where to keep gradients to spec.value when requires_grad=True.
        """
        values: Dict[str, "torch.Tensor"] = {}
        for name, base in store.items():
            full = torch.zeros_like(base)
            for spec in self._by_pred.get(name, []) :
                idx = _normalize_indices(base, spec.indices)
                val = spec.value
                if isinstance(val, torch.Tensor):
                    v = val.to(device=base.device, dtype=base.dtype)
                    if not spec.requires_grad:
                        v = v.detach()
                else:
                    v = torch.tensor(float(val), device=base.device, dtype=base.dtype)
                    if spec.requires_grad:
                        v.requires_grad_(True)

                # Build per-spec boolean mask for selected indices
                mask = torch.zeros_like(base, dtype=torch.bool)
                try:
                    mask[idx] = True
                except Exception as e:
                    raise ValueError(f"Invalid indices for predicate '{name}': {spec.indices}") from e

                # Broadcast v to base shape if possible while preserving gradient
                try:
                    v_full = v + torch.zeros_like(base)  # broadcasts scalar/tensor to base.shape
                except Exception:
                    if v.numel() == 1:
                        v_full = v  # scalar will be broadcast by where
                    else:
                        raise ValueError(
                            f"Value shape {tuple(v.shape)} not broadcastable to predicate '{name}' with shape {tuple(base.shape)}"
                        )

                # Functional masked overwrite to preserve gradient path to v
                full = torch.where(mask, v_full, full)

            values[name] = full
        return values


def apply_interventions(
    store: Dict[str, "torch.Tensor"],
    masks: Dict[str, "torch.Tensor"],
    values: Dict[str, "torch.Tensor"],
    eps: float = 1e-7,
) -> Dict[str, "torch.Tensor"]:
    """
    Apply per-predicate masked overwrites:
      out[p] = where(mask[p], values[p], store[p]), clamped to [eps, 1-eps].
    """
    _ensure_torch()
    out: Dict[str, "torch.Tensor"] = {k: v for k, v in store.items()}
    for name, base in store.items():
        m = masks.get(name)
        v = values.get(name)
        if m is None or v is None:
            continue
        if m.dtype is not torch.bool:
            raise TypeError(f"Mask for predicate '{name}' must be boolean, got {m.dtype}")
        # Only clamp the intervened values, not the original ones
        clamped_v = clamp01(v, eps=eps) if torch.is_floating_point(v) else v
        out[name] = torch.where(m, clamped_v, base)
    return out


def _normalize_indices(t: "torch.Tensor", indices) -> Tuple:
    """
    Normalize flexible indices into a tuple suitable for advanced indexing.
    Supports per-dimension int, slice, or boolean/long mask.
    If indices is None, selects the entire tensor.
    """
    _ensure_torch()
    if indices is None:
        return tuple(slice(None) for _ in range(t.dim()))

    if not isinstance(indices, tuple):
        indices = (indices,)

    # Pad with full slices if fewer indexers than dimensions
    idx_list: List[object] = list(indices)
    if len(idx_list) < t.dim():
        idx_list += [slice(None)] * (t.dim() - len(idx_list))

    # Validate each component
    norm: List[object] = []
    for d, comp in enumerate(idx_list[: t.dim()]):
        if isinstance(comp, slice):
            norm.append(comp)
        elif isinstance(comp, int):
            # Negative indices allowed; PyTorch handles bounds
            norm.append(int(comp))
        elif torch.is_tensor(comp):
            if comp.dtype == torch.bool:
                # Allow 1D mask for this dimension
                if comp.dim() == 1 and comp.numel() == t.shape[d]:
                    norm.append(comp)
                elif comp.shape == (t.shape[d],):
                    norm.append(comp.view(-1))
                else:
                    raise ValueError(f"Boolean mask at dim {d} has incompatible shape {tuple(comp.shape)}")
            elif comp.dtype in (torch.int64, torch.long):
                norm.append(comp)
            else:
                raise TypeError(f"Unsupported tensor index dtype at dim {d}: {comp.dtype}")
        else:
            raise TypeError(f"Unsupported index type at dim {d}: {type(comp)}")

    return tuple(norm)


def clamp01(x: "torch.Tensor", eps: float = 1e-7) -> "torch.Tensor":
    """
    Numerically safe clamp to (eps, 1-eps) for probabilities/truth values.
    """
    _ensure_torch()
    lo = float(eps)
    hi = float(1.0 - eps)
    return torch.clamp(x, lo, hi)