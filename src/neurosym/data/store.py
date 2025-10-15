from __future__ import annotations

from typing import Dict, Iterable, Tuple, Optional

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .types import DomainRegistry


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.data.store")


class PredicateStore:
    """
    Typed predicate tensor store. Allocates tensors based on domain registry shapes.
    """
    def __init__(self, domains: DomainRegistry) -> None:
        _ensure_torch()
        self.domains = domains
        self.tensors: Dict[str, "torch.Tensor"] = {}

    def allocate(
        self,
        name: str,
        arg_types: Iterable[str],
        device: Optional["torch.device"] = None,
        dtype: Optional["torch.dtype"] = None,
    ) -> "torch.Tensor":
        shape = self.domains.shape_of(arg_types)
        t = torch.zeros(*shape, device=device, dtype=dtype or torch.float32)
        self.tensors[name] = t
        return t

    def get(self, name: str) -> "torch.Tensor":
        return self.tensors[name]
