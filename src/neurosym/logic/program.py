from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Union, Optional

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.logic.program")


@dataclass(frozen=True)
class PredicateSpec:
    name: str
    shape: Tuple[int, ...]  # e.g., (N, N) for binary; (N,) for unary


@dataclass(frozen=True)
class CopyRule:
    """Head(X,Y) :- Source(X,Y)"""
    head: str
    source: str


@dataclass(frozen=True)
class ComposeRule:
    """Head(X,Y) :- Left(X,Z) AND Right(Z,Y)"""
    head: str
    left: str
    right: str


Rule = Union[CopyRule, ComposeRule]


class Program:
    """
    A minimal Datalog-like program with:
    - typed predicate shapes (only unary and binary supported in MVP)
    - base facts as tensors in [0,1]
    - rules: CopyRule and ComposeRule (binary join over shared var)
    """
    def __init__(
        self,
        predicate_shapes: Dict[str, Tuple[int, ...]],
        facts: Optional[Dict[str, "torch.Tensor"]] = None,
        rules: Optional[List[Rule]] = None,
    ) -> None:
        _ensure_torch()
        self.predicate_shapes = dict(predicate_shapes)
        self.facts: Dict[str, "torch.Tensor"] = {} if facts is None else dict(facts)
        self.rules: List[Rule] = [] if rules is None else list(rules)
        # Validate shapes of facts
        for name, t in self.facts.items():
            if name not in self.predicate_shapes:
                raise ValueError(f"Fact for unknown predicate: {name}")
            exp_shape = self.predicate_shapes[name]
            if tuple(t.shape) != tuple(exp_shape):
                raise ValueError(f"Fact shape mismatch for {name}: got {tuple(t.shape)} expected {exp_shape}")

    def empty_store(
        self,
        device: Optional["torch.device"] = None,
        dtype: Optional["torch.dtype"] = None,
    ) -> Dict[str, "torch.Tensor"]:
        store: Dict[str, "torch.Tensor"] = {}
        for name, shape in self.predicate_shapes.items():
            base = self.facts.get(name)
            if base is not None:
                if device is not None or dtype is not None:
                    base = base.to(device=device or base.device, dtype=dtype or base.dtype)
                store[name] = base.clone()
            else:
                store[name] = torch.zeros(*shape, device=device, dtype=dtype or torch.float32)
        return store
