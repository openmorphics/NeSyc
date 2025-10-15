from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple


@dataclass(frozen=True)
class Domain:
    name: str
    size: int


class DomainRegistry:
    def __init__(self) -> None:
        self._domains: Dict[str, Domain] = {}

    def register(self, name: str, size: int) -> None:
        if name in self._domains:
            raise ValueError(f"Domain already registered: {name}")
        if size <= 0:
            raise ValueError(f"Domain size must be positive for {name}, got {size}")
        self._domains[name] = Domain(name=name, size=int(size))

    def get(self, name: str) -> Domain:
        try:
            return self._domains[name]
        except KeyError as e:  # pragma: no cover
            raise KeyError(f"Unknown domain: {name}") from e

    def shape_of(self, types: Iterable[str]) -> Tuple[int, ...]:
        return tuple(self.get(t).size for t in types)
