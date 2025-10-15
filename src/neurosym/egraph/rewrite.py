from __future__ import annotations

"""
Minimal pattern-based rewrite machinery for the exploratory differentiable e-graph.

Patterns are specified as nested tuples:
  - (op: str, args: tuple[Var | str | tuple, ...])

Where:
  - Var(name) is a variable placeholder that binds to an e-class id
  - str denotes a constant 0-arity op
  - tuple denotes a nested pattern
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional, Union, TYPE_CHECKING

if TYPE_CHECKING:
    # Only for type checking; avoid runtime import cycle
    from .engine import EGraph, ENode  # noqa: F401

Pattern = Tuple[str, Tuple[object, ...]]  # object in {Var, str, Pattern}


@dataclass(frozen=True)
class Var:
    """Variable placeholder that binds to an e-class id during matching."""
    name: str


@dataclass
class RewriteRule:
    """
    A rewrite rule with a left-hand side pattern and a right-hand side template.
    For convenience, commutative=True will try both child orders for binary ops
    at the top-level match.
    """
    lhs: Pattern
    rhs: Pattern
    commutative: bool = False

    # ---------------------- Public API ----------------------
    def match(self, egraph: "EGraph", eid: int) -> List[Dict[str, int]]:
        """
        Pattern match producing a list of bindings dicts (var -> e-class id)
        for ground e-nodes inside eclass `eid`.
        """
        op, args = self.lhs
        bindings_list: List[Dict[str, int]] = []

        # Try matching against each node in this e-class with the same op.
        eclass = egraph.classes[eid]
        for node in eclass.nodes:
            if node.op != op:
                continue
            # Arity check (we only support unary/binary here)
            if len(node.children) != len(args):
                continue

            # Try direct order
            bindings_list.extend(
                self._match_children(egraph, node.children, args, {})
            )

            # If commutative binary, also try swapped argument order
            if self.commutative and len(args) == 2:
                swapped = (args[1], args[0])
                bindings_list.extend(
                    self._match_children(egraph, (node.children[1], node.children[0]), swapped, {})
                )

        # Deduplicate bindings
        uniq: Dict[Tuple[Tuple[str, int], ...], Dict[str, int]] = {}
        for b in bindings_list:
            key = tuple(sorted(b.items()))
            uniq[key] = b
        return list(uniq.values())

    def apply(self, egraph: "EGraph", bindings: Dict[str, int]) -> int:
        """
        Construct the RHS template using bound e-classes (interning as needed).
        Returns the e-class id of the constructed expression.
        """
        return egraph._instantiate_rhs_eclass(self.rhs, bindings)

    # ---------------------- Internal helpers ----------------------
    def _match_children(
        self,
        egraph: "EGraph",
        child_eids: Tuple[int, ...],
        pat_args: Tuple[object, ...],
        init_bindings: Dict[str, int],
    ) -> List[Dict[str, int]]:
        """
        Attempt to match args one-by-one. Returns list of consistent bindings.
        """
        results: List[Dict[str, int]] = []

        def rec(i: int, current: Dict[str, int]):
            if i == len(pat_args):
                results.append(dict(current))
                return
            arg = pat_args[i]
            child_eid = child_eids[i]

            # Var binds to child e-class
            if isinstance(arg, Var):
                if arg.name in current:
                    if current[arg.name] == child_eid:
                        rec(i + 1, current)
                    # else mismatch -> dead end
                else:
                    current[arg.name] = child_eid
                    rec(i + 1, current)
                    del current[arg.name]
                return

            # str denotes a constant 0-arity op: child e-class must contain such a node
            if isinstance(arg, str):
                ecl = egraph.classes[child_eid]
                ok = any((n.op == arg and len(n.children) == 0) for n in ecl.nodes)
                if ok:
                    rec(i + 1, current)
                return

            # Nested pattern: we must match this pattern within the child e-class
            if isinstance(arg, tuple):
                sub_matches = self._match_at_eclass(egraph, child_eid, arg, current)
                for sm in sub_matches:
                    rec(i + 1, sm)
                return

            raise TypeError(f"Unsupported pattern arg type: {type(arg)}")

        rec(0, dict(init_bindings))
        return results

    def _match_at_eclass(
        self,
        egraph: "EGraph",
        eid: int,
        pattern: Pattern,
        init_bindings: Dict[str, int],
    ) -> List[Dict[str, int]]:
        """
        Match a (possibly nested) pattern starting at e-class `eid`.
        """
        op, args = pattern
        out: List[Dict[str, int]] = []
        eclass = egraph.classes[eid]
        for node in eclass.nodes:
            if node.op != op:
                continue
            if len(node.children) != len(args):
                continue
            out.extend(self._match_children(egraph, node.children, args, init_bindings))
            if self.commutative and len(args) == 2:
                swapped = (args[1], args[0])
                out.extend(self._match_children(egraph, (node.children[1], node.children[0]), swapped, init_bindings))

        # Dedup at this level as well to prevent combinatorial duplicates
        uniq: Dict[Tuple[Tuple[str, int], ...], Dict[str, int]] = {}
        for b in out:
            key = tuple(sorted(b.items()))
            uniq[key] = b
        return list(uniq.values())