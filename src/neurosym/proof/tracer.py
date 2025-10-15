from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, Literal

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

EPS: float = 1e-7


def _is_tensor(x: Any) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _quantize_float(x: float, ndigits: int = 7) -> float:
    """Quantize floats for stable hashing."""
    try:
        return round(float(x), ndigits)
    except Exception:
        return float(x)


def _canon_val(v: Any) -> Any:
    """Canonicalize values to JSON-serializable, quantized representation."""
    if isinstance(v, float):
        return _quantize_float(v)
    if isinstance(v, (int, str, bool)) or v is None:
        return v
    if _is_tensor(v):
        t = v.detach().cpu().reshape(-1).tolist()
        return [_quantize_float(float(x)) for x in t]
    if isinstance(v, (list, tuple)):
        return [_canon_val(x) for x in v]
    if isinstance(v, dict):
        return {k: _canon_val(v[k]) for k in sorted(v.keys())}
    try:
        # numpy-like scalars
        return _quantize_float(float(v))
    except Exception:
        return str(v)


def _canonize_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Drop ephemeral meta keys and canonicalize."""
    ephemeral_meta_keys = {"step"}
    out: Dict[str, Any] = {}
    for k in sorted(meta.keys()):
        if k in ephemeral_meta_keys:
            continue
        out[k] = _canon_val(meta[k])
    return out


@dataclass
class ProofNode:
    """
    Dataclass-like proof node.
    - kind: {'fact', 'copy', 'compose'}
    - predicate: predicate/head symbol
    - indices: tuple of ints (arguments)
    - value: optional evidence value (float or torch scalar Tensor)
    - children: list of ProofNode
    - meta: dictionary for rule_id, join_var, etc.
    """
    kind: Literal["fact", "copy", "compose"]
    predicate: str
    indices: Tuple[int, ...]
    value: Optional[Union[float, "torch.Tensor"]] = None
    children: List["ProofNode"] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


def _canonical_dict(n: ProofNode) -> Dict[str, Any]:
    """
    Construct canonical dict for hashing:
    - exclude 'value' (ephemeral)
    - canonicalize meta (drop ephemeral keys like 'step')
    - sort children by their own stable hash to be insertion-order independent
    """
    child_pairs: List[Tuple[str, Dict[str, Any]]] = []
    for c in n.children:
        h = stable_hash(c)
        child_pairs.append((h, _canonical_dict(c)))
    child_pairs.sort(key=lambda x: x[0])
    return {
        "k": n.kind,
        "p": n.predicate,
        "i": list(n.indices),
        "m": _canonize_meta(n.meta),
        "c": [cd for _, cd in child_pairs],
    }


def stable_hash(node: ProofNode) -> str:
    """
    Canonical JSON (sorted keys) + SHA256 hex digest.
    - Children order independent (sorted by child stable_hash)
    - Float quantization (round to 7 decimals)
    - Excludes ephemeral fields ('value' and meta['step'])
    """
    canon = _canonical_dict(node)
    s = json.dumps(canon, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _clamp_unit(v: Union[float, "torch.Tensor"], eps: float = EPS) -> Union[float, "torch.Tensor"]:
    """Clamp to [eps, 1-eps] for numerical stability (or [0,1] if eps=0)."""
    if _is_tensor(v):
        vv = v
        if eps > 0.0:
            vv = vv.clamp(eps, 1.0 - eps)
        else:
            vv = vv.clamp(0.0, 1.0)
        return vv
    else:
        fv = float(v)
        if eps > 0.0:
            fv = min(max(fv, eps), 1.0 - eps)
        else:
            fv = min(max(fv, 0.0), 1.0)
        return fv


def _ensure_tensor(val: Union[float, "torch.Tensor"], like: Optional["torch.Tensor"] = None) -> "torch.Tensor":
    assert torch is not None
    if _is_tensor(val):
        return val  # type: ignore[return-value]
    return torch.tensor(
        float(val),
        dtype=(like.dtype if like is not None else torch.float32),
        device=(like.device if like is not None else None),
    )


def _prod_and(a: Union[float, "torch.Tensor"], b: Union[float, "torch.Tensor"], eps: float = EPS) -> Union[float, "torch.Tensor"]:
    """Product AND: a*b with inputs clamped to [eps, 1-eps]; result clamped to [0,1]."""
    a = _clamp_unit(a, eps)
    b = _clamp_unit(b, eps)
    if _is_tensor(a) or _is_tensor(b):
        ref = a if _is_tensor(a) else b  # type: ignore[assignment]
        at = _ensure_tensor(a, like=ref if _is_tensor(ref) else None)
        bt = _ensure_tensor(b, like=ref if _is_tensor(ref) else None)
        return (at * bt).clamp(0.0, 1.0)
    else:
        return max(min(float(a) * float(b), 1.0), 0.0)


def prob_or_many(values: Sequence[Union[float, "torch.Tensor"]]) -> Union[float, "torch.Tensor"]:
    """
    Probabilistic OR across many contributions: 1 - Π(1 - v).
    Stable via log1p accumulation.
    """
    vals = list(values)
    if not vals:
        if torch is not None:
            return torch.tensor(0.0)
        return 0.0
    any_tensor = any(_is_tensor(v) for v in vals)
    if any_tensor:
        assert torch is not None
        ref = next(v for v in vals if _is_tensor(v))
        tvals = [_ensure_tensor(_clamp_unit(v, EPS), like=ref) for v in vals]
        stacked = torch.stack(tvals)
        logs = torch.log1p(-stacked)  # log(1 - v)
        sum_logs = logs.sum()
        res = 1.0 - torch.exp(sum_logs)
        return torch.clamp(res, 0.0, 1.0)
    else:
        sum_logs = 0.0
        for v in vals:
            vv = _clamp_unit(v, EPS)
            sum_logs += math.log1p(-float(vv))
        res = 1.0 - math.exp(sum_logs)
        if res < 0.0:
            res = 0.0
        elif res > 1.0:
            res = 1.0
        return res


class ProofTracer:
    """
    Builder-style API for constructing proof DAGs and replaying them.
    """

    def __init__(self) -> None:
        pass

    def fact(
        self,
        predicate: str,
        indices: Tuple[int, ...],
        value: Optional[Union[float, "torch.Tensor"]] = None,
        **meta: Any,
    ) -> ProofNode:
        """
        Create a fact node.
        """
        return ProofNode(kind="fact", predicate=predicate, indices=tuple(indices), value=value, children=[], meta=meta)

    def copy(
        self,
        head_pred: str,
        head_idx: Tuple[int, ...],
        body: ProofNode,
        value: Optional[Union[float, "torch.Tensor"]] = None,
        rule_id: Optional[str] = None,
    ) -> ProofNode:
        """
        Copy rule: head_pred(head_idx) :- body.
        Children: [body]. Additional children may be appended to aggregate multiple bodies.
        """
        meta: Dict[str, Any] = {}
        if rule_id is not None:
            meta["rule_id"] = rule_id
        return ProofNode(kind="copy", predicate=head_pred, indices=tuple(head_idx), value=value, children=[body], meta=meta)

    def compose(
        self,
        head_pred: str,
        head_idx: Tuple[int, ...],
        left: ProofNode,
        right: ProofNode,
        join_var: str = "z",
        value: Optional[Union[float, "torch.Tensor"]] = None,
        rule_id: Optional[str] = None,
    ) -> ProofNode:
        """
        Compose (join) rule: head_pred(head_idx) :- left(..., z), right(z, ...).
        Children: [left, right]. To aggregate multiple join paths over z, you may create
        multiple compose nodes and aggregate them under a copy node, or append additional
        left/right pairs to this node's children (pairs are processed sequentially).
        """
        meta: Dict[str, Any] = {"join_var": join_var}
        if rule_id is not None:
            meta["rule_id"] = rule_id
        return ProofNode(kind="compose", predicate=head_pred, indices=tuple(head_idx), value=value, children=[left, right], meta=meta)

    def replay(self, node: ProofNode, store: Dict[str, Any], semiring: str = "prod_prob") -> Union[float, "torch.Tensor"]:
        """
        Replay a proof node against a base store and semiring semantics.

        Semantics (prod_prob):
        - fact: if store has tensor for predicate, return store[predicate][indices].
                otherwise fall back to node.value if provided, else 0.
        - copy: value = prob-OR of replay(child) across children (+ node.value if present),
                then prob-OR with any existing head evidence in store.
        - compose: for each consecutive pair in children, value = prod-AND(replay(left), replay(right)),
                   aggregate via prob-OR across all pairs (+ node.value if present), then prob-OR with head baseline.
        """
        if semiring != "prod_prob":
            raise NotImplementedError(f"Unsupported semiring: {semiring}")

        def _baseline_for(n: ProofNode) -> Optional[Union[float, "torch.Tensor"]]:
            arr = store.get(n.predicate, None)
            if torch is not None and isinstance(arr, torch.Tensor):
                return arr[n.indices]
            if arr is not None:
                # mapping-like baseline
                try:
                    return arr[n.indices]  # type: ignore[index]
                except Exception:
                    pass
            return None

        if node.kind == "fact":
            arr = store.get(node.predicate, None)
            if torch is not None and isinstance(arr, torch.Tensor):
                return arr[node.indices]
            # fallback: mapping or provided node.value
            if arr is not None:
                try:
                    return arr[node.indices]  # type: ignore[index]
                except Exception:
                    pass
            if node.value is not None:
                return node.value
            return torch.tensor(0.0) if torch is not None else 0.0

        contributions: List[Union[float, "torch.Tensor"]] = []
        base = _baseline_for(node)
        if base is not None:
            contributions.append(base)

        if node.value is not None:
            contributions.append(node.value)

        if node.kind == "copy":
            for ch in node.children:
                v = self.replay(ch, store, semiring=semiring)
                contributions.append(v)
            return prob_or_many(contributions)

        if node.kind == "compose":
            ch = node.children
            # Process children as pairs: (0,1), (2,3), ...
            if len(ch) >= 2:
                for i in range(0, len(ch) - 1, 2):
                    lv = self.replay(ch[i], store, semiring=semiring)
                    rv = self.replay(ch[i + 1], store, semiring=semiring)
                    conj = _prod_and(lv, rv, eps=EPS)
                    contributions.append(conj)
            # If odd child remains, it's ignored (incomplete pair)
            return prob_or_many(contributions)

        raise ValueError(f"Unknown node kind: {node.kind}")

    # Serialization helpers (optional for tests)
    def to_dict(self, node: ProofNode) -> Dict[str, Any]:
        def _ser(n: ProofNode) -> Dict[str, Any]:
            d: Dict[str, Any] = {
                "kind": n.kind,
                "predicate": n.predicate,
                "indices": list(n.indices),
                "meta": dict(n.meta),
                "children": [_ser(c) for c in n.children],
            }
            if n.value is not None:
                if _is_tensor(n.value):
                    t = n.value
                    if t.numel() == 1:
                        d["value"] = float(t.item())
                    else:
                        d["value"] = t.detach().cpu().tolist()
                else:
                    d["value"] = float(n.value)
            return d

        return _ser(node)

    def from_dict(self, data: Dict[str, Any]) -> ProofNode:
        def _de(d: Dict[str, Any]) -> ProofNode:
            raw_val = d.get("value", None)
            val_parsed: Optional[Union[float, "torch.Tensor"]]
            if raw_val is None:
                val_parsed = None
            else:
                if torch is not None and isinstance(raw_val, (list, tuple)):
                    try:
                        # If convertible to float, treat as scalar
                        val_parsed = float(raw_val)  # type: ignore[arg-type]
                    except Exception:
                        val_parsed = torch.tensor(raw_val, dtype=torch.float32)
                else:
                    val_parsed = float(raw_val)
            return ProofNode(
                kind=d["kind"],
                predicate=d["predicate"],
                indices=tuple(d.get("indices", [])),
                value=val_parsed,
                children=[_de(c) for c in d.get("children", [])],
                meta=dict(d.get("meta", {})),
            )

        return _de(data)