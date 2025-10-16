from __future__ import annotations

from typing import Dict, Tuple

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from neurosym.logic.program import Program, CopyRule, ComposeRule
from neurosym.logic import semiring
from neurosym.kernels import compose_binary_select
from neurosym.logic.causal import InterventionSet, apply_interventions


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.engine.unrolled")


class UnrolledEngine:
    """
    Forward-chaining fixed-point via explicit unrolling with early stopping.
    Supports:
      - CopyRule: Head(X,Y) :- Source(X,Y)
      - ComposeRule: Head(X,Y) :- Left(X,Z) AND Right(Z,Y)
    Semantics:
      - AND = product t-norm
      - OR = probabilistic sum (a + b - a*b)
      - Join over Z uses probabilistic sum across Z of the pairwise products:
          contrib[i,j] = 1 - prod_z (1 - Left[i,z] * Right[z,j])
    """
    def __init__(self, max_steps: int = 32, tol: float = 1e-6, kernel_selection: str = "auto", sparse_threshold: float = 0.05, interventions: "InterventionSet | None" = None) -> None:
        _ensure_torch()
        self.max_steps = int(max_steps)
        self.tol = float(tol)
        self.kernel_selection = str(kernel_selection)
        self.sparse_threshold = float(sparse_threshold)
        self.interventions = interventions
        # Lightweight diagnostics populated after forward() runs
        self.last_stats = {}

    @staticmethod
    def _compose_prob_sum(left: "torch.Tensor", right: "torch.Tensor") -> "torch.Tensor":
        # left, right: [N, N], returns [N, N]
        # contributions over Z: [N, N, N] = einsum("iz,zj->ijz", left, right)
        contrib = torch.einsum("iz,zj->ijz", left, right)
        # OR across Z via probabilistic sum: 1 - prod(1 - contrib_z)
        out = 1.0 - torch.prod(1.0 - torch.clamp(contrib, 0.0, 1.0), dim=2)
        return torch.clamp(out, 0.0, 1.0)

    def step(self, program: Program, store: Dict[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
        new_store: Dict[str, "torch.Tensor"] = {k: v for k, v in store.items()}
        for rule in program.rules:
            if isinstance(rule, CopyRule):
                src = store[rule.source]
                new_store[rule.head] = semiring.prob_sum_or(new_store[rule.head], src)
            elif isinstance(rule, ComposeRule):
                a = store[rule.left]
                b = store[rule.right]
                if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0]:
                    raise ValueError(f"Compose shape mismatch: {rule.left}:{tuple(a.shape)} {rule.right}:{tuple(b.shape)}")
                comp = compose_binary_select(
                    a,
                    b,
                    selection=self.kernel_selection,
                    sparse_threshold=self.sparse_threshold,
                )
                new_store[rule.head] = semiring.prob_sum_or(new_store[rule.head], comp)
            else:  # pragma: no cover
                raise TypeError(f"Unknown rule type: {type(rule)}")
        return new_store

    def forward(self, program: Program, device: "torch.device | None" = None, dtype: "torch.dtype | None" = None, interventions: "InterventionSet | None" = None) -> Dict[str, "torch.Tensor"]:
        store = program.empty_store(device=device, dtype=dtype)
        # Materialize interventions masks/values once (device/dtype aligned)
        eff_interv = interventions if interventions is not None else self.interventions
        masks = None
        values = None
        overridden_count = 0
        if eff_interv is not None:
            masks = eff_interv.masks_for(store)
            values = eff_interv.values_for(store)
            overridden_count = int(sum(int(m.sum().item()) for m in masks.values()))
        # Initialize derived predicates to at least their base facts via CopyRule if present
        prev_delta = None
        iters = 0
        for it in range(self.max_steps):
            next_store = self.step(program, store)
            if masks is not None and values is not None:
                next_store = apply_interventions(next_store, masks, values)
            # Early stopping by max absolute diff across all predicates
            deltas = []
            for name in program.predicate_shapes.keys():
                d = torch.max(torch.abs(next_store[name] - store[name]))
                deltas.append(d)
            # If no predicates, define delta as 0.0 on the same device
            any_tensor = next_store[next(iter(next_store))] if next_store else None
            base_device = device or (any_tensor.device if any_tensor is not None else torch.device("cpu"))
            delta = torch.stack(deltas).max() if deltas else torch.tensor(0.0, device=base_device)
            iters = it + 1
            if float(delta) <= self.tol:
                self.last_stats = {
                    "iterations": iters,
                    "converged": True,
                    "residual": float(delta),
                    "tol": float(self.tol),
                    "kernel_selection": str(self.kernel_selection),
                    "sparse_threshold": float(self.sparse_threshold),
                    "interventions": int(overridden_count),
                }
                return next_store
            store = next_store
            prev_delta = delta
        # Max steps reached; record diagnostics and return last store
        residual = float(prev_delta) if prev_delta is not None else float("inf")
        self.last_stats = {
            "iterations": iters,
            "converged": False,
            "residual": residual,
            "tol": float(self.tol),
            "kernel_selection": str(self.kernel_selection),
            "sparse_threshold": float(self.sparse_threshold),
            "interventions": int(overridden_count),
        }
        return store
