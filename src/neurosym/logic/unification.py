from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def clamp01(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Clamp tensor values to open interval (eps, 1 - eps).

    Args:
        x: Input tensor.
        eps: Small epsilon for numerical safety.

    Returns:
        Tensor clamped to (eps, 1 - eps).
    """
    return x.clamp(min=eps, max=1.0 - eps)


def cosine_sim(u: torch.Tensor, v: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """
    Cosine-based similarity in [0,1] with temperature.

    sim(u, v) = sigmoid(tau * cos(u, v))

    Args:
        u: (..., D) tensor
        v: (..., D) tensor
        tau: scalar tensor temperature

    Returns:
        (...,) tensor with values in (0,1)
    """
    # Ensure numerical stability by normalizing; F.cosine_similarity does this safely
    cos = F.cosine_similarity(u, v, dim=-1)
    s = torch.sigmoid(tau.to(dtype=u.dtype, device=u.device) * cos)
    return s


def rbf_sim(u: torch.Tensor, v: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """
    Radial-basis-function (Gaussian) similarity in [0,1].

    sim(u, v) = exp(-||u - v||^2 / (2 * sigma^2))

    Args:
        u: (..., D) tensor
        v: (..., D) tensor
        sigma: scalar tensor bandwidth (> 0)

    Returns:
        (...,) tensor with values in (0,1]
    """
    diff = u - v
    dist2 = (diff * diff).sum(dim=-1)
    sig = sigma.to(dtype=u.dtype, device=u.device)
    denom = 2.0 * (sig * sig + torch.finfo(u.dtype).eps)
    return torch.exp(-dist2 / denom)


@dataclass(frozen=True)
class Var:
    """
    Lightweight variable marker for pattern atoms.

    Fields:
        id: integer variable identifier (for downstream bookkeeping)
    """
    id: int


class SoftUnifier(nn.Module):
    """
    A differentiable, soft unifier for symbols and atoms using learnable embeddings.

    Supports cosine (with temperature tau) and RBF similarities.
    All returned scores are in (eps, 1 - eps) to maintain gradient flow safety.

    Public API:
      - score_constants: score two constants by index
      - score_predicates: score two predicates by index
      - score_atoms: score unification of two ground atoms (predicate + args)
      - score_pattern_vs_ground: score pattern atom (with variables) vs ground atom and
                                 return per-variable distributions over constants.

    Notes:
      - This module is self-contained and does not integrate into engines in this subtask.
      - Device/dtype follow the underlying embedding tables.
    """

    def __init__(
        self,
        dim: int = 32,
        similarity: str = "cosine",
        tau: float = 10.0,
        sigma: float = 0.5,
        predicate_weight: float = 1.0,
        clamp_eps: float = 1e-7,
    ) -> None:
        """
        Initialize the SoftUnifier.

        Args:
            dim: Embedding dimension (for documentation parity; table controls actual dims).
            similarity: "cosine" or "rbf".
            tau: Temperature for cosine similarity (higher -> sharper).
            sigma: Bandwidth for RBF similarity.
            predicate_weight: Exponent weight on predicate similarity in atom score.
            clamp_eps: Epsilon for clamping outputs into (eps, 1 - eps).
        """
        super().__init__()
        if similarity not in {"cosine", "rbf"}:
            raise ValueError(f"Unknown similarity: {similarity}")
        self.dim = int(dim)
        self.similarity = similarity
        # Make tau/sigma learnable to support gradient flow w.r.t. similarity parameters
        self.tau = nn.Parameter(torch.tensor(float(tau), dtype=torch.get_default_dtype()))
        self.sigma = nn.Parameter(torch.tensor(float(sigma), dtype=torch.get_default_dtype()))
        # Predicate weight is a scalar hyperparameter; keep as float (not learnable) by default
        self.predicate_weight = float(predicate_weight)
        self.clamp_eps = float(clamp_eps)

    @torch.no_grad()
    def _ensure_same_device(self, table: "SoftSymbolTable") -> None:
        # No-op helper to document intent. Unifier holds no state requiring sync.
        _ = table

    def _embed_indices(
        self, emb: nn.Embedding, idx: Union[int, torch.Tensor]
    ) -> torch.Tensor:
        if not isinstance(idx, torch.Tensor):
            idx = torch.tensor(idx, dtype=torch.long, device=emb.weight.device)
        else:
            idx = idx.to(device=emb.weight.device, dtype=torch.long)
        return emb(idx)

    def _pairwise_sim(self, ua: torch.Tensor, ub: torch.Tensor) -> torch.Tensor:
        if self.similarity == "cosine":
            s = cosine_sim(ua, ub, self.tau)
        else:
            s = rbf_sim(ua, ub, self.sigma)
        return clamp01(s, self.clamp_eps)

    def score_constants(
        self, a_idx: torch.Tensor, b_idx: torch.Tensor, table: "SoftSymbolTable"
    ) -> torch.Tensor:
        """
        Score similarity between two constants by index.

        Args:
            a_idx: Index tensor for constant A (any shape of longs or convertible).
            b_idx: Index tensor for constant B.
            table: SoftSymbolTable with constant embeddings.

        Returns:
            Tensor of scores in (eps, 1 - eps) with shape broadcast from indices (no reduction).
        """
        if table.constants is None:
            raise RuntimeError("No constants in table. Add constants before scoring.")
        ua = self._embed_indices(table.constants, a_idx)
        ub = self._embed_indices(table.constants, b_idx)
        return self._pairwise_sim(ua, ub)

    def score_predicates(
        self, p_idx: torch.Tensor, q_idx: torch.Tensor, table: "SoftSymbolTable"
    ) -> torch.Tensor:
        """
        Score similarity between two predicates by index.

        Args:
            p_idx: Index tensor for predicate P (any shape of longs or convertible).
            q_idx: Index tensor for predicate Q.
            table: SoftSymbolTable with predicate embeddings.

        Returns:
            Tensor of scores in (eps, 1 - eps) with shape broadcast from indices (no reduction).
        """
        if table.predicates is None:
            raise RuntimeError("No predicates in table. Add predicates before scoring.")
        up = self._embed_indices(table.predicates, p_idx)
        uq = self._embed_indices(table.predicates, q_idx)
        return self._pairwise_sim(up, uq)

    def _prod_over_last(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0:
            return x
        if x.ndim == 1:
            return x.prod(dim=0)
        return x.prod(dim=-1)

    def score_atoms(
        self,
        a_pred: torch.Tensor,
        a_args: torch.Tensor,
        b_pred: torch.Tensor,
        b_args: torch.Tensor,
        table: "SoftSymbolTable",
    ) -> torch.Tensor:
        """
        Score soft unification of two ground atoms.

        Atom similarity = (predicate_similarity ** predicate_weight)
                          * product_i constant_similarity(a_args[i], b_args[i])

        All outputs clamped to (eps, 1 - eps).

        Args:
            a_pred: Predicate index for atom A (scalar/shapeable tensor).
            a_args: Constant index tensor for atom A arguments (..., arity).
            b_pred: Predicate index for atom B.
            b_args: Constant index tensor for atom B arguments (..., arity).
            table: Symbol table.

        Returns:
            Tensor of scores in (eps, 1 - eps). If inputs are scalar, returns scalar 0-D tensor.
        """
        p_sim = self.score_predicates(a_pred, b_pred, table)
        c_sims = self.score_constants(a_args, b_args, table)
        c_prod = self._prod_over_last(c_sims)
        atom = (p_sim ** self.predicate_weight) * c_prod
        return clamp01(atom, self.clamp_eps)

    @torch.no_grad()
    def _softmax01(self, x: torch.Tensor) -> torch.Tensor:
        # Softmax produces (0,1) and sums to 1; no clamp to preserve exact normalization.
        return F.softmax(x, dim=-1)

    def score_pattern_vs_ground(
        self,
        pat_pred: torch.Tensor,
        pat_args: List[Union[int, Var]],
        g_pred: torch.Tensor,
        g_args: torch.Tensor,
        table: "SoftSymbolTable",
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor]]]:
        """
        Score pattern-vs-ground atom unification and produce per-variable arg distributions.

        Variables in the pattern match any ground constant with probability given by the
        softmax over similarities to all constants.

        The overall "score" multiplies:
          - predicate similarity ** predicate_weight, and
          - per-argument constant similarities ONLY for bound constants in the pattern
            (variable positions contribute multiplicative neutral factor 1).

        Outputs:
          - "score": scalar tensor in (eps, 1 - eps)
          - "arg_dists": List[Tensor] where each is a distribution over constants (shape [num_constants]),
                         values in (0,1) and sum to 1.

        Args:
            pat_pred: Predicate index for pattern atom (scalar/shapeable tensor).
            pat_args: List of ints (constant indices) or Var sentinels.
            g_pred: Predicate index for ground atom.
            g_args: Tensor of constant indices for ground atom arguments (shape [arity]).
            table: Symbol table.

        Returns:
            Dict with "score" and "arg_dists" as described.
        """
        if table.constants is None or table.predicates is None:
            raise RuntimeError("Table embeddings are not initialized (add constants/predicates).")

        device = table.constants.weight.device
        # Predicate term
        p_sim = self.score_predicates(pat_pred, g_pred, table)
        score = (p_sim ** self.predicate_weight).to(device=device)

        # Prepare outputs
        arg_dists: List[torch.Tensor] = []

        # Ensure ground args tensor is on the right device/dtype
        if not isinstance(g_args, torch.Tensor):
            g_args = torch.tensor(g_args, dtype=torch.long, device=device)
        else:
            g_args = g_args.to(device=device, dtype=torch.long)

        # All constant embeddings for building distributions
        all_const_emb = table.constants.weight  # (C, D)
        num_const = all_const_emb.shape[0]

        for i, a in enumerate(pat_args):
            if isinstance(a, Var):
                # Build distribution over constants for this variable position against the ground argument
                g_i = g_args[i]
                g_emb = self._embed_indices(table.constants, g_i)  # (D,)
                # Broadcast to (C, D)
                g_emb_rep = g_emb.expand(num_const, -1)
                sims = self._pairwise_sim(all_const_emb, g_emb_rep)  # (C,)
                # Softmax over similarity (acts as logits)
                dist = self._softmax01(sims)
                arg_dists.append(dist)
                # Variable contributes multiplicative neutral factor (1.0) to score
            else:
                # Bound constant in pattern: multiply its similarity with ground constant
                c_idx = torch.tensor(a, dtype=torch.long, device=device) if not isinstance(a, torch.Tensor) else a.to(device=device, dtype=torch.long)
                g_i = g_args[i]
                c_sim = self.score_constants(c_idx, g_i, table)
                score = score * c_sim

        score = clamp01(score, self.clamp_eps)
        # Ensure scalar return for score if inputs were scalar
        return {"score": score, "arg_dists": arg_dists}


class SoftSymbolTable(nn.Module):
    """
    Symbol table managing mappings and learnable embeddings for constants and predicates.

    Embeddings:
        - constants: nn.Embedding(num_constants, dim)
        - predicates: nn.Embedding(num_predicates, dim)

    API:
        - add_constants(names) -> list[int]
        - add_predicates(names) -> list[int]
        - idx_of_const(name) -> int
        - idx_of_pred(name) -> int

    Initialization supports optional seeded weights by passing tensors after creation,
    otherwise Kaiming-normal is used for new rows on expansion.
    """

    def __init__(
        self,
        dim: int = 32,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        constants_init: Optional[torch.Tensor] = None,
        predicates_init: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Construct a SoftSymbolTable.

        Args:
            dim: Embedding dimension.
            device: Optional device for embeddings.
            dtype: Optional dtype (default: torch.get_default_dtype()).
            constants_init: Optional tensor of shape (C, dim) to seed constant embeddings.
            predicates_init: Optional tensor of shape (P, dim) to seed predicate embeddings.
        """
        super().__init__()
        self.dim = int(dim)
        self._device = device
        self._dtype = dtype if dtype is not None else torch.get_default_dtype()

        # Name mappings
        self.const2idx: Dict[str, int] = {}
        self.pred2idx: Dict[str, int] = {}

        # Embedding modules; constructed lazily or from init tensors
        self.constants: Optional[nn.Embedding] = None
        self.predicates: Optional[nn.Embedding] = None

        if constants_init is not None:
            if constants_init.shape[1] != self.dim:
                raise ValueError("constants_init dim mismatch")
            self.constants = nn.Embedding(
                num_embeddings=constants_init.shape[0],
                embedding_dim=self.dim,
                sparse=False,
                _weight=constants_init.to(device=device, dtype=self._dtype),
            )

        if predicates_init is not None:
            if predicates_init.shape[1] != self.dim:
                raise ValueError("predicates_init dim mismatch")
            self.predicates = nn.Embedding(
                num_embeddings=predicates_init.shape[0],
                embedding_dim=self.dim,
                sparse=False,
                _weight=predicates_init.to(device=device, dtype=self._dtype),
            )

    @property
    def num_constants(self) -> int:
        return 0 if self.constants is None else self.constants.num_embeddings

    @property
    def num_predicates(self) -> int:
        return 0 if self.predicates is None else self.predicates.num_embeddings

    def _new_embedding(self, rows: int) -> nn.Embedding:
        emb = nn.Embedding(
            num_embeddings=rows,
            embedding_dim=self.dim,
            sparse=False,
            device=self._device,
            dtype=self._dtype,
        )
        nn.init.kaiming_normal_(emb.weight, nonlinearity="linear")
        return emb

    def _expand_embedding(self, emb: Optional[nn.Embedding], add_rows: int) -> nn.Embedding:
        if add_rows <= 0:
            return emb if emb is not None else self._new_embedding(0)
        if emb is None:
            # Create fresh embedding with add_rows
            new_emb = self._new_embedding(add_rows)
            return new_emb
        old_rows = emb.num_embeddings
        new_rows = old_rows + add_rows
        new_emb = self._new_embedding(new_rows)
        # Copy old weights
        with torch.no_grad():
            new_emb.weight[:old_rows].copy_(emb.weight.detach())
        return new_emb

    def add_constants(self, names: List[str]) -> List[int]:
        """
        Add constants by name, returning their indices (existing or new).

        Args:
            names: List of constant names.

        Returns:
            List of indices aligned with input order.
        """
        indices: List[int] = []
        to_add: List[str] = []
        for n in names:
            if n in self.const2idx:
                indices.append(self.const2idx[n])
            else:
                # Placeholder; final index after expansion
                indices.append(-1)
                to_add.append(n)

        # Expand embedding once for all new names
        if to_add:
            new_rows = len(to_add)
            self.constants = self._expand_embedding(self.constants, new_rows)
            # Assign indices for new names in insertion order
            start = self.num_constants - new_rows
            for k, name in enumerate(to_add):
                idx = start + k
                self.const2idx[name] = idx

            # Fill back the placeholder indices
            ptr = 0
            for i, n in enumerate(names):
                if indices[i] == -1:
                    indices[i] = self.const2idx[to_add[ptr]]
                    ptr += 1

        # Ensure contiguous tensor parameters are registered properly
        if self.constants is not None:
            self._register_state_dict_hook(lambda *args, **kwargs: None)  # no-op to ensure module tracks params
        return indices

    def add_predicates(self, names: List[str]) -> List[int]:
        """
        Add predicates by name, returning their indices (existing or new).

        Args:
            names: List of predicate names.

        Returns:
            List of indices aligned with input order.
        """
        indices: List[int] = []
        to_add: List[str] = []
        for n in names:
            if n in self.pred2idx:
                indices.append(self.pred2idx[n])
            else:
                indices.append(-1)
                to_add.append(n)

        if to_add:
            new_rows = len(to_add)
            self.predicates = self._expand_embedding(self.predicates, new_rows)
            start = self.num_predicates - new_rows
            for k, name in enumerate(to_add):
                idx = start + k
                self.pred2idx[name] = idx

            ptr = 0
            for i, n in enumerate(names):
                if indices[i] == -1:
                    indices[i] = self.pred2idx[to_add[ptr]]
                    ptr += 1

        if self.predicates is not None:
            self._register_state_dict_hook(lambda *args, **kwargs: None)
        return indices

    def idx_of_const(self, name: str) -> int:
        """
        Fetch index of a constant by name.

        Raises:
            KeyError if the constant name is unknown.
        """
        return self.const2idx[name]

    def idx_of_pred(self, name: str) -> int:
        """
        Fetch index of a predicate by name.

        Raises:
            KeyError if the predicate name is unknown.
        """
        return self.pred2idx[name]