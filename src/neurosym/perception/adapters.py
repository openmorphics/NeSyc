from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple, Union, Literal

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = object  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

# Keep epsilon consistent with kernels.dense.EPS_DEFAULT
_EPS: float = 1e-7


def _ensure_torch() -> None:
    if torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for neurosym.perception.adapters")


def _ensure_clamped01(x: "torch.Tensor", eps: float = _EPS) -> "torch.Tensor":
    """
    Clamp a tensor to the open interval (eps, 1-eps) for numerical stability,
    validate finiteness and range.
    """
    _ensure_torch()
    y = torch.clamp(x, eps, 1.0 - eps)
    if not torch.isfinite(y).all():
        raise ValueError("Non-finite values encountered after clamping")
    if (y < 0.0 - 1e-12).any() or (y > 1.0 + 1e-12).any():
        raise ValueError("Values out of [0,1] range after clamping")
    return y


def _map_labels(
    probs: "torch.Tensor",
    label_to_entity: Optional[Union[Mapping[int, int], Sequence[int], "torch.Tensor"]],
    domain_size: int,
) -> "torch.Tensor":
    """
    Map per-class probabilities (shape [C]) to a unary predicate over a domain of size N.

    - If label_to_entity is None, requires N == C and returns probs (clamped).
    - If provided, supports:
        * Mapping[int,int]: label index -> entity index
        * Sequence[int] or 1D LongTensor of length C: entity index per label
      Duplicate entity indices are accumulated via index_add_ (sum), then clamped to [eps, 1-eps].

    Returns:
        Tensor of shape [N] on the same device/dtype as probs.
    """
    _ensure_torch()
    if probs.dim() != 1:
        raise ValueError(f"Expected 1D probs of shape [C], got shape {tuple(probs.shape)}")
    C = int(probs.shape[0])
    if label_to_entity is None:
        if domain_size != C:
            raise ValueError(f"domain_size ({domain_size}) must equal number of classes ({C}) when label_to_entity=None")
        return _ensure_clamped01(probs)

    # Normalize mapping into a LongTensor of indices of length C
    if isinstance(label_to_entity, Mapping):
        idx_list = [None] * C  # type: ignore[list-item]
        for l, e in label_to_entity.items():
            if not (0 <= int(l) < C):
                raise ValueError(f"Label index out of range: {l}")
            idx_list[int(l)] = int(e)
        if any(v is None for v in idx_list):
            raise ValueError("Incomplete label_to_entity mapping; missing some label indices")
        idx = torch.as_tensor([int(v) for v in idx_list], device=probs.device, dtype=torch.long)
    elif isinstance(label_to_entity, torch.Tensor):
        if label_to_entity.dim() != 1 or int(label_to_entity.shape[0]) != C:
            raise ValueError(f"label_to_entity tensor must be shape [C], got {tuple(label_to_entity.shape)} vs C={C}")
        idx = label_to_entity.to(device=probs.device, dtype=torch.long)
    else:
        # Sequence[int]
        seq = list(label_to_entity)
        if len(seq) != C:
            raise ValueError(f"label_to_entity length must equal C={C}, got {len(seq)}")
        idx = torch.as_tensor(seq, device=probs.device, dtype=torch.long)

    if (idx < 0).any() or (idx >= domain_size).any():
        raise ValueError(f"Some mapped entity indices are out of range [0, {domain_size})")

    out = torch.zeros(domain_size, device=probs.device, dtype=probs.dtype)
    # Accumulate to handle potential duplicate mappings robustly
    out.index_add_(0, idx, probs)
    return _ensure_clamped01(out)


class ClassificationAdapter(nn.Module):  # type: ignore[misc]
    """
    Adapter that turns a torch.nn.Module producing class logits into a unary predicate
    tensor of probabilities in [0,1].

    Usage:
      - mode="multilabel": probs = sigmoid(logits)  (independent per class)
      - mode="multiclass": probs = softmax(logits, dim=-1) (normalized over classes)

    Optional label_to_entity mapping places class scores onto a domain-sized vector of length N.
    If mapping is None, requires N == C (identity mapping).

    Integration:
      - Call forward(...) first to produce probabilities.
      - Then call to_store(store, predicate, domain_size) to write a length-N tensor into store[predicate].
      - The returned tensor remains attached to the computation graph, enabling gradients to flow
        from a logic-level loss back into the underlying neural module.

    Notes:
      - This minimal adapter assumes unbatched unary inference (probs shape [C]) when writing to the store.
        Extend later for batched or per-entity feature processing as needed.
      - Ensure the Program is defined with predicate_shapes[predicate] == (N,) to match the written tensor.
    """

    def __init__(
        self,
        module: "nn.Module",
        mode: Literal["multilabel", "multiclass"] = "multilabel",
        label_to_entity: Optional[Union[Mapping[int, int], Sequence[int], "torch.Tensor"]] = None,
        clamp_eps: float = _EPS,
    ) -> None:
        super().__init__()
        _ensure_torch()
        if mode not in ("multilabel", "multiclass"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.module = module
        self.mode = str(mode)
        self.label_to_entity = label_to_entity
        self.clamp_eps = float(clamp_eps)
        self._last_probs: Optional["torch.Tensor"] = None  # cached last forward result

    def forward(self, *args, **kwargs) -> "torch.Tensor":
        """
        Run the underlying module to produce probabilities in [0,1].
        Expects logits of shape [..., C] from the module.

        Returns:
            probs tensor in [0,1] with the same shape as logits.
        """
        _ensure_torch()
        logits: "torch.Tensor" = self.module(*args, **kwargs)
        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"Module.forward must return a torch.Tensor, got {type(logits)}")
        if logits.shape[-1] < 1:
            raise ValueError("Last dimension (classes) must be >= 1")

        if self.mode == "multilabel":
            probs = torch.sigmoid(logits)
        else:
            probs = torch.softmax(logits, dim=-1)
        # We don't clamp here to preserve distributions (esp. softmax sums to 1.0),
        # but to_store will clamp to (eps, 1-eps) before writing into logic store.
        self._last_probs = probs
        return probs

    def _unbatched_probs_1d(self) -> "torch.Tensor":
        """
        Get the last computed probabilities as a 1D tensor [C].
        Supports passing a previous forward with logits shapes [C] or [1, C].
        """
        if self._last_probs is None:
            raise RuntimeError("No probabilities cached. Call forward(...) before to_store(...).")
        p = self._last_probs
        if p.dim() == 1:
            return p
        if p.dim() == 2 and p.shape[0] == 1:
            return p.squeeze(0)
        raise ValueError(f"Only unbatched probs supported for store write; got shape {tuple(p.shape)}")

    def to_store(self, store: Dict[str, "torch.Tensor"], predicate: str, domain_size: int) -> "torch.Tensor":
        """
        Map probs -> unary predicate over domain of size N and write into store[predicate].

        - If store already has a tensor for the predicate, its device/dtype is used.
        - Otherwise, the tensor is created on the probs' device/dtype.

        Values are clamped to [eps, 1-eps] for numerical stability.
        Returns the written tensor (still attached to autograd graph).
        """
        _ensure_torch()
        probs_1d = self._unbatched_probs_1d()
        mapped = _map_labels(probs_1d, self.label_to_entity, int(domain_size))
        # Align device/dtype to existing allocation if present
        if predicate in store:
            base = store[predicate]
            if base.dim() != 1 or int(base.shape[0]) != int(domain_size):
                raise ValueError(
                    f"Preallocated store[{predicate!r}] shape mismatch: got {tuple(base.shape)}, expected ({domain_size},)"
                )
            mapped = mapped.to(device=base.device, dtype=base.dtype)
        mapped = _ensure_clamped01(mapped, eps=self.clamp_eps)
        store[predicate] = mapped
        return mapped


class BinaryRelationAdapter(nn.Module):  # type: ignore[misc]
    """
    Adapter that turns either:
      (A) a module producing pairwise logits for all pairs (dense [N, N]), or
      (B) a module producing embeddings E in R^{N x D} with a similarity function

    into a binary predicate tensor of probabilities in [0,1] with shape [N, N].

    For (B), the similarity options are:
      - 'cosine': sim(i,j) = cosine(e_i, e_j)
      - 'bilinear' (implemented as dot-product): sim(i,j) = e_i^T e_j
    The probabilities are computed as sigmoid(alpha * sim).

    Notes:
      - Supports single-domain (N×N) and typed pair domains (N×M). For 'embedding', the module may return E [N,D] or a tuple (E_left [N,D], E_right [M,D]) for asymmetric composition.
      - CPU-first and dense; in 'pairwise' mode, batched logits [B, N, M] are supported by forward() while to_store requires unbatched [N, M].
    """

    def __init__(
        self,
        module: "nn.Module",
        kind: Literal["pairwise", "embedding"] = "embedding",
        similarity: Literal["cosine", "bilinear"] = "cosine",
        alpha: float = 1.0,
        clamp_eps: float = _EPS,
    ) -> None:
        super().__init__()
        _ensure_torch()
        if kind not in ("pairwise", "embedding"):
            raise ValueError(f"Unsupported kind: {kind}")
        if similarity not in ("cosine", "bilinear"):
            raise ValueError(f"Unsupported similarity: {similarity}")
        self.module = module
        self.kind = str(kind)
        self.similarity = str(similarity)
        self.alpha = float(alpha)
        self.clamp_eps = float(clamp_eps)
        self._last_probs: Optional["torch.Tensor"] = None

    def forward(self, *args, **kwargs) -> "torch.Tensor":
        """
        Run the underlying module and convert outputs to pairwise probabilities in [0,1].

        Returns:
            probs:
              - kind="pairwise": Tensor[N, M] or Tensor[B, N, M] if the module returns logits with shape [N, M] or [B, N, M].
              - kind="embedding": Tensor[N, N] if module returns E [N, D], or Tensor[N, M] if module returns (E_left [N, D], E_right [M, D]).
        """
        _ensure_torch()
        out = self.module(*args, **kwargs)
        if isinstance(out, tuple):
            if self.kind != "embedding" or len(out) != 2:
                raise TypeError(f"Unexpected tuple output from module for kind={self.kind!r}")
        elif not isinstance(out, torch.Tensor):
            raise TypeError(f"Module.forward must return a torch.Tensor (or 2-tuple for 'embedding'), got {type(out)}")

        if self.kind == "pairwise":
            # Allow rectangular logits [N, M] and batched [B, N, M]
            if isinstance(out, torch.Tensor) and out.dim() == 2:
                probs = torch.sigmoid(self.alpha * out)
            elif isinstance(out, torch.Tensor) and out.dim() == 3:
                # Batched logits; caller is responsible for interpreting batches
                probs = torch.sigmoid(self.alpha * out)
            else:
                raise ValueError(f"Pairwise kind expects [N,M] or [B,N,M] logits, got shape {tuple(out.shape) if isinstance(out, torch.Tensor) else 'tuple'}")
        else:
            # kind == "embedding"
            if isinstance(out, tuple):
                El, Er = out
                if not (isinstance(El, torch.Tensor) and isinstance(Er, torch.Tensor)):
                    raise TypeError("Embedding kind expects tensors in the returned tuple")
                if El.dim() != 2 or Er.dim() != 2:
                    raise ValueError(f"Embedding tuple expects [N,D] and [M,D], got {tuple(El.shape)} and {tuple(Er.shape)}")
                if El.shape[1] == 0 or Er.shape[1] == 0:
                    raise ValueError("Embedding dimension D must be > 0")
                if self.similarity == "cosine":
                    Ehl = F.normalize(El, p=2, dim=1, eps=1e-12)
                    Ehr = F.normalize(Er, p=2, dim=1, eps=1e-12)
                    sim = Ehl @ Ehr.t()
                else:
                    # bilinear as dot-product (W = I)
                    sim = El @ Er.t()
            else:
                E: "torch.Tensor" = out
                if E.dim() != 2:
                    raise ValueError(f"Embedding kind expects [N, D], got shape {tuple(E.shape)}")
                if self.similarity == "cosine":
                    if E.shape[1] == 0:
                        raise ValueError("Embedding dimension D must be > 0")
                    Ehat = F.normalize(E, p=2, dim=1, eps=1e-12)
                    sim = Ehat @ Ehat.t()
                else:
                    sim = E @ E.t()
            probs = torch.sigmoid(self.alpha * sim)

        # Cache and return unclamped probabilities; to_store will clamp for stability
        self._last_probs = probs
        return probs

    def to_store(self, store: Dict[str, "torch.Tensor"], predicate: str) -> "torch.Tensor":
        """
        Write a dense [N, M] matrix of probabilities into store[predicate], clamped to (eps, 1-eps).

        - If store already has a tensor for the predicate, its device/dtype and shape are validated/used.
        - Otherwise, the tensor is created/placed on the probs' device/dtype.

        Returns:
            The written tensor (still attached to autograd graph).
        """
        _ensure_torch()
        if self._last_probs is None:
            raise RuntimeError("No probabilities cached. Call forward(...) before to_store(...).")
        probs = self._last_probs

        # Only unbatched writes are supported
        if not isinstance(probs, torch.Tensor) or probs.dim() != 2:
            raise ValueError(f"to_store expects unbatched [N,M] probabilities, got shape {tuple(probs.shape) if isinstance(probs, torch.Tensor) else type(probs)}")

        if predicate in store:
            base = store[predicate]
            if base.dim() != 2 or base.shape != probs.shape:
                raise ValueError(
                    f"Preallocated store[{predicate!r}] shape mismatch: got {tuple(base.shape)} expected {tuple(probs.shape)}"
                )
            probs = probs.to(device=base.device, dtype=base.dtype)

        probs = _ensure_clamped01(probs, eps=self.clamp_eps)
        store[predicate] = probs
        return probs