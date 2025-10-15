"""
Perception adapters for bridging neural models into soft predicates.

Exports:
- ClassificationAdapter: map class logits to unary predicate probabilities.
- BinaryRelationAdapter: map pairwise logits or embeddings to binary predicate probabilities.

These adapters are optional utilities that write tensors into a pre-allocated
predicate store used by the logic engine. They do not modify engine semantics.

See neurosym.perception.adapters for implementation details.
"""

from .adapters import ClassificationAdapter, BinaryRelationAdapter

__all__ = ["ClassificationAdapter", "BinaryRelationAdapter"]