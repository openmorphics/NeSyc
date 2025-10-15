"""
Exploratory differentiable e-graph API.

Exports:
  - EGraph: differentiable e-graph with soft merges
  - ENode: expression node referencing child e-class ids
  - EClass: e-class container with soft weight and embedding
  - RewriteRule, Var: minimal pattern-based rewrite machinery
  - SoftMergeConfig: merge and saturation hyperparameters
"""

from .engine import EGraph, ENode, EClass, SoftMergeConfig
from .rewrite import RewriteRule, Var

__all__ = [
    "EGraph",
    "ENode",
    "EClass",
    "RewriteRule",
    "Var",
    "SoftMergeConfig",
]