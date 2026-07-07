"""Pipeline A — Deep Lattice Network (DLN) for IV surface modelling.

Replaces the ISNN with a monotonic lattice network that alternates:
- Calibrators (1D piecewise-linear transforms)
- Linear embeddings (with non-negative constraints on monotonic inputs)
- Ensembles of lattices (multidimensional lookup tables)

Key references:
  You et al. (2017): "Deep Lattice Networks and Partial Monotonic Functions"
  https://arxiv.org/abs/1709.06680
"""

from .dln import DeepLatticeNetwork
from .adapter import train_all, load, eval_grid, eval_at_points, eval_price_at_points

__all__ = [
    'DeepLatticeNetwork',
    'train_all',
    'load',
    'eval_grid',
    'eval_at_points',
    'eval_price_at_points',
]
