"""Pipeline A — Deep Lattice Network for IV surface modelling.

Wraps `code_files/pipeline_A_lattice/` to expose the standard interface:
  - `train_all(quotes_dict, dates, ...)` — fit DLN on all dates, cache to disk.
  - `load(cache_path)` — restore a previously trained run.
  - `eval_at_points(state, date, df)` — Phase-1: evaluate IV at market points.
  - `eval_grid(state, date)` — Phase-2: produce the (12, 11) IV grid.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT / "code_files") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "code_files"))

# Import from our DLN module
from pipeline_A_lattice import (  # noqa: E402
    train_all,
    load,
    eval_grid,
    eval_at_points,
    eval_price_at_points,
)

__all__ = [
    'train_all',
    'load',
    'eval_grid',
    'eval_at_points',
    'eval_price_at_points',
]
