"""
Utilities to extract ISNN per-date parameter vectors, perform PCA,
fit a simple VAR(1) on PCA scores, forecast next-day scores, and
reconstruct parameter state_dicts for evaluation.

Usage (high-level):
  - load a cached ISNN state dict mapping (from `shared_eval.adapters.pipeline_a_isnn.train_all`)
  - call `extract_param_matrix(state_map)` to get (dates, X, meta)
  - call `compute_pca(X, var_thresh=0.95)` to get (mu, basis, scores)
  - fit VAR(1) via `fit_var1(scores)` and forecast with `forecast_var1`
  - reconstruct theta and convert back to a state_dict with `vector_to_state_dict`
  - load into adapter and evaluate using `shared_eval.adapters.pipeline_a_isnn` helpers

This module avoids external dependencies beyond numpy and torch.
"""

from pathlib import Path
import numpy as np
import pickle
import torch
from typing import Dict, List, Tuple, Any


def state_dict_to_vector(sd: Dict[str, torch.Tensor], keys: List[str]) -> np.ndarray:
    parts = []
    for k in keys:
        v = sd[k].detach().cpu().numpy().ravel()
        parts.append(v)
    if parts:
        return np.concatenate(parts, axis=0)
    return np.zeros(0, dtype=np.float32)


def vector_to_state_dict(vec: np.ndarray, keys: List[str], shapes: List[Tuple[int, ...]]) -> Dict[str, torch.Tensor]:
    out = {}
    pos = 0
    for k, s in zip(keys, shapes):
        size = int(np.prod(s))
        chunk = vec[pos: pos + size]
        out[k] = torch.from_numpy(chunk.reshape(s)).clone()
        pos += size
    return out


def extract_param_matrix(state_map: Dict[Any, Dict[str, Any]]) -> Tuple[List[str], np.ndarray, List[str], List[Tuple[int, ...]]]:
    """Convert a map {date -> entry} into ordered dates list and matrix X (n x P).

    Returns:
      dates: list of date strings (keys of the map)
      X: numpy array (n, P)
      keys: ordered list of state_dict keys used
      shapes: list of shapes corresponding to keys
    """
    items = sorted(state_map.items(), key=lambda x: str(x[0]))
    dates = [str(k) for k, _ in items]
    vecs = []
    keys = None
    shapes = None
    for _, entry in items:
        sd = entry.get('state_dict') or entry.get('model') or entry
        # ensure sd is state_dict mapping
        if keys is None:
            # deterministic ordering
            keys = sorted(list(sd.keys()))
            shapes = [tuple(sd[k].shape) for k in keys]
        else:
            # Sanity check shapes match
            assert keys == sorted(list(sd.keys())), "state_dict keys mismatch across dates"
        vec = state_dict_to_vector(sd, keys)
        vecs.append(vec.astype(np.float32))
    X = np.vstack(vecs)
    return dates, X, keys, shapes


def compute_pca(X: np.ndarray, var_thresh: float = 0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute PCA by SVD. Return (mu, basis, scores, r).

    basis has shape (P, r) and scores is (n, r)
    """
    mu = X.mean(axis=0)
    Xc = X - mu[None, :]
    # SVD on covariance-sized matrix: use economy SVD of Xc
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    # explained variance per component
    var_explained = (S ** 2) / (X.shape[0] - 1)
    total_var = var_explained.sum()
    cumvar = np.cumsum(var_explained) / total_var
    r = int(np.searchsorted(cumvar, var_thresh) + 1)
    Vr = Vt[:r].T  # P x r
    scores = Xc.dot(Vr)
    return mu.astype(np.float32), Vr.astype(np.float32), scores.astype(np.float32), r


def save_pca(out_path: Path, mu: np.ndarray, basis: np.ndarray, explained_ratio: float = 0.95) -> None:
    out = dict(mu=mu, basis=basis, explained_ratio=explained_ratio)
    np.savez_compressed(str(out_path), **out)


def fit_var1(scores: np.ndarray) -> np.ndarray:
    """Fit a VAR(1): a_{t+1} = A a_t + e_t using least squares.

    Returns A (r x r)
    """
    if scores.shape[0] < 2:
        return np.zeros((scores.shape[1], scores.shape[1]), dtype=np.float32)
    X = scores[:-1].T  # r x (n-1)
    Y = scores[1:].T   # r x (n-1)
    # Solve Y = A X  => A = Y X^T (X X^T)^{-1}
    XXT = X.dot(X.T)
    # regularize
    reg = 1e-6 * np.eye(XXT.shape[0], dtype=XXT.dtype)
    A = Y.dot(X.T).dot(np.linalg.inv(XXT + reg))
    return A.astype(np.float32)


def forecast_var1(A: np.ndarray, a_last: np.ndarray) -> np.ndarray:
    return A.dot(a_last)


def reconstruct_theta(mu: np.ndarray, basis: np.ndarray, a_hat: np.ndarray) -> np.ndarray:
    return mu + basis.dot(a_hat)


def save_scores(out_path: Path, dates: List[str], scores: np.ndarray) -> None:
    with open(out_path, 'wb') as f:
        pickle.dump({'dates': dates, 'scores': scores}, f)


def load_state_map(cache_path: Path) -> Dict:
    with open(cache_path, 'rb') as f:
        return pickle.load(f)


if __name__ == "__main__":
    print("This module provides utilities; import functions from Python.")
