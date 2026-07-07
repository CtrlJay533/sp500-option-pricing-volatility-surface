"""
PCA-based dimensionality reduction and VAR(1) forecasting for DLN surfaces.

Follows the approach from the professor's PDF:
  - Extract per-date 12x11 DLN IV surface grids
  - Stack into matrix X (n x 132)
  - Center and apply PCA to find low-rank basis
  - Compute PCA scores (n x r)
  - Fit VAR(1) model: a_{t+1} = A a_t + e_t
  - Forecast next-day scores â_{n+1}
  - Reconstruct surface: σ̂_{n+1} = μ + V_r â_{n+1}
  - Evaluate against ground truth
"""

import numpy as np
import pickle
from pathlib import Path
from typing import Tuple, Dict, List, Any


def load_dln_surfaces(surfaces_pkl: Path) -> Tuple[List[str], np.ndarray]:
    """Load DLN surfaces from pickle file.
    
    Returns:
        dates: list of date strings (sorted)
        X: matrix (n_dates, 132) where each row is flattened 12x11 surface
    """
    with open(surfaces_pkl, 'rb') as f:
        surfaces_dict = pickle.load(f)
    
    # Sort dates and flatten each surface
    items = sorted(surfaces_dict.items(), key=lambda x: str(x[0]))
    dates = [str(k) for k, _ in items]
    vecs = []
    
    for _, surf in items:
        # surf should be 12x11 IV grid
        vec = surf.ravel().astype(np.float32)
        vecs.append(vec)
    
    X = np.vstack(vecs)  # (n_dates, 132)
    return dates, X


def compute_pca(X: np.ndarray, var_thresh: float = 0.95) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Compute PCA by SVD. Return (mu, basis, scores, r, explained_var_ratio).
    
    Args:
        X: (n, p) data matrix
        var_thresh: variance threshold (e.g., 0.95 for 95%)
    
    Returns:
        mu: (p,) mean vector
        basis: (p, r) principal components
        scores: (n, r) PCA scores
        r: number of retained components
        explained_var_ratio: array of explained variance per component
    """
    # Center the data
    mu = X.mean(axis=0, keepdims=False).astype(np.float32)
    Xc = X - mu[None, :]  # (n, p)
    
    # SVD
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    
    # Explained variance
    var_explained = (S ** 2) / (X.shape[0] - 1)
    total_var = var_explained.sum()
    explained_var_ratio = var_explained / total_var
    cumvar = np.cumsum(explained_var_ratio)
    
    # Find r such that cumulative variance >= var_thresh
    r = int(np.searchsorted(cumvar, var_thresh)) + 1
    r = min(r, len(S))  # Cap at number of components
    
    # Basis: first r right singular vectors (transposed)
    Vr = Vt[:r].T  # (p, r)
    
    # Scores
    scores = Xc.dot(Vr)  # (n, r)
    
    return mu.astype(np.float32), Vr.astype(np.float32), scores.astype(np.float32), r, explained_var_ratio[:r]


def fit_var1(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit VAR(1) model: a_{t+1} = A a_t + e_t.
    
    Args:
        scores: (n, r) PCA scores
    
    Returns:
        A: (r, r) transition matrix
        mean_residual: (r,) mean of residuals (should be ~0)
        cov_residual: (r, r) covariance of residuals
    """
    if scores.shape[0] < 2:
        r = scores.shape[1]
        return (np.eye(r, dtype=np.float32), 
                np.zeros(r, dtype=np.float32), 
                np.eye(r, dtype=np.float32))
    
    # X = scores[:-1].T  (r, n-1)
    # Y = scores[1:].T   (r, n-1)
    # Solve: Y = A X  =>  A = Y X^+ (least squares)
    X = scores[:-1].T  # (r, n-1)
    Y = scores[1:].T   # (r, n-1)
    
    XXT = X.dot(X.T)  # (r, r)
    # Regularize to avoid singularity
    reg = 1e-6 * np.eye(XXT.shape[0], dtype=XXT.dtype)
    XXT_inv = np.linalg.inv(XXT + reg)
    
    A = Y.dot(X.T).dot(XXT_inv)  # (r, r)
    
    # Residuals
    E = Y - A.dot(X)  # (r, n-1)
    mean_residual = E.mean(axis=1)
    cov_residual = E.dot(E.T) / (E.shape[1] - 1)
    
    return A.astype(np.float32), mean_residual.astype(np.float32), cov_residual.astype(np.float32)


def fit_var1_on_diffs(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit VAR(1) model on first differences: Δa_{t+1} = A Δa_t + e_t.
    
    Args:
        scores: (n, r) PCA scores
    
    Returns:
        A: (r, r) transition matrix for the differences
        mean_residual: (r,) mean of residuals
        cov_residual: (r, r) covariance of residuals
    """
    if scores.shape[0] < 3: # Need at least 3 points for 2 differences
        r = scores.shape[1]
        return (np.eye(r, dtype=np.float32), 
                np.zeros(r, dtype=np.float32), 
                np.eye(r, dtype=np.float32))

    diffs = np.diff(scores, axis=0) # (n-1, r)
    
    X = diffs[:-1].T  # (r, n-2)
    Y = diffs[1:].T   # (r, n-2)
    
    XXT = X.dot(X.T)
    reg = 1e-6 * np.eye(XXT.shape[0], dtype=XXT.dtype)
    XXT_inv = np.linalg.inv(XXT + reg)
    
    A = Y.dot(X.T).dot(XXT_inv)
    
    E = Y - A.dot(X)
    return A.astype(np.float32), E.mean(axis=1).astype(np.float32), (E.dot(E.T) / (E.shape[1] - 1)).astype(np.float32)


def forecast_var1(A: np.ndarray, a_last: np.ndarray, steps: int = 1) -> np.ndarray:
    """Forecast next `steps` time steps using VAR(1).
    
    Args:
        A: (r, r) transition matrix
        a_last: (r,) last observed score
        steps: number of steps to forecast
    
    Returns:
        forecasts: (steps, r) forecasted scores
    """
    r = A.shape[0]
    forecasts = []
    a_t = a_last.copy()
    
    for _ in range(steps):
        a_next = A.dot(a_t)
        forecasts.append(a_next)
        a_t = a_next
    
    return np.vstack(forecasts).astype(np.float32)


def reconstruct_surface(mu: np.ndarray, basis: np.ndarray, score: np.ndarray, shape: Tuple[int, int] = (12, 11)) -> np.ndarray:
    """Reconstruct a surface from PCA score.
    
    Args:
        mu: (p,) mean
        basis: (p, r) principal components
        score: (r,) PCA score
        shape: target shape (default 12x11 for IV grid)
    
    Returns:
        surface: reshaped to (12, 11)
    """
    reconstructed = mu + basis.dot(score)
    return reconstructed.reshape(shape).astype(np.float32)


def save_pca_model(out_path: Path, mu: np.ndarray, basis: np.ndarray, dates: List[str], 
                   explained_var_ratio: np.ndarray, r: int) -> None:
    """Save PCA model components."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        mu=mu,
        basis=basis,
        dates=np.array(dates, dtype=object),
        explained_var_ratio=explained_var_ratio,
        r=r,
    )


def load_pca_model(path: Path) -> Dict[str, Any]:
    """Load PCA model components."""
    data = np.load(path, allow_pickle=True)
    return {
        'mu': data['mu'].astype(np.float32),
        'basis': data['basis'].astype(np.float32),
        'dates': list(data['dates']),
        'explained_var_ratio': data['explained_var_ratio'],
        'r': int(data['r']),
    }


def save_var1_model(out_path: Path, A: np.ndarray, mean_residual: np.ndarray, cov_residual: np.ndarray) -> None:
    """Save VAR(1) model parameters."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        A=A,
        mean_residual=mean_residual,
        cov_residual=cov_residual,
    )


def load_var1_model(path: Path) -> Dict[str, np.ndarray]:
    """Load VAR(1) model parameters."""
    data = np.load(path)
    return {
        'A': data['A'].astype(np.float32),
        'mean_residual': data['mean_residual'].astype(np.float32),
        'cov_residual': data['cov_residual'].astype(np.float32),
    }


if __name__ == "__main__":
    print("DLN PCA/VAR(1) forecast utilities. Import and use from notebooks.")
