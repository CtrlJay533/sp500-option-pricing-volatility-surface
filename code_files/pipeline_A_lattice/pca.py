"""PCA utilities for per-pipeline surfaces.

Build a shared PCA basis from saved (date -> grid) surfaces and project
surfaces to low-dimensional coefficients for storage or downstream models.
"""
from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np


def build_basis_from_surfaces(surfaces_path: str | Path, n_components: int, out_path: str | Path):
    surfaces_path = Path(surfaces_path)
    out_path = Path(out_path)
    with open(surfaces_path, 'rb') as f:
        surfaces = pickle.load(f)
    dates = sorted(surfaces)
    mats = [surfaces[d].ravel() for d in dates]
    X = np.stack(mats, axis=0).astype(np.float64)  # D x P
    mean = X.mean(axis=0)
    Xc = X - mean
    # SVD for PCA
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    basis = Vt[:n_components].T  # P x k
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, mean=mean, basis=basis, dates=np.array(dates, dtype='U'))
    return out_path


def project_surfaces_to_coeffs(surfaces_path: str | Path, basis_npz_path: str | Path, out_path: str | Path):
    surfaces_path = Path(surfaces_path)
    basis_npz_path = Path(basis_npz_path)
    out_path = Path(out_path)
    with open(surfaces_path, 'rb') as f:
        surfaces = pickle.load(f)
    data = np.load(basis_npz_path)
    mean = data['mean']
    basis = data['basis']  # P x k
    dates = sorted(surfaces)
    coeffs = {}
    for d in dates:
        v = surfaces[d].ravel().astype(np.float64)
        c = basis.T.dot(v - mean)
        coeffs[str(d)] = c.astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump({'coeffs': coeffs, 'basis_path': str(basis_npz_path)}, f)
    return out_path


def train_coeff_predictor_if_possible(surfaces_path, basis_npz_path, quotes_dict, models_dir, verbose=True):
    """Train a shared predictor from date-level quote summaries -> PCA coeffs if possible.

    Returns path to saved predictor or None.
    """
    models_dir = Path(models_dir)
    coeffs_out = models_dir / 'L_pca_coeffs.pkl'
    if not coeffs_out.exists():
        # project surfaces first
        project_surfaces_to_coeffs(surfaces_path, basis_npz_path, coeffs_out)
    try:
        from .pca_model import train_predictor
    except Exception:
        if verbose:
            print('pca_model not available; skipping predictor training')
        return None
    predictor_path = models_dir / 'L_pca_predictor.pt'
    return train_predictor(coeffs_out, quotes_dict, predictor_path, epochs=200, lr=1e-3, verbose=verbose)
