"""Train a small predictor that maps date-level summary features to PCA coefficients."""
from __future__ import annotations

import pickle
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class CoeffPredictor(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),
            nn.Linear(hidden//2, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def _normalize_quotes_dict(quotes_dict):
    import pandas as pd
    normalized = {}
    for orig_k, v in quotes_dict.items():
        try:
            nk = str(pd.Timestamp(orig_k).normalize().date())
        except Exception:
            nk = str(orig_k)
        normalized[nk] = v
    return normalized


def _make_features_from_quotes(quotes_dict, date_key: str):
    # quotes_dict keys may be date strings or timestamp-like objects.
    norm_quotes = _normalize_quotes_dict(quotes_dict)
    q = norm_quotes.get(str(date_key))
    if q is None:
        return None
    import numpy as _np
    x = q
    # simple aggregated features
    feat = _np.array([
        len(x),
        float(x['log_moneyness'].mean()),
        float(x['log_moneyness'].std()),
        float(x['maturity_days'].mean()),
        float(x['maturity_days'].std()),
        float(x['mid'].mean()),
        float(x['mid'].std()),
    ], dtype=_np.float32)
    # replace nan with zeros
    feat[_np.isnan(feat)] = 0.0
    return feat


def train_predictor(coeffs_pkl: str | Path, quotes_dict, out_path: str | Path,
                    epochs=200, lr=1e-3, verbose=True):
    coeffs_pkl = Path(coeffs_pkl)
    out_path = Path(out_path)
    with open(coeffs_pkl, 'rb') as f:
        data = pickle.load(f)
    coeffs = data['coeffs']  # dict[str] -> ndarray(k,)
    quotes_dict = _normalize_quotes_dict(quotes_dict)

    X_list = []
    Y_list = []
    for d, c in coeffs.items():
        feats = _make_features_from_quotes(quotes_dict, d)
        if feats is None:
            continue
        X_list.append(feats)
        Y_list.append(c)

    if not X_list:
        if verbose:
            print('No overlapping dates to train predictor')
        return None

    X = np.stack(X_list, axis=0)
    Y = np.stack(Y_list, axis=0)

    # normalize features
    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, keepdims=True) + 1e-6
    Xn = (X - mu) / sigma

    in_dim = Xn.shape[1]
    out_dim = Y.shape[1]
    model = CoeffPredictor(in_dim, out_dim, hidden=max(32, in_dim * 8))

    device = torch.device('cpu')
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    Xtorch = torch.from_numpy(Xn).to(device)
    Ytorch = torch.from_numpy(Y).to(device)

    best_loss = float('inf')
    best_state = None
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        pred = model(Xtorch)
        loss = loss_fn(pred, Ytorch)
        loss.backward()
        opt.step()
        val = loss.item()
        if verbose and (ep % max(1, epochs//10) == 0):
            print(f'  [pca_pred] epoch {ep+1}/{epochs} loss={val:.6f}')
        if val < best_loss:
            best_loss = val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # save model + normalization
    torch.save({'state': model.state_dict(), 'mu': mu, 'sigma': sigma}, str(out_path))
    if verbose:
        print(f'  Saved PCA coefficient predictor to {out_path} (loss={best_loss:.6f})')
    return out_path
