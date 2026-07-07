"""Adapter functions to match the existing pipeline interface."""

import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

from pipeline_A_isnn.stage4_iv_sampling import (
    bs_normalized_call,
    implied_vol_brentq_fallback,
    implied_vol_newton,
)

from shared_eval.eval_grid import LOG_MONEYNESS_GRID, MATURITY_DAYS_GRID, MATURITY_YEARS_GRID

from .dln import DeepLatticeNetwork


def _date_key(date):
    return str(pd.Timestamp(date).date())


def _get_model(model_state, date, device):
    date_key = _date_key(date)
    if date_key not in model_state:
        raise KeyError(f"No trained model found for date {date_key}")
    meta = model_state[date_key]

    # If ensemble states are present, build an ensemble that averages predictions.
    ensemble_states = meta.get('ensemble_states') or []
    if ensemble_states:
        models = []
        for st in ensemble_states:
            m = DeepLatticeNetwork(
                hidden_dim=meta['hidden_dim'],
                num_lattices=meta['num_lattices'],
                lattice_dim=meta['lattice_dim'],
                monotonic_inputs=meta['monotonic_inputs'],
                moneyness_range=meta.get('moneyness_range', (-1.0, 1.0)),
                maturity_range=meta.get('maturity_range', (0.0, 3.0)),
                output_min=meta['output_min'],
                output_max=meta['output_max'],
                num_keypoints_in=meta.get('num_keypoints_in', 15),
                num_keypoints_mid=meta.get('num_keypoints_mid', 10),
                verbose=False,
            ).to(device)
            m.load_state_dict(st)
            m.eval()
            models.append(m)

        class EnsembleModel(nn.Module):
            def __init__(self, models_list):
                super().__init__()
                self.models = nn.ModuleList(models_list)

            def forward(self, x):
                outs = [m(x) for m in self.models]
                stacked = torch.stack(outs, dim=0)
                tv = torch.mean(stacked, dim=0)
                intrinsic = torch.clamp(1.0 - torch.exp(x[:, 0]), min=0.0)
                return intrinsic + tv

        return EnsembleModel(models)

    # Fallback single model
    model = DeepLatticeNetwork(
        hidden_dim=meta['hidden_dim'],
        num_lattices=meta['num_lattices'],
        lattice_dim=meta['lattice_dim'],
        monotonic_inputs=meta['monotonic_inputs'],
        moneyness_range=meta.get('moneyness_range', (-1.0, 1.0)),
        maturity_range=meta.get('maturity_range', (0.0, 3.0)),
        output_min=meta['output_min'],
        output_max=meta['output_max'],
        num_keypoints_in=meta.get('num_keypoints_in', 15),
        num_keypoints_mid=meta.get('num_keypoints_mid', 10),
        verbose=False,
    ).to(device)
    model.load_state_dict(meta['model'])
    model.eval()

    class TimeValueModel(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            intrinsic = torch.clamp(1.0 - torch.exp(x[:, 0]), min=0.0)
            tv = self.m(x)
            return intrinsic + tv
            
    return TimeValueModel(model)


def _configure_torch_threads(num_threads: int):
    torch.set_num_threads(num_threads)
    # Leave interop threads unchanged because PyTorch in notebook sessions
    # often initializes thread pools before this function is called.

def _normalized_vega(m, T_years, iv):
    """Calculate Black-Scholes vega for normalized inputs to use as loss weights."""
    iv = np.clip(iv, 1e-4, 5.0)
    d1 = (-m + 0.5 * iv**2 * T_years) / (iv * np.sqrt(T_years) + 1e-9)
    return np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * np.sqrt(T_years)


def _train_single_date(
    date,
    df,
    quick,
    batch_size,
    lattice_dim,
    learning_rate,
    weight_decay,
    num_epochs,
    verbose,
):
    _configure_torch_threads(1)
    import torch
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset, random_split
    from .dln import DeepLatticeNetwork, choose_dln_capacity, _estimate_dln_params, _evaluate_loader

    x = df[['log_moneyness', 'maturity_days']].values.astype(np.float32)
    norm_factor = (df['discount'].values * df['fwd_price'].values).astype(np.float32)
    y = df['mid'].values.astype(np.float32) / np.maximum(norm_factor, 1e-9)
    y = np.clip(y, 1e-6, 1.0 - 1e-6)

    hidden_dim, num_lattices = choose_dln_capacity(len(df), lattice_dim=lattice_dim)
    param_est = _estimate_dln_params(hidden_dim, num_lattices, lattice_dim)

    T_years = (df['maturity_days'].values / 365.0).astype(np.float32)
    if 'iv' in df.columns:
        iv = df['iv'].values.astype(np.float32)
    else:
        iv = _invert_price_to_iv(y, x[:, 0], T_years).astype(np.float32)
        
    vega = _normalized_vega(x[:, 0], T_years, iv)
    # Normalize weights so learning rate doesn't need to change drastically
    vega_weights = (vega / (np.mean(vega) + 1e-8)).astype(np.float32)

    val_size = max(1, int(len(df) * 0.2)) if len(df) >= 20 else 0
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y).unsqueeze(-1), torch.from_numpy(vega_weights))
    if val_size > 0:
        train_size = len(df) - val_size
        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )
        val_loader = DataLoader(val_dataset, batch_size=min(batch_size, val_size), shuffle=False)
    else:
        train_dataset = dataset
        val_loader = None

    train_loader = DataLoader(train_dataset, batch_size=min(batch_size, len(train_dataset)), shuffle=True)

    moneyness_min = float(x[:, 0].min() - 0.1)
    moneyness_max = float(x[:, 0].max() + 0.1)
    maturity_min = float(max(x[:, 1].min() - 5.0, 0.0))
    maturity_max = float(x[:, 1].max() + 5.0)

    # Adaptive calibrator keypoints based on data size
    num_keypoints_in = int(min(15, max(6, len(df) // 40)))
    num_keypoints_mid = int(min(12, max(4, hidden_dim // 2)))

    model = DeepLatticeNetwork(
        hidden_dim=hidden_dim,
        num_lattices=num_lattices,
        lattice_dim=lattice_dim,
        monotonic_inputs=[1],
        moneyness_range=(moneyness_min, moneyness_max),
        maturity_range=(maturity_min, maturity_max),
        num_keypoints_in=num_keypoints_in,
        num_keypoints_mid=num_keypoints_mid,
        output_min=0.0,
        output_max=1.0,
        verbose=False,
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    # Use Huber-like loss for robustness, reduction='none' for vega weighting
    criterion = torch.nn.SmoothL1Loss(beta=1.0, reduction='none')
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=20,
        factor=0.5,
        min_lr=1e-6,
    )

    best_loss = float('inf')
    best_state = None
    # Snapshot ensembling: keep up to top-k best states
    ensemble_snapshots = []
    ensemble_k = 3
    no_improve = 0
    patience = 30

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        model.train()
        for x_batch, y_batch, w_batch in train_loader:
            x_batch = x_batch
            y_batch = y_batch
            optimizer.zero_grad()
            
            tv_pred = model(x_batch).unsqueeze(-1)
            
            raw_loss = criterion(tv_pred, y_batch)
            loss = (raw_loss * w_batch.unsqueeze(-1)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            model.project_to_constraints()
            epoch_loss += loss.item() * x_batch.shape[0]

        train_loss = epoch_loss / len(train_loader.dataset)
        if val_loader is not None:
            val_loss = _evaluate_loader(model, val_loader, criterion, torch.device('cpu'))
            scheduler.step(val_loss)
            current_loss = val_loss
        else:
            scheduler.step(train_loss)
            current_loss = train_loss

        if current_loss < best_loss - 1e-8:
            best_loss = current_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            # Add snapshot (keep best few)
            ensemble_snapshots.append(best_state.copy())
            if len(ensemble_snapshots) > ensemble_k:
                ensemble_snapshots.pop(0)
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch + 1) % max(1, num_epochs // 4) == 0:
            if val_loader is not None:
                print(
                    f"    [{pd.Timestamp(date).date()}] Epoch {epoch + 1}/{num_epochs} "
                    f"| train={train_loss:.6f} | val={val_loss:.6f}"
                )
            else:
                print(f"    [{pd.Timestamp(date).date()}] Epoch {epoch + 1}/{num_epochs} | loss={train_loss:.6f}")

        if no_improve >= patience:
            if verbose:
                print(f"    [{pd.Timestamp(date).date()}] Early stopping after {epoch + 1} epochs")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    result_meta = {
        'model': model.state_dict(),
        'hidden_dim': hidden_dim,
        'num_lattices': num_lattices,
        'lattice_dim': lattice_dim,
        'monotonic_inputs': [1],
        'moneyness_range': (moneyness_min, moneyness_max),
        'maturity_range': (maturity_min, maturity_max),
        'output_min': 0.0,
        'output_max': 1.0,
        'quote_count': len(df),
        'param_estimate': param_est,
        'best_loss': best_loss,
        'num_keypoints_in': num_keypoints_in,
        'num_keypoints_mid': num_keypoints_mid,
    }

    # If we collected snapshots (more than 1), save them for ensemble prediction
    if ensemble_snapshots:
        # store their state_dicts
        result_meta['ensemble_states'] = [s for s in ensemble_snapshots]

    return (pd.Timestamp(date).normalize(), result_meta)


def _train_date_sequential(
    args,
):
    return _train_single_date(*args)


def _build_worker_args(date, df, quick, batch_size, lattice_dim, learning_rate, weight_decay, num_epochs, verbose):
    return (date, df, quick, batch_size, lattice_dim, learning_rate, weight_decay, num_epochs, verbose)


def _invert_price_to_iv(c_norm, log_moneyness, maturity_years):
    intrinsic = np.maximum(0.0, 1.0 - np.exp(log_moneyness))
    c_norm_clamped = np.clip(c_norm, intrinsic + 1e-8, 1.0 - 1e-8)
    has_time_value = (c_norm_clamped - intrinsic) > 1e-7

    iv = np.zeros_like(c_norm_clamped, dtype=np.float64)
    if has_time_value.any():
        iv[has_time_value] = implied_vol_newton(
            c_norm_clamped[has_time_value],
            log_moneyness[has_time_value],
            maturity_years[has_time_value],
        )

    nan_mask = np.isnan(iv) & has_time_value
    if nan_mask.any():
        for idx in np.where(nan_mask)[0]:
            iv[idx] = implied_vol_brentq_fallback(
                c_norm_clamped[idx],
                log_moneyness[idx],
                maturity_years[idx],
            )

    iv[np.isnan(iv)] = 0.0
    return iv


def train_all(quotes_dict, dates, quick=False, cache_path=None, verbose=True, workers=1):
    """Train a DLN model per date using normalized call prices."""
    workers = max(1, int(workers))
    os_cpu = os.cpu_count() or 1
    workers = min(workers, os_cpu)
    _configure_torch_threads(max(1, min(4, os_cpu // 2)))

    learning_rate = 1e-3
    weight_decay = 1e-4
    num_epochs = 30 if quick else 120
    batch_size = 64
    lattice_dim = 2  # Keep as 2D inputs per lattice

    if verbose:
        print(
            f"[Pipeline A Lattice] Training per-day DLN with adaptive capacity, "
            f"validation, and workers={workers}"
        )

    model_state = {}
    date_args = []
    for d in dates:
        if d not in quotes_dict:
            continue
        df = quotes_dict[d]
        if len(df) < 8:
            continue
        date_args.append(
            _build_worker_args(
                d,
                df,
                quick,
                batch_size,
                lattice_dim,
                learning_rate,
                weight_decay,
                num_epochs,
                verbose,
            )
        )

    if workers > 1 and len(date_args) > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_date = {
                executor.submit(_train_single_date, *args): args[0]
                for args in date_args
            }
            for future in as_completed(future_to_date):
                date_key, model_info = future.result()
                model_state[str(date_key.date())] = model_info
                if verbose:
                    print(
                        f"  Completed {date_key.date()} | quotes={model_info['quote_count']} "
                        f"| hidden_dim={model_info['hidden_dim']} "
                        f"| num_lattices={model_info['num_lattices']} "
                        f"| params={model_info['param_estimate']} "
                        f"| best_loss={model_info['best_loss']:.6f}"
                    )
    else:
        for idx, args in enumerate(date_args, 1):
            date_key, model_info = _train_single_date(*args)
            model_state[str(date_key.date())] = model_info
            if verbose:
                print(
                    f"  Completed {date_key.date()} | quotes={model_info['quote_count']} "
                    f"| hidden_dim={model_info['hidden_dim']} "
                    f"| num_lattices={model_info['num_lattices']} "
                    f"| params={model_info['param_estimate']} "
                    f"| best_loss={model_info['best_loss']:.6f}"
                )

    if cache_path:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(model_state, f)
        if verbose:
            print(f"  Saved per-day state to {cache_path}")

    # Optional PCA projection: if surfaces already materialised, build basis and store coeffs
    try:
        surfaces_path = Path('.') / 'data' / 'unified' / 'surfaces' / 'L.pkl'
        models_dir = cache_path.parent if cache_path else Path('.') / 'data' / 'unified' / 'models'
        if surfaces_path.exists():
            from . import pca as pca_tools
            pca_out = models_dir / 'L_pca.npz'
            coeffs_out = models_dir / 'L_pca_coeffs.pkl'
            if not pca_out.exists():
                if verbose:
                    print('  Building PCA basis from existing surfaces (this may take a moment)')
                pca_tools.build_basis_from_surfaces(surfaces_path, n_components=6, out_path=pca_out)
            # project coeffs and train shared predictor
            predictor_path = pca_tools.train_coeff_predictor_if_possible(surfaces_path, pca_out, quotes_dict, models_dir, verbose=verbose)
            if predictor_path is not None and predictor_path.exists():
                if verbose:
                    print(f'  Trained PCA coefficient predictor at {predictor_path}')
            # attach coeffs (if present) so downstream code can inspect
            if coeffs_out.exists():
                with open(coeffs_out, 'rb') as f:
                    pca_payload = pickle.load(f)
                model_state['_pca_coeffs'] = pca_payload
                if verbose:
                    print('  Attached PCA coefficients to returned model_state as _pca_coeffs')
    except Exception:
        if verbose:
            print('  PCA basis construction skipped due to error or missing surfaces')

    return model_state

def load(cache_path):
    """Load trained DLN from disk."""
    with open(cache_path, 'rb') as f:
        model_state = pickle.load(f)
    return model_state


def eval_grid(model_state, date, n_moneyness=12, n_maturity=11):
    """Evaluate the per-date model on a regular normalized price grid and invert to IV."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = _get_model(model_state, date, device)

    m_grid = LOG_MONEYNESS_GRID[:n_moneyness]
    T_days_grid = MATURITY_DAYS_GRID[:n_maturity]
    T_years_grid = MATURITY_YEARS_GRID[:n_maturity]
    
    M, T_days = np.meshgrid(m_grid, T_days_grid, indexing='ij')
    _, T_years = np.meshgrid(m_grid, T_years_grid, indexing='ij')
    x = np.stack([M.ravel(), T_days.ravel()], axis=-1).astype(np.float32)

    with torch.no_grad():
        c_norm = model(torch.from_numpy(x).to(device)).cpu().numpy().astype(np.float64).ravel()

    iv = _invert_price_to_iv(c_norm, M.ravel(), T_years.ravel())
    return iv.reshape(n_moneyness, n_maturity)


def eval_at_points(model_state, date, df):
    """Evaluate the per-date model and return implied vol predictions."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = _get_model(model_state, date, device)

    x = df[['log_moneyness', 'maturity_days']].values.astype(np.float32)
    with torch.no_grad():
        c_norm = model(torch.from_numpy(x).to(device)).cpu().numpy().astype(np.float64).ravel()

    m = df['log_moneyness'].values.astype(np.float64)
    T = df['maturity_days'].values.astype(np.float64) / 365.0
    return _invert_price_to_iv(c_norm, m, T)


def eval_price_at_points(model_state, date, df):
    """Evaluate model at points and return call prices."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = _get_model(model_state, date, device)

    x = df[['log_moneyness', 'maturity_days']].values.astype(np.float32)
    with torch.no_grad():
        c_norm = model(torch.from_numpy(x).to(device)).cpu().numpy().astype(np.float64).ravel()
    
    return c_norm * df['discount'].values.astype(np.float64) * df['fwd_price'].values.astype(np.float64)
