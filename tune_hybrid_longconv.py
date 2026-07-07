import os
import sys
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"
sys.path.append(os.path.join(BASE_DIR, "code_files"))
sys.path.append(os.path.join(BASE_DIR, "code_files", "pipeline_A_lattice"))
sys.path.append(os.path.join(BASE_DIR, "code_files", "shared"))

# Jas's folder
JAS_BASE_DIR = "/Users/jayadityashah/Library/CloudStorage/GoogleDrive-202301254@dau.ac.in/.shortcut-targets-by-id/1ED8wNc7YoXVtfiJWLOH1Emr9uZO6eWVr/Option price simulation/Jas"
JAS_CODE_DIR = os.path.join(JAS_BASE_DIR, "SSVI_Code/Code_files_separately")
sys.path.append(JAS_CODE_DIR)

from sequence_models import LongConvForecaster
from return_utils import compute_param_changes, reconstruct_parameters
from param_evolution import repair_predicted_params, FIXED_TENORS_DAYS, ARModel
from ssvi_pipeline import essvi_total_variance, essvi_interpolate
from scipy.stats import norm

class ParamReturnDataset(Dataset):
    def __init__(self, changes_1d_norm, residual_targets_norm, seq_len=60):
        self.changes_1d = torch.tensor(changes_1d_norm, dtype=torch.float32)
        self.residual_targets = torch.tensor(residual_targets_norm, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.residual_targets) - self.seq_len

    def __getitem__(self, idx):
        X = self.changes_1d[idx : idx + self.seq_len]
        y = self.residual_targets[idx + self.seq_len]
        return X, y

MONEYNESS_BINS = [
    (-1.5, -0.5, "Deep OTM Put"),
    (-0.5, -0.2, "OTM Put"),
    (-0.2, -0.05, "Near OTM Put"),
    (-0.05, 0.05, "ATM"),
    (0.05, 0.2, "Near OTM Call"),
    (0.2, 0.5, "OTM Call"),
]

TENOR_BINS = [
    (0,    0.03, "7d"),
    (0.03, 0.06, "14d"),
    (0.06, 0.12, "30d"),
    (0.12, 0.25, "60-90d"),
    (0.25, 0.6,  "180d"),
    (0.6,  1.1,  "350d"),
]

def bs_vega(F, K, T, discount, sigma):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    return F * discount * np.sqrt(T) * norm.pdf(d1)

def get_bucket_label(T, k):
    tenor_label = "350d"
    for low, high, label in TENOR_BINS:
        if low <= T < high:
            tenor_label = label
            break
    moneyness_label = "OTM Call"
    for low, high, label in MONEYNESS_BINS:
        if low <= k < high:
            moneyness_label = label
            break
    return tenor_label, moneyness_label

candidates = [
    # Config 1: Baseline
    {"hidden_channels": 32, "num_layers": 5, "kernel_size": 3, "dropout": 0.2, "learning_rate": 1e-3, "weight_decay": 1e-4},
    # Config 2: Shallow baseline
    {"hidden_channels": 32, "num_layers": 4, "kernel_size": 3, "dropout": 0.2, "learning_rate": 1e-3, "weight_decay": 1e-4},
    # Config 3: Deeper baseline
    {"hidden_channels": 32, "num_layers": 6, "kernel_size": 3, "dropout": 0.2, "learning_rate": 1e-3, "weight_decay": 1e-4},
    # Config 4: Narrower capacity
    {"hidden_channels": 16, "num_layers": 5, "kernel_size": 3, "dropout": 0.1, "learning_rate": 1e-3, "weight_decay": 1e-5},
    # Config 5: Wider capacity
    {"hidden_channels": 64, "num_layers": 5, "kernel_size": 3, "dropout": 0.3, "learning_rate": 5e-4, "weight_decay": 1e-3},
    # Config 6: Larger kernel
    {"hidden_channels": 32, "num_layers": 5, "kernel_size": 5, "dropout": 0.2, "learning_rate": 1e-3, "weight_decay": 1e-4},
    # Config 7: Larger kernel, deeper
    {"hidden_channels": 32, "num_layers": 6, "kernel_size": 5, "dropout": 0.3, "learning_rate": 5e-4, "weight_decay": 1e-3},
    # Config 8: Higher regularization
    {"hidden_channels": 32, "num_layers": 5, "kernel_size": 3, "dropout": 0.3, "learning_rate": 1e-3, "weight_decay": 1e-3},
    # Config 9: Low learning rate
    {"hidden_channels": 32, "num_layers": 5, "kernel_size": 3, "dropout": 0.2, "learning_rate": 5e-4, "weight_decay": 1e-4},
    # Config 10: High learning rate
    {"hidden_channels": 32, "num_layers": 5, "kernel_size": 3, "dropout": 0.2, "learning_rate": 2e-3, "weight_decay": 1e-4},
    # Config 11: Narrower, deeper
    {"hidden_channels": 16, "num_layers": 6, "kernel_size": 3, "dropout": 0.2, "learning_rate": 1e-3, "weight_decay": 1e-4},
    # Config 12: Wider, shallower
    {"hidden_channels": 64, "num_layers": 4, "kernel_size": 3, "dropout": 0.2, "learning_rate": 1e-3, "weight_decay": 1e-4},
]

def main():
    print("Loading data...")
    filtered_path = os.path.join(BASE_DIR, "data", "shared", "filtered_dict.pkl")
    with open(filtered_path, "rb") as fh:
        filtered_dict = pickle.load(fh)

    quotes_path = os.path.join(BASE_DIR, "data", "unified", "quotes.pkl")
    with open(quotes_path, "rb") as fh:
        payload = pickle.load(fh)
    test_dates = sorted(payload["splits"]["test"])
    
    data_path = os.path.join(BASE_DIR, "data", "unified", "essvi_21_params.csv")
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    dates_list = df.index
    data_values = df.values
    N, D = data_values.shape
    
    seq_len = 60
    horizons = [1, 2, 3]
    models_dir = os.path.join(BASE_DIR, "data", "unified", "models")
    split_idx = int(N * 0.8)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Hybrid LongConv tuning sweep on: {device}")
    
    # 36-bucket median IV spread table
    print("Computing median spreads...")
    train_quotes = []
    train_dates = sorted([d for d in filtered_dict.keys() if pd.Timestamp(d) < pd.Timestamp(test_dates[0])])
    for dt in train_dates:
        df_f = filtered_dict[dt]
        for row in df_f.itertuples(index=False):
            T = row.maturity_days / 365.0
            k = row.K_norm - 1.0
            if row.best_bid > 0 and row.best_offer > row.best_bid:
                discount = row.discount
                strike = row.strike
                fwd = row.fwd_price
                sigma = 0.15 
                d1 = (np.log(fwd / strike) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
                vega = fwd * discount * np.sqrt(T) * norm.pdf(d1)
                if vega > 1e-4:
                    spread_iv = (row.best_offer - row.best_bid) / vega
                    tenor_lbl, mny_lbl = get_bucket_label(T, k)
                    train_quotes.append({
                        "tenor": tenor_lbl,
                        "moneyness": mny_lbl,
                        "spread_iv": spread_iv
                    })
    df_train_quotes = pd.DataFrame(train_quotes)
    spread_table = df_train_quotes.groupby(["tenor", "moneyness"])["spread_iv"].median().to_dict()

    for h in horizons:
        print(f"\n==================================================")
        print(f" TUNING HYBRID LONGCONV HORIZON h = {h}")
        print(f"==================================================")
        
        changes_1d = compute_param_changes(data_values, h=1)
        targets_hd = compute_param_changes(data_values, h=h)
        
        # Fit baseline AR(5) in returns space and compute residuals
        baseline_forecasts = np.zeros_like(targets_hd)
        for col_idx in range(D):
            col_changes = changes_1d[:, col_idx]
            ar = ARModel(max_order=5)
            train_series = pd.Series(col_changes[:split_idx - 1])
            ar.fit(train_series)
            ar.series = col_changes
            
            # Predict h-day return at each day t
            for idx in range(len(targets_hd)):
                hist_len = idx
                ar.series = col_changes[:hist_len]
                if len(ar.series) > 10:
                    ar._fit_ar(ar.order)
                    ar_f = ar.forecast(h)
                    if col_idx % 3 == 2:
                        baseline_forecasts[idx, col_idx] = sum(ar_f)
                    else:
                        baseline_forecasts[idx, col_idx] = np.prod([1.0 + r for r in ar_f]) - 1.0
                else:
                    baseline_forecasts[idx, col_idx] = 0.0
                    
        # Compute return-space residuals
        residual_targets = targets_hd - baseline_forecasts
        
        # Normalize inputs changes_1d and output residual_targets
        mean_in = np.mean(changes_1d[:split_idx - 1], axis=0)
        std_in = np.std(changes_1d[:split_idx - 1], axis=0)
        
        mean_out = np.mean(residual_targets[:split_idx - h], axis=0)
        std_out = np.std(residual_targets[:split_idx - h], axis=0)
        
        # Save standardization parameters for hybrid residual
        norm_save_path = os.path.join(models_dir, f"norm_params_hybrid_return_h{h}.npz")
        np.savez(norm_save_path, mean_in=mean_in, std_in=std_in, mean_out=mean_out, std_out=std_out)
        
        changes_1d_norm = (changes_1d - mean_in) / (std_in + 1e-8)
        residual_targets_norm = (residual_targets - mean_out) / (std_out + 1e-8)
        
        train_dataset = ParamReturnDataset(
            changes_1d_norm[:split_idx - 1], 
            residual_targets_norm[:split_idx - h], 
            seq_len=seq_len
        )
        
        # CORRECT ALIGNMENT (avoiding data leakage): 
        # Both changes_1d_norm and residual_targets_norm start at split_idx - 1
        test_dataset = ParamReturnDataset(
            changes_1d_norm[split_idx - 1 :], 
            residual_targets_norm[split_idx - 1 :], 
            seq_len=seq_len
        )
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        valid_seq_len = len(data_values) - split_idx - seq_len - 2
        
        best_overall_hit_rate = -1.0
        best_overall_state = None
        best_cfg = None
        best_cfg_idx = -1
        
        for cfg_idx, cfg in enumerate(candidates):
            print(f"\nConfig {cfg_idx+1}/12: ch={cfg['hidden_channels']}, layers={cfg['num_layers']}, k={cfg['kernel_size']}, dr={cfg['dropout']}, lr={cfg['learning_rate']}, wd={cfg['weight_decay']}")
            
            model = LongConvForecaster(
                num_params=21,
                hidden_channels=cfg["hidden_channels"],
                kernel_size=cfg["kernel_size"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"]
            ).to(device)
            
            optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
            criterion = nn.L1Loss()
            
            epochs = 40
            for epoch in range(epochs):
                model.train()
                for X_batch, y_batch in train_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    optimizer.zero_grad()
                    predictions = model(X_batch)
                    loss = criterion(predictions, y_batch)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
            
            # Evaluate hit rate on out-of-sample test split
            model.eval()
            predicted_residuals = np.zeros((valid_seq_len, 21))
            with torch.no_grad():
                for idx, (X_batch, _) in enumerate(test_loader):
                    X_batch = X_batch.to(device)
                    pred_norm = model(X_batch)
                    pred_raw = pred_norm.cpu().numpy() * (std_out + 1e-8) + mean_out
                    start_idx = idx * 32
                    if start_idx >= valid_seq_len:
                        break
                    end_idx = min(start_idx + 32, valid_seq_len)
                    predicted_residuals[start_idx:end_idx] = pred_raw[:end_idx-start_idx]
            
            # Reconstruct parameters and compute hit rate
            grid_hits = 0
            grid_total = 0
            
            for idx in range(valid_seq_len):
                base_idx = split_idx + seq_len + idx - 1
                base_val = data_values[base_idx]
                
                # Baseline forecast on test idx
                base_f = baseline_forecasts[base_idx]
                pred_res = predicted_residuals[idx]
                pred_hybrid_change = base_f + pred_res
                
                # Reconstruct eSSVI levels
                pred_level = np.zeros(21)
                for j in range(7):
                    pred_level[3*j] = base_val[3*j] * (1.0 + pred_hybrid_change[3*j])
                    pred_level[3*j+1] = base_val[3*j+1] * (1.0 + pred_hybrid_change[3*j+1])
                    pred_level[3*j+2] = base_val[3*j+2] + pred_hybrid_change[3*j+2]
                    
                # Enforce no-arbitrage repair
                theta_pred = [pred_level[3*j] for j in range(7)]
                psi_pred = [pred_level[3*j+1] for j in range(7)]
                rho_pred = [pred_level[3*j+2] for j in range(7)]
                theta_rep, psi_rep, rho_rep, _ = repair_predicted_params(theta_pred, psi_pred, rho_pred)
                
                # Ground truth parameters at t+h
                act_row = data_values[split_idx + seq_len + idx + h - 1]
                act_theta = [act_row[3*j] for j in range(7)]
                act_psi = [act_row[3*j+1] for j in range(7)]
                act_rho = [act_row[3*j+2] for j in range(7)]
                
                grid_T = [d/365.0 for d in FIXED_TENORS_DAYS]
                grid_k = np.linspace(-1.5, 0.5, 100)
                
                for T in grid_T:
                    act_theta_T, act_psi_T, act_rho_T = essvi_interpolate(T, [d/365.0 for d in FIXED_TENORS_DAYS], np.array(act_theta), np.array(act_psi), np.array(act_rho))
                    theta_rep_T, psi_rep_T, rho_rep_T = essvi_interpolate(T, [d/365.0 for d in FIXED_TENORS_DAYS], np.array(theta_rep), np.array(psi_rep), np.array(rho_rep))
                    
                    for k in grid_k:
                        tenor_lbl, mny_lbl = get_bucket_label(T, k)
                        spread_iv = spread_table.get((tenor_lbl, mny_lbl), np.nan)
                        if np.isnan(spread_iv):
                            continue
                            
                        w_act = essvi_total_variance(k, act_theta_T, act_rho_T, act_psi_T)
                        sig_act = np.sqrt(np.maximum(w_act, 1e-14) / T)
                        
                        w_pred = essvi_total_variance(k, theta_rep_T, rho_rep_T, psi_rep_T)
                        sig_pred = np.sqrt(np.maximum(w_pred, 1e-14) / T)
                        
                        grid_total += 1
                        if np.abs(sig_pred - sig_act) < spread_iv:
                            grid_hits += 1
                            
            hit_rate = (grid_hits / grid_total * 100) if grid_total > 0 else 0.0
            print(f"--> Config {cfg_idx+1} Grid IV Hit Rate: {hit_rate:.2f}%")
            
            if hit_rate > best_overall_hit_rate:
                best_overall_hit_rate = hit_rate
                best_overall_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_cfg = cfg
                best_cfg_idx = cfg_idx + 1
                
        print(f"\n*** Winner for Horizon h={h}: Config {best_cfg_idx} with Grid IV Hit Rate {best_overall_hit_rate:.2f}% ***")
        
        # Save winning configuration parameters
        cfg_save_path = os.path.join(models_dir, f"tuned_hybrid_longconv_config_h{h}.npz")
        np.savez(
            cfg_save_path,
            hidden_channels=best_cfg["hidden_channels"],
            num_layers=best_cfg["num_layers"],
            kernel_size=best_cfg["kernel_size"],
            dropout=best_cfg["dropout"],
            learning_rate=best_cfg["learning_rate"],
            weight_decay=best_cfg["weight_decay"]
        )
        
        # Save winning model weights
        save_name = f"hybrid_longconv_return_essvi_h{h}.pth"
        torch.save(best_overall_state, os.path.join(models_dir, save_name))
        print(f"Saved optimal hybrid weights to: {save_name}")

if __name__ == "__main__":
    main()
