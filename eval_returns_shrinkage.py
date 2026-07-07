import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from scipy.stats import norm

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"
sys.path.append(os.path.join(BASE_DIR, "code_files"))
sys.path.append(os.path.join(BASE_DIR, "code_files", "pipeline_A_lattice"))
sys.path.append(os.path.join(BASE_DIR, "code_files", "shared"))

# Jas's folder
JAS_BASE_DIR = "/Users/jayadityashah/Library/CloudStorage/GoogleDrive-202301254@dau.ac.in/.shortcut-targets-by-id/1ED8wNc7YoXVtfiJWLOH1Emr9uZO6eWVr/Option price simulation/Jas"
JAS_CODE_DIR = os.path.join(JAS_BASE_DIR, "SSVI_Code/Code_files_separately")
sys.path.append(JAS_CODE_DIR)

from sequence_models import LongConvForecaster
from return_utils import compute_param_changes
from param_evolution import repair_predicted_params, FIXED_TENORS_DAYS
from ssvi_pipeline import essvi_total_variance, essvi_interpolate

class ParamReturnDataset(Dataset):
    def __init__(self, changes_1d_norm, targets_hd_norm, seq_len=60):
        self.changes_1d = torch.tensor(changes_1d_norm, dtype=torch.float32)
        self.targets_hd = torch.tensor(targets_hd_norm, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.targets_hd) - self.seq_len

    def __getitem__(self, idx):
        X = self.changes_1d[idx : idx + self.seq_len]
        y = self.targets_hd[idx + self.seq_len]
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
    data_values = df.values
    N, D = data_values.shape
    
    seq_len = 60
    h = 3 # Let's test at horizon 3 where we want to beat Persistence
    models_dir = os.path.join(BASE_DIR, "data", "unified", "models")
    split_idx = int(N * 0.8)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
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

    print("Evaluating Direct LongConv (Returns) at h=3 with shrinkage...")
    changes_1d = compute_param_changes(data_values, h=1)
    targets_hd = compute_param_changes(data_values, h=h)
    valid_seq_len = len(data_values) - split_idx - seq_len - 2

    # Load direct model
    cfg_path_d = os.path.join(models_dir, f"tuned_longconv_config_h{h}.npz")
    cfg_d = np.load(cfg_path_d)
    model_d = LongConvForecaster(
        num_params=21,
        hidden_channels=int(cfg_d["hidden_channels"]),
        kernel_size=int(cfg_d["kernel_size"]),
        num_layers=int(cfg_d["num_layers"]),
        dropout=float(cfg_d["dropout"])
    ).to(device)
    model_d.load_state_dict(torch.load(os.path.join(models_dir, f"longconv_return_essvi_h{h}.pth"), map_location=device))
    model_d.eval()
    
    norm_path_d = os.path.join(models_dir, f"norm_params_return_h{h}.npz")
    norm_d = np.load(norm_path_d)
    mean_in_d = norm_d["mean_in"]
    std_in_d = norm_d["std_in"]
    mean_out_d = norm_d["mean_out"]
    std_out_d = norm_d["std_out"]
    
    changes_1d_norm_d = (changes_1d - mean_in_d) / (std_in_d + 1e-8)
    targets_hd_norm_d = (targets_hd - mean_out_d) / (std_out_d + 1e-8)
    
    test_dataset_d = ParamReturnDataset(changes_1d_norm_d[split_idx - 1 :], targets_hd_norm_d[split_idx - 1 :], seq_len=seq_len)
    test_loader_d = DataLoader(test_dataset_d, batch_size=32, shuffle=False)
    
    predicted_changes = np.zeros((valid_seq_len, 21))
    with torch.no_grad():
        for idx, (X_batch, _) in enumerate(test_loader_d):
            X_batch = X_batch.to(device)
            pred_norm = model_d(X_batch)
            pred_raw = pred_norm.cpu().numpy() * (std_out_d + 1e-8) + mean_out_d
            start_idx = idx * 32
            if start_idx >= valid_seq_len:
                break
            end_idx = min(start_idx + 32, valid_seq_len)
            predicted_changes[start_idx:end_idx] = pred_raw[:end_idx-start_idx]

    # Test different shrinkage levels
    shrinkage_factors = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    
    print("\n| Shrinkage (lambda) | Surface RMSE | Surface MAE | Grid Hit Rate (%) |")
    print("|---------------------|--------------|-------------|-------------------|")
    
    for lmbda in shrinkage_factors:
        grid_hits = 0
        grid_total = 0
        all_sq_errs = []
        all_abs_errs = []
        
        for idx in range(valid_seq_len):
            base_idx = split_idx + seq_len + idx - 1
            base_val = data_values[base_idx]
            
            # Apply shrinkage to prediction
            pred_change = lmbda * predicted_changes[idx]
            
            pred_level = np.zeros(21)
            for j in range(7):
                pred_level[3*j] = base_val[3*j] * (1.0 + pred_change[3*j])
                pred_level[3*j+1] = base_val[3*j+1] * (1.0 + pred_change[3*j+1])
                pred_level[3*j+2] = base_val[3*j+2] + pred_change[3*j+2]
                
            theta_rep, psi_rep, rho_rep, _ = repair_predicted_params(
                [pred_level[3*j] for j in range(7)],
                [pred_level[3*j+1] for j in range(7)],
                [pred_level[3*j+2] for j in range(7)]
            )
            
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
                    
                    err = sig_pred - sig_act
                    all_sq_errs.append(err**2)
                    all_abs_errs.append(np.abs(err))
                    grid_total += 1
                    if np.abs(err) < spread_iv:
                        grid_hits += 1
                        
        rmse = np.sqrt(np.mean(all_sq_errs))
        mae = np.mean(all_abs_errs)
        hit_rate = (grid_hits / grid_total * 100) if grid_total > 0 else 0.0
        
        print(f"| {lmbda:<19.1f} | {rmse:<12.5f} | {mae:<11.5f} | {hit_rate:.2f}% |")

if __name__ == "__main__":
    main()
