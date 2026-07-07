import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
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

def compute_log_param_changes(data, h=1):
    N, D = data.shape
    changes = np.zeros((N - h, D))
    for j in range(7):
        # theta (col 3j) and psi (col 3j+1) - log returns
        changes[:, 3*j] = np.log(np.maximum(data[h:, 3*j], 1e-8) / np.maximum(data[:-h, 3*j], 1e-8))
        changes[:, 3*j + 1] = np.log(np.maximum(data[h:, 3*j + 1], 1e-8) / np.maximum(data[:-h, 3*j + 1], 1e-8))
        # rho (col 3j+2) - absolute change
        changes[:, 3*j + 2] = data[h:, 3*j + 2] - data[:-h, 3*j + 2]
    return changes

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
    horizons = [1, 2, 3]
    models_dir = os.path.join(BASE_DIR, "data", "unified", "models")
    split_idx = int(N * 0.8)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Log-Returns Direct LongConv tuning sweep on: {device}")
    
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

    # Define candidates
    candidates = [
        {"hidden_channels": 32, "num_layers": 5, "kernel_size": 3, "dropout": 0.2, "learning_rate": 1e-3, "weight_decay": 1e-4},
        {"hidden_channels": 32, "num_layers": 6, "kernel_size": 5, "dropout": 0.3, "learning_rate": 5e-4, "weight_decay": 1e-3},
        {"hidden_channels": 64, "num_layers": 5, "kernel_size": 3, "dropout": 0.3, "learning_rate": 5e-4, "weight_decay": 1e-3},
        {"hidden_channels": 16, "num_layers": 5, "kernel_size": 3, "dropout": 0.1, "learning_rate": 1e-3, "weight_decay": 1e-5}
    ]

    for h in horizons:
        print(f"\n==================================================")
        print(f" TUNING LOG-RETURNS DIRECT LONGCONV HORIZON h = {h}")
        print(f"==================================================")
        
        changes_1d = compute_log_param_changes(data_values, h=1)
        targets_hd = compute_log_param_changes(data_values, h=h)
        
        mean_in = np.mean(changes_1d[:split_idx - 1], axis=0)
        std_in = np.std(changes_1d[:split_idx - 1], axis=0)
        
        mean_out = np.mean(targets_hd[:split_idx - h], axis=0)
        std_out = np.std(targets_hd[:split_idx - h], axis=0)
        
        changes_1d_norm = (changes_1d - mean_in) / (std_in + 1e-8)
        targets_hd_norm = (targets_hd - mean_out) / (std_out + 1e-8)
        
        train_dataset = ParamReturnDataset(
            changes_1d_norm[:split_idx - 1], 
            targets_hd_norm[:split_idx - h], 
            seq_len=seq_len
        )
        
        test_dataset = ParamReturnDataset(
            changes_1d_norm[split_idx - 1 :], 
            targets_hd_norm[split_idx - 1 :], 
            seq_len=seq_len
        )
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        valid_seq_len = len(data_values) - split_idx - seq_len - 2
        
        best_overall_hit_rate = -1.0
        
        for cfg_idx, cfg in enumerate(candidates):
            model = LongConvForecaster(
                num_params=21,
                hidden_channels=cfg["hidden_channels"],
                kernel_size=cfg["kernel_size"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"]
            ).to(device)
            
            optimizer = optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
            criterion = nn.L1Loss()
            
            epochs = 30
            for epoch in range(epochs):
                model.train()
                for X_batch, y_batch in train_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    optimizer.zero_grad()
                    predictions = model(X_batch)
                    loss = criterion(predictions, y_batch)
                    loss.backward()
                    optimizer.step()
            
            model.eval()
            predicted_changes = np.zeros((valid_seq_len, 21))
            with torch.no_grad():
                for idx, (X_batch, _) in enumerate(test_loader):
                    X_batch = X_batch.to(device)
                    pred_norm = model(X_batch)
                    pred_raw = pred_norm.cpu().numpy() * (std_out + 1e-8) + mean_out
                    start_idx = idx * 32
                    if start_idx >= valid_seq_len:
                        break
                    end_idx = min(start_idx + 32, valid_seq_len)
                    predicted_changes[start_idx:end_idx] = pred_raw[:end_idx-start_idx]
            
            grid_hits = 0
            grid_total = 0
            
            for idx in range(valid_seq_len):
                base_idx = split_idx + seq_len + idx - 1
                base_val = data_values[base_idx]
                
                pred_change = predicted_changes[idx]
                pred_level = np.zeros(21)
                for j in range(7):
                    # log return un-normalization: base_val * exp(pred_change)
                    pred_level[3*j] = base_val[3*j] * np.exp(pred_change[3*j])
                    pred_level[3*j+1] = base_val[3*j+1] * np.exp(pred_change[3*j+1])
                    # rho remains absolute change
                    pred_level[3*j+2] = base_val[3*j+2] + pred_change[3*j+2]
                    
                theta_pred = [pred_level[3*j] for j in range(7)]
                psi_pred = [pred_level[3*j+1] for j in range(7)]
                rho_pred = [pred_level[3*j+2] for j in range(7)]
                theta_rep, psi_rep, rho_rep, _ = repair_predicted_params(theta_pred, psi_pred, rho_pred)
                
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
                        grid_total += 1
                        if np.abs(err) < spread_iv:
                            grid_hits += 1
            
            hit_rate = (grid_hits / grid_total * 100) if grid_total > 0 else 0.0
            print(f"Config {cfg_idx+1}: Hit Rate = {hit_rate:.2f}%")

if __name__ == "__main__":
    main()
