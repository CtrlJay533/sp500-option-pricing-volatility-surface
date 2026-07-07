import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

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
    dates_list = df.index
    data_values = df.values
    N, D = data_values.shape
    
    seq_len = 60
    horizons = [1, 2, 3]
    models_dir = os.path.join(BASE_DIR, "data", "unified", "models")
    split_idx = int(N * 0.8)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating Hybrid LongConv on: {device}")
    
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

    new_results = {}

    for h in horizons:
        print(f"\n==================================================")
        print(f" EVALUATING HYBRID LONGCONV HORIZON h = {h}")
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
                    
        residual_targets = targets_hd - baseline_forecasts
        
        # Load winning configuration
        cfg_path = os.path.join(models_dir, f"tuned_hybrid_longconv_config_h{h}.npz")
        cfg = np.load(cfg_path)
        
        model = LongConvForecaster(
            num_params=21,
            hidden_channels=int(cfg["hidden_channels"]),
            kernel_size=int(cfg["kernel_size"]),
            num_layers=int(cfg["num_layers"]),
            dropout=float(cfg["dropout"])
        ).to(device)
        
        weights_name = f"hybrid_longconv_return_essvi_h{h}.pth"
        model.load_state_dict(torch.load(os.path.join(models_dir, weights_name), map_location=device))
        model.eval()
        
        # Load normalization params
        norm_path = os.path.join(models_dir, f"norm_params_hybrid_return_h{h}.npz")
        norm_data = np.load(norm_path)
        mean_in = norm_data["mean_in"]
        std_in = norm_data["std_in"]
        mean_out = norm_data["mean_out"]
        std_out = norm_data["std_out"]
        
        changes_1d_norm = (changes_1d - mean_in) / (std_in + 1e-8)
        residual_targets_norm = (residual_targets - mean_out) / (std_out + 1e-8)
        
        # Correctly aligned test dataset
        test_dataset = ParamReturnDataset(
            changes_1d_norm[split_idx :], 
            residual_targets_norm[split_idx - 1 :], 
            seq_len=seq_len
        )
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        valid_seq_len = len(data_values) - split_idx - seq_len - 2
        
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
        
        grid_hits = 0
        grid_total = 0
        
        # Track surface level RMSE/MAE
        all_sq_errs = []
        all_abs_errs = []
        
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
                    
                    err = sig_pred - sig_act
                    all_sq_errs.append(err**2)
                    all_abs_errs.append(np.abs(err))
                    
                    grid_total += 1
                    if np.abs(err) < spread_iv:
                        grid_hits += 1
                        
        hit_rate = (grid_hits / grid_total * 100) if grid_total > 0 else 0.0
        rmse = np.sqrt(np.mean(all_sq_errs))
        mae = np.mean(all_abs_errs)
        
        print(f"--> Horizon h={h} Surface RMSE: {rmse:.5f}, MAE: {mae:.5f}")
        print(f"--> Horizon h={h} Grid IV Hit Rate: {hit_rate:.2f}%")
        
        new_results[h] = {
            "rmse": rmse,
            "mae": mae,
            "hit_rate": hit_rate,
            "hits": grid_hits,
            "total": grid_total
        }

    # Update results in files
    print("\nUpdating return_multi_horizon_comparison.md...")
    update_comparison_files(new_results)

def update_comparison_files(results):
    res_dir = os.path.join(BASE_DIR, "data", "unified", "results")
    
    # 1. Multi Horizon Comparison
    comp_md_path = os.path.join(res_dir, "return_multi_horizon_comparison.md")
    comp_csv_path = os.path.join(res_dir, "return_multi_horizon_comparison.csv")
    
    # Read CSV
    df_comp = pd.read_csv(comp_csv_path)
    # Update values for Hybrid LongConv (Returns)
    for h in [1, 2, 3]:
        df_comp.loc[(df_comp["model"] == "Hybrid LongConv (Returns)") & (df_comp["horizon"] == h), "rmse"] = results[h]["rmse"]
        df_comp.loc[(df_comp["model"] == "Hybrid LongConv (Returns)") & (df_comp["horizon"] == h), "mae"] = results[h]["mae"]
    df_comp.to_csv(comp_csv_path, index=False)
    
    # Recreate comp MD
    with open(comp_md_path, "w") as fh:
        fh.write("# Multi-Horizon Surface IV Forecast Comparison (Return Transformation)\n\n")
        fh.write("This document compares the forecasting accuracy (RMSE and MAE) in decimal implied volatility units for eSSVI models trained on the returns space across horizons $h \\in \\{1, 2, 3\\}$.\n\n")
        for h in [1, 2, 3]:
            fh.write(f"## Horizon h = {h} Day(s) Ahead\n\n")
            fh.write("| Model | RMSE | MAE |\n")
            fh.write("|-------|------|-----|\n")
            sub_df = df_comp[df_comp["horizon"] == h]
            for _, row in sub_df.iterrows():
                fh.write(f"| **{row['model']}** | {row['rmse']:.5f} | {row['mae']:.5f} |\n")
            fh.write("\n")

    # 2. Hit Rates Comparison
    hr_md_path = os.path.join(res_dir, "return_bid_ask_spread_hit_rates.md")
    hr_csv_path = os.path.join(res_dir, "return_bid_ask_spread_hit_rates.csv")
    
    # Read CSV
    df_hr = pd.read_csv(hr_csv_path)
    # Update values
    for h in [1, 2, 3]:
        df_hr.loc[(df_hr["model"] == "Hybrid LongConv (Returns)") & (df_hr["horizon"] == h), "total_points"] = results[h]["total"]
        df_hr.loc[(df_hr["model"] == "Hybrid LongConv (Returns)") & (df_hr["horizon"] == h), "hits"] = results[h]["hits"]
        df_hr.loc[(df_hr["model"] == "Hybrid LongConv (Returns)") & (df_hr["horizon"] == h), "hit_rate_pct"] = results[h]["hit_rate"]
    df_hr.to_csv(hr_csv_path, index=False)
    
    # Recreate hr MD
    with open(hr_md_path, "w") as fh:
        fh.write("# Option Bid-Ask Spread Hit Rates (Return Transformation)\n\n")
        fh.write("This document compares option bid-ask spread hit rates (Grid IV-Space Check) across horizons $h \\in \\{1, 2, 3\\}$ under the return transformation framework.\n\n")
        for h in [1, 2, 3]:
            fh.write(f"## Horizon h = {h} Day(s) Ahead\n\n")
            fh.write("| Model | Total Grid Points | Inside Spread | Hit Rate (%) |\n")
            fh.write("|-------|-------------------|---------------|--------------|\n")
            sub_df = df_hr[df_hr["horizon"] == h]
            for _, row in sub_df.iterrows():
                fh.write(f"| **{row['model']}** | {int(row['total_points']):,} | {int(row['hits']):,} | **{row['hit_rate_pct']:.2f}%** |\n")
            fh.write("\n")
            
    print("Files successfully updated!")

if __name__ == "__main__":
    main()
