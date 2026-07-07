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

from sequence_models import (
    LongConvForecaster,
    TransformerForecaster,
    LSTMForecaster,
    GRUForecaster,
    TCNForecaster
)
from return_utils import compute_param_changes
from param_evolution import repair_predicted_params, FIXED_TENORS_DAYS, ARModel
from ssvi_pipeline import essvi_total_variance, essvi_interpolate
from scipy.stats import norm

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
    dates_list = df.index
    data_values = df.values
    N, D = data_values.shape
    
    seq_len = 60
    horizons = [1, 2, 3]
    models_dir = os.path.join(BASE_DIR, "data", "unified", "models")
    split_idx = int(N * 0.8)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running leak-free evaluation for all returns-space models on: {device}")
    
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

    # Track final metrics for writing back to CSV/MD
    final_comp_results = []
    final_hr_results = []

    # Map model names to classes and weights names
    dl_models_meta = {
        "Transformer (Returns)": {"class": TransformerForecaster, "weights": "transformer_return_essvi_h{h}.pth", "kwargs": {}},
        "LongConv (Returns)": {"class": LongConvForecaster, "weights": "longconv_return_essvi_h{h}.pth", "kwargs": {}},
        "LSTM (Returns)": {"class": LSTMForecaster, "weights": "lstm_return_essvi_h{h}.pth", "kwargs": {}},
        "GRU (Returns)": {"class": GRUForecaster, "weights": "gru_return_essvi_h{h}.pth", "kwargs": {}},
        "TCN (Returns)": {"class": TCNForecaster, "weights": "tcn_return_essvi_h{h}.pth", "kwargs": {}}
    }

    for h in horizons:
        print(f"\n==================================================")
        print(f" HORIZON h = {h}")
        print(f"==================================================")
        
        changes_1d = compute_param_changes(data_values, h=1)
        targets_hd = compute_param_changes(data_values, h=h)
        valid_seq_len = len(data_values) - split_idx - seq_len - 2

        # ----------------------------------------------------
        # 1. EVALUATE DEEP LEARNING DIRECT MODELS
        # ----------------------------------------------------
        norm_path_d = os.path.join(models_dir, f"norm_params_return_h{h}.npz")
        norm_d = np.load(norm_path_d)
        mean_in_d = norm_d["mean_in"]
        std_in_d = norm_d["std_in"]
        mean_out_d = norm_d["mean_out"]
        std_out_d = norm_d["std_out"]
        
        changes_1d_norm_d = (changes_1d - mean_in_d) / (std_in_d + 1e-8)
        targets_hd_norm_d = (targets_hd - mean_out_d) / (std_out_d + 1e-8)
        
        # Clean, leak-free test dataset
        test_dataset_d = ParamReturnDataset(
            changes_1d_norm_d[split_idx - 1 :], 
            targets_hd_norm_d[split_idx - 1 :], 
            seq_len=seq_len
        )
        test_loader_d = DataLoader(test_dataset_d, batch_size=32, shuffle=False)

        for model_name, meta in dl_models_meta.items():
            print(f"Evaluating {model_name}...")
            
            # Instantiate model
            if model_name == "LongConv (Returns)":
                cfg_path_d = os.path.join(models_dir, f"tuned_longconv_config_h{h}.npz")
                cfg_d = np.load(cfg_path_d)
                model = LongConvForecaster(
                    num_params=21,
                    hidden_channels=int(cfg_d["hidden_channels"]),
                    kernel_size=int(cfg_d["kernel_size"]),
                    num_layers=int(cfg_d["num_layers"]),
                    dropout=float(cfg_d["dropout"])
                ).to(device)
            else:
                model = meta["class"](num_params=21, **meta["kwargs"]).to(device)
                
            weights_path = os.path.join(models_dir, meta["weights"].format(h=h))
            model.load_state_dict(torch.load(weights_path, map_location=device))
            model.eval()

            predicted_changes = np.zeros((valid_seq_len, 21))
            with torch.no_grad():
                for idx, (X_batch, _) in enumerate(test_loader_d):
                    X_batch = X_batch.to(device)
                    pred_norm = model(X_batch)
                    pred_raw = pred_norm.cpu().numpy() * (std_out_d + 1e-8) + mean_out_d
                    start_idx = idx * 32
                    if start_idx >= valid_seq_len:
                        break
                    end_idx = min(start_idx + 32, valid_seq_len)
                    predicted_changes[start_idx:end_idx] = pred_raw[:end_idx-start_idx]

            grid_hits = 0
            grid_total = 0
            all_sq_errs = []
            all_abs_errs = []
            
            for idx in range(valid_seq_len):
                base_idx = split_idx + seq_len + idx - 1
                base_val = data_values[base_idx]
                
                pred_change = predicted_changes[idx]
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
            print(f"--> {model_name} h={h} Surface RMSE: {rmse:.5f}, MAE: {mae:.5f}, Hit Rate: {hit_rate:.2f}%")
            
            final_comp_results.append({"horizon": h, "model": model_name, "rmse": rmse, "mae": mae})
            final_hr_results.append({"horizon": h, "model": model_name, "total_points": grid_total, "hits": grid_hits, "hit_rate_pct": hit_rate})

        # ----------------------------------------------------
        # 2. EVALUATE HYBRID LONGCONV MODEL
        # ----------------------------------------------------
        print(f"Evaluating Hybrid LongConv (Returns) h = {h}...")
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
        
        cfg_path_h = os.path.join(models_dir, f"tuned_hybrid_longconv_config_h{h}.npz")
        cfg_h = np.load(cfg_path_h)
        model_h = LongConvForecaster(
            num_params=21,
            hidden_channels=int(cfg_h["hidden_channels"]),
            kernel_size=int(cfg_h["kernel_size"]),
            num_layers=int(cfg_h["num_layers"]),
            dropout=float(cfg_h["dropout"])
        ).to(device)
        model_h.load_state_dict(torch.load(os.path.join(models_dir, f"hybrid_longconv_return_essvi_h{h}.pth"), map_location=device))
        model_h.eval()
        
        norm_path_h = os.path.join(models_dir, f"norm_params_hybrid_return_h{h}.npz")
        norm_h = np.load(norm_path_h)
        mean_in_h = norm_h["mean_in"]
        std_in_h = norm_h["std_in"]
        mean_out_h = norm_h["mean_out"]
        std_out_h = norm_h["std_out"]
        
        changes_1d_norm_h = (changes_1d - mean_in_h) / (std_in_h + 1e-8)
        residual_targets_norm_h = (residual_targets - mean_out_h) / (std_out_h + 1e-8)
        
        test_dataset_h = ParamReturnDataset(changes_1d_norm_h[split_idx - 1 :], residual_targets_norm_h[split_idx - 1 :], seq_len=seq_len)
        test_loader_h = DataLoader(test_dataset_h, batch_size=32, shuffle=False)
        
        predicted_residuals = np.zeros((valid_seq_len, 21))
        with torch.no_grad():
            for idx, (X_batch, _) in enumerate(test_loader_h):
                X_batch = X_batch.to(device)
                pred_norm = model_h(X_batch)
                pred_raw = pred_norm.cpu().numpy() * (std_out_h + 1e-8) + mean_out_h
                start_idx = idx * 32
                if start_idx >= valid_seq_len:
                    break
                end_idx = min(start_idx + 32, valid_seq_len)
                predicted_residuals[start_idx:end_idx] = pred_raw[:end_idx-start_idx]
                
        grid_hits_h = 0
        grid_total_h = 0
        all_sq_errs_h = []
        all_abs_errs_h = []
        
        for idx in range(valid_seq_len):
            base_idx = split_idx + seq_len + idx - 1
            base_val = data_values[base_idx]
            
            base_f = baseline_forecasts[base_idx]
            pred_res = predicted_residuals[idx]
            pred_hybrid_change = base_f + pred_res
            
            pred_level = np.zeros(21)
            for j in range(7):
                pred_level[3*j] = base_val[3*j] * (1.0 + pred_hybrid_change[3*j])
                pred_level[3*j+1] = base_val[3*j+1] * (1.0 + pred_hybrid_change[3*j+1])
                pred_level[3*j+2] = base_val[3*j+2] + pred_hybrid_change[3*j+2]
                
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
                    all_sq_errs_h.append(err**2)
                    all_abs_errs_h.append(np.abs(err))
                    grid_total_h += 1
                    if np.abs(err) < spread_iv:
                        grid_hits_h += 1
                        
        rmse_h = np.sqrt(np.mean(all_sq_errs_h))
        mae_h = np.mean(all_abs_errs_h)
        hit_rate_h = (grid_hits_h / grid_total_h * 100) if grid_total_h > 0 else 0.0
        print(f"--> Hybrid LongConv h={h} Surface RMSE: {rmse_h:.5f}, MAE: {mae_h:.5f}, Hit Rate: {hit_rate_h:.2f}%")
        
        final_comp_results.append({"horizon": h, "model": "Hybrid LongConv (Returns)", "rmse": rmse_h, "mae": mae_h})
        final_hr_results.append({"horizon": h, "model": "Hybrid LongConv (Returns)", "total_points": grid_total_h, "hits": grid_hits_h, "hit_rate_pct": hit_rate_h})

    # Update CSV and Markdown files
    update_all_results_files(final_comp_results, final_hr_results)

def update_all_results_files(comp_results, hr_results):
    res_dir = os.path.join(BASE_DIR, "data", "unified", "results")
    
    # 1. Multi Horizon Comparison
    comp_md_path = os.path.join(res_dir, "return_multi_horizon_comparison.md")
    comp_csv_path = os.path.join(res_dir, "return_multi_horizon_comparison.csv")
    
    df_comp = pd.read_csv(comp_csv_path)
    for row in comp_results:
        h = row["horizon"]
        model_name = row["model"]
        df_comp.loc[(df_comp["model"] == model_name) & (df_comp["horizon"] == h), "rmse"] = row["rmse"]
        df_comp.loc[(df_comp["model"] == model_name) & (df_comp["horizon"] == h), "mae"] = row["mae"]
    df_comp.to_csv(comp_csv_path, index=False)
    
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
    
    df_hr = pd.read_csv(hr_csv_path)
    for row in hr_results:
        h = row["horizon"]
        model_name = row["model"]
        df_hr.loc[(df_hr["model"] == model_name) & (df_hr["horizon"] == h), "total_points"] = row["total_points"]
        df_hr.loc[(df_hr["model"] == model_name) & (df_hr["horizon"] == h), "hits"] = row["hits"]
        df_hr.loc[(df_hr["model"] == model_name) & (df_hr["horizon"] == h), "hit_rate_pct"] = row["hit_rate_pct"]
    df_hr.to_csv(hr_csv_path, index=False)
    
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
            
    print("All comparison files updated successfully!")

if __name__ == "__main__":
    main()
