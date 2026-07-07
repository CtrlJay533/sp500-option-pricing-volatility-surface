import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"
sys.path.append(os.path.join(BASE_DIR, "code_files"))
sys.path.append(os.path.join(BASE_DIR, "code_files", "pipeline_A_lattice"))

# Jas's folder
JAS_BASE_DIR = "/Users/jayadityashah/Library/CloudStorage/GoogleDrive-202301254@dau.ac.in/.shortcut-targets-by-id/1ED8wNc7YoXVtfiJWLOH1Emr9uZO6eWVr/Option price simulation/Jas"
JAS_CODE_DIR = os.path.join(JAS_BASE_DIR, "SSVI_Code/Code_files_separately")
sys.path.append(JAS_CODE_DIR)

from sequence_models import ParamSequenceDataset, LongConvForecaster, TransformerForecaster
from param_evolution import EWMAModel, ARModel, NaiveModel, repair_predicted_params, PARAM_NAMES, FIXED_TENORS_DAYS
from garch_forecast import GARCHModel, ARGARCHModel
from ssvi_pipeline import essvi_total_variance, essvi_interpolate

def run_multi_horizon():
    print("Loading option quotes dataset (quotes.pkl)...")
    quotes_path = os.path.join(BASE_DIR, "data", "unified", "quotes.pkl")
    with open(quotes_path, "rb") as fh:
        payload = pickle.load(fh)
    quotes_dict = payload["quotes_dict"]
    splits = payload["splits"]
    test_dates = sorted(splits["test"])

    print("Loading parameters...")
    data_path = os.path.join(BASE_DIR, "data", "unified", "essvi_21_params.csv")
    df_params = pd.read_csv(data_path, index_col=0, parse_dates=True)
    dates_list = df_params.index
    data_values = df_params.values
    N, D = data_values.shape

    models_dir = os.path.join(BASE_DIR, "data", "unified", "models")
    norm_path = os.path.join(models_dir, "norm_params.npz")
    norm_data = np.load(norm_path)
    mean = norm_data['mean']
    std = norm_data['std']
    
    data_normalized = (data_values - mean) / (std + 1e-8)
    split_idx = int(len(data_normalized) * 0.8)
    test_data = data_normalized[split_idx:]
    
    seq_len = 60
    test_dataset = ParamSequenceDataset(test_data, seq_len=seq_len)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize DL Models for each horizon (Direct Multi-step)
    dl_models = {
        "Transformer": {},
        "LongConv": {}
    }
    
    # h=1 models
    trans_h1 = TransformerForecaster(num_params=21).to(device)
    if os.path.exists(os.path.join(models_dir, "transformer_essvi.pth")):
        trans_h1.load_state_dict(torch.load(os.path.join(models_dir, "transformer_essvi.pth"), map_location=device))
        trans_h1.eval()
        dl_models["Transformer"][1] = trans_h1
        
    lconv_h1 = LongConvForecaster(num_params=21, hidden_channels=32, kernel_size=3, num_layers=5, dropout=0.2).to(device)
    if os.path.exists(os.path.join(models_dir, "longconv_essvi.pth")):
        lconv_h1.load_state_dict(torch.load(os.path.join(models_dir, "longconv_essvi.pth"), map_location=device))
        lconv_h1.eval()
        dl_models["LongConv"][1] = lconv_h1
        
    # h=2 models (Direct)
    trans_h2 = TransformerForecaster(num_params=21).to(device)
    if os.path.exists(os.path.join(models_dir, "transformer_essvi_h2.pth")):
        trans_h2.load_state_dict(torch.load(os.path.join(models_dir, "transformer_essvi_h2.pth"), map_location=device))
        trans_h2.eval()
        dl_models["Transformer"][2] = trans_h2
        
    lconv_h2 = LongConvForecaster(num_params=21, hidden_channels=32, kernel_size=3, num_layers=5, dropout=0.2).to(device)
    if os.path.exists(os.path.join(models_dir, "longconv_essvi_h2.pth")):
        lconv_h2.load_state_dict(torch.load(os.path.join(models_dir, "longconv_essvi_h2.pth"), map_location=device))
        lconv_h2.eval()
        dl_models["LongConv"][2] = lconv_h2
        
    # h=3 models (Direct)
    trans_h3 = TransformerForecaster(num_params=21).to(device)
    if os.path.exists(os.path.join(models_dir, "transformer_essvi_h3.pth")):
        trans_h3.load_state_dict(torch.load(os.path.join(models_dir, "transformer_essvi_h3.pth"), map_location=device))
        trans_h3.eval()
        dl_models["Transformer"][3] = trans_h3
        
    lconv_h3 = LongConvForecaster(num_params=21, hidden_channels=32, kernel_size=3, num_layers=5, dropout=0.2).to(device)
    if os.path.exists(os.path.join(models_dir, "longconv_essvi_h3.pth")):
        lconv_h3.load_state_dict(torch.load(os.path.join(models_dir, "longconv_essvi_h3.pth"), map_location=device))
        lconv_h3.eval()
        dl_models["LongConv"][3] = lconv_h3

    N_seq = len(test_dataset)
    valid_seq_len = N_seq - 2
    
    print(f"Test sequence length for evaluation: {valid_seq_len}")
    
    horizons = [1, 2, 3]
    model_names = ["Persistence", "EWMA", "AR(p)", "GARCH(1,1)", "AR-GARCH", "Transformer", "LongConv"]
    
    preds = {m: {h: np.zeros((valid_seq_len, 21)) for h in horizons} for m in model_names}
    
    # 1. Deep Learning Direct forecasts
    print("Computing direct forecasts for DL models...")
    for idx in range(valid_seq_len):
        X, _ = test_dataset[idx] # (seq_len, 21) normalized
        X_batch = X.unsqueeze(0).to(device)
        
        # Transformer
        for h in horizons:
            if h in dl_models["Transformer"]:
                model = dl_models["Transformer"][h]
                with torch.no_grad():
                    y_pred_norm = model(X_batch)[0].cpu().numpy()
                    preds["Transformer"][h][idx] = y_pred_norm * (std + 1e-8) + mean
                    
        # LongConv
        for h in horizons:
            if h in dl_models["LongConv"]:
                model = dl_models["LongConv"][h]
                with torch.no_grad():
                    y_pred_norm = model(X_batch)[0].cpu().numpy()
                    preds["LongConv"][h][idx] = y_pred_norm * (std + 1e-8) + mean

    # 2. Persistence forecasts (Tomorrow's forecast is today's, so flat for all h)
    for idx in range(valid_seq_len):
        val_today = data_values[split_idx + seq_len + idx - 1]
        for h in horizons:
            preds["Persistence"][h][idx] = val_today

    # 3. Statistical forecasts
    print("Fitting and forecasting statistical models...")
    for col_idx in range(D):
        col_series = data_values[:, col_idx]
        train_series = pd.Series(col_series[:split_idx + 60])
        
        ewma = EWMAModel()
        ewma.fit(train_series)
        ewma.optimize_alpha(min_history=split_idx)
        ewma.series = col_series
        
        ar = ARModel(max_order=5)
        ar.fit(train_series)
        ar.series = col_series

        garch = GARCHModel()
        garch.fit(train_series)
        garch.series = col_series

        argarch = ARGARCHModel(max_ar_order=5)
        argarch.fit(train_series)
        argarch.series = col_series

        for idx in range(valid_seq_len):
            hist_len = split_idx + seq_len + idx
            
            ewma.series = col_series[:hist_len]
            ewma_f = ewma.forecast(3)
            
            ar.series = col_series[:hist_len]
            ar._fit_ar(ar.order)
            ar_f = ar.forecast(3)
            
            garch.series = col_series[:hist_len]
            garch_f = garch.forecast(3)
            
            argarch.series = col_series[:hist_len]
            argarch.n = len(argarch.series)
            argarch._fit_ar_stage()
            argarch_f = argarch.forecast(3)
            
            for h_idx, h in enumerate(horizons):
                preds["EWMA"][h][idx, col_idx] = ewma_f[h_idx]
                preds["AR(p)"][h][idx, col_idx] = ar_f[h_idx]
                preds["GARCH(1,1)"][h][idx, col_idx] = garch_f[h_idx]
                preds["AR-GARCH"][h][idx, col_idx] = argarch_f[h_idx]

    # Evaluate surface-level IV metrics for each horizon
    print("Evaluating surface-level IV errors on test options for all horizons...")
    metrics = {h: {m: {'tot': 0, 'se': 0.0, 'ae': 0.0} for m in model_names} for h in horizons}
    targets = {h: np.zeros((valid_seq_len, 21)) for h in horizons}
    for idx in range(valid_seq_len):
        for h in horizons:
            targets[h][idx] = data_values[split_idx + seq_len + idx + h - 1]

    for idx in range(valid_seq_len):
        for h in horizons:
            dt = dates_list[split_idx + seq_len + idx + h - 1]
            d_norm = pd.Timestamp(dt).normalize()
            if d_norm not in quotes_dict:
                continue
            df_quotes = quotes_dict[d_norm]
            
            act_row = targets[h][idx]
            act_theta = np.zeros(len(FIXED_TENORS_DAYS))
            act_psi = np.zeros(len(FIXED_TENORS_DAYS))
            act_rho = np.zeros(len(FIXED_TENORS_DAYS))
            for j in range(len(FIXED_TENORS_DAYS)):
                act_theta[j] = act_row[3*j]
                act_psi[j] = act_row[3*j + 1]
                act_rho[j] = act_row[3*j + 2]
                
            param_sets = {}
            for m_name in model_names:
                p_val = preds[m_name][h][idx]
                theta_pred = np.zeros(len(FIXED_TENORS_DAYS))
                psi_pred = np.zeros(len(FIXED_TENORS_DAYS))
                rho_pred = np.zeros(len(FIXED_TENORS_DAYS))
                for j in range(len(FIXED_TENORS_DAYS)):
                    theta_pred[j] = p_val[3*j]
                    psi_pred[j] = p_val[3*j + 1]
                    rho_pred[j] = p_val[3*j + 2]
                theta_rep, psi_rep, rho_rep, _ = repair_predicted_params(theta_pred, psi_pred, rho_pred)
                param_sets[m_name] = (theta_rep, psi_rep, rho_rep)

            for opt in df_quotes.itertuples(index=False):
                T, k, sig_market = opt.T, opt.log_moneyness, opt.sigma_market
                
                act_theta_T, act_psi_T, act_rho_T = essvi_interpolate(T, [d/365.0 for d in FIXED_TENORS_DAYS], act_theta, act_psi, act_rho)
                w_act = essvi_total_variance(k, act_theta_T, act_rho_T, act_psi_T)
                sig_act = np.sqrt(np.maximum(w_act, 1e-14) / T)
                
                for m_name in model_names:
                    theta_rep, psi_rep, rho_rep = param_sets[m_name]
                    theta_T, psi_T, rho_T = essvi_interpolate(T, [d/365.0 for d in FIXED_TENORS_DAYS], theta_rep, psi_rep, rho_rep)
                    w_pred = essvi_total_variance(k, theta_T, rho_T, psi_T)
                    sig_pred = np.sqrt(np.maximum(w_pred, 1e-14) / T)
                    
                    err = sig_pred - sig_act
                    metrics[h][m_name]['se'] += err ** 2
                    metrics[h][m_name]['ae'] += np.abs(err)
                    metrics[h][m_name]['tot'] += 1

    # Save to CSV
    comparison_data = []
    for h in horizons:
        for m_name in model_names:
            tot = metrics[h][m_name]['tot']
            rmse = np.sqrt(metrics[h][m_name]['se'] / tot) if tot > 0 else 0.0
            mae = metrics[h][m_name]['ae'] / tot if tot > 0 else 0.0
            comparison_data.append({
                "horizon": h,
                "model": m_name,
                "rmse": rmse,
                "mae": mae
            })
    df_comp = pd.DataFrame(comparison_data)
    results_dir = os.path.join(BASE_DIR, "data", "unified", "results")
    os.makedirs(results_dir, exist_ok=True)
    df_comp.to_csv(os.path.join(results_dir, "multi_horizon_comparison.csv"), index=False)
    print(f"Saved results CSV to: {os.path.join(results_dir, 'multi_horizon_comparison.csv')}")

    # Generate Markdown Summary
    md_lines = [
        "# Multi-Horizon Volatility Surface Forecasting Comparison",
        "",
        "This document stores the out-of-sample surface-level implied volatility forecasting performance (RMSE and MAE) across multiple forecasting horizons ($h \\in \\{1, 2, 3\\}$ days ahead) on the test split.",
        "All metrics are evaluated by comparing the reconstructed forecast surface against the calibrated actual SSVI surface at option strikes and maturities.",
        ""
    ]
    for h in horizons:
        md_lines.extend([
            f"## Horizon h = {h} Day(s) Ahead",
            "",
            "| Model | RMSE | MAE | Δ over Persistence |",
            "|-------|------|-----|--------------------|"
        ])
        p_rmse = None
        for m_name in model_names:
            tot = metrics[h][m_name]['tot']
            rmse = np.sqrt(metrics[h][m_name]['se'] / tot) if tot > 0 else 0.0
            if m_name == "Persistence":
                p_rmse = rmse
        for m_name in model_names:
            tot = metrics[h][m_name]['tot']
            rmse = np.sqrt(metrics[h][m_name]['se'] / tot) if tot > 0 else 0.0
            mae = metrics[h][m_name]['ae'] / tot if tot > 0 else 0.0
            delta_str = f"{(rmse - p_rmse) / p_rmse * 100:+.2f}%" if p_rmse and m_name != "Persistence" else "0.00%"
            md_lines.append(f"| **{m_name}** | {rmse:.5f} | {mae:.5f} | {delta_str} |")
        md_lines.append("")

    with open(os.path.join(results_dir, "multi_horizon_comparison.md"), "w") as fh:
        fh.write("\n".join(md_lines))
    print(f"Saved results Markdown to: {os.path.join(results_dir, 'multi_horizon_comparison.md')}")

if __name__ == "__main__":
    run_multi_horizon()
