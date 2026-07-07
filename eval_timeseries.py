import os
import sys
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"
sys.path.append(os.path.join(BASE_DIR, "code_files", "pipeline_A_lattice"))

# Path to Jas's code folder to import the statistical models
JAS_BASE_DIR = "/Users/jayadityashah/Library/CloudStorage/GoogleDrive-202301254@dau.ac.in/.shortcut-targets-by-id/1ED8wNc7YoXVtfiJWLOH1Emr9uZO6eWVr/Option price simulation/Jas"
JAS_CODE_DIR = os.path.join(JAS_BASE_DIR, "SSVI_Code/Code_files_separately")
sys.path.append(JAS_CODE_DIR)

from sequence_models import ParamSequenceDataset, LongConvForecaster, TransformerForecaster
from param_evolution import EWMAModel, ARModel, NaiveModel
from garch_forecast import GARCHModel, ARGARCHModel

def evaluate_models():
    print("Loading data for evaluation...")
    data_path = os.path.join(BASE_DIR, "data", "unified", "essvi_21_params.csv")
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    data_values = df.values
    N, D = data_values.shape

    # Load normalization parameters saved by LongConv
    models_dir = os.path.join(BASE_DIR, "data", "unified", "models")
    norm_path = os.path.join(models_dir, "norm_params.npz")
    if not os.path.exists(norm_path):
        print("Normalization parameters not found. Train LongConv first.")
        return
        
    norm_data = np.load(norm_path)
    mean = norm_data['mean']
    std = norm_data['std']
    
    # Recreate the exact test split
    data_normalized = (data_values - mean) / (std + 1e-8)
    split_idx = int(len(data_normalized) * 0.8)
    test_data = data_normalized[split_idx:]
    
    seq_len = 60
    test_dataset = ParamSequenceDataset(test_data, seq_len=seq_len)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize DL Models
    transformer = TransformerForecaster(num_params=21).to(device)
    transformer_path = os.path.join(models_dir, "transformer_essvi.pth")
    
    longconv = LongConvForecaster(num_params=21, hidden_channels=32, kernel_size=3, num_layers=5, dropout=0.2).to(device)
    longconv_path = os.path.join(models_dir, "longconv_essvi.pth")
    
    if os.path.exists(transformer_path):
        transformer.load_state_dict(torch.load(transformer_path, map_location=device))
        transformer.eval()
    else:
        print("Transformer weights not found. Skipping...")
        transformer = None
        
    if os.path.exists(longconv_path):
        longconv.load_state_dict(torch.load(longconv_path, map_location=device))
        longconv.eval()
    else:
        print("LongConv weights not found. Skipping...")
        longconv = None

    # Evaluation variables (Tracking errors in ORIGINAL scale)
    err_persist = []
    err_trans = []
    err_lconv = []
    
    print("Running deep learning model inference over the test set...")
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            # Un-normalize Ground Truth
            y_true_real = (y_batch.cpu().numpy() * (std + 1e-8)) + mean
            
            # 1. Persistence Baseline
            y_persist_real = (X_batch[:, -1, :].cpu().numpy() * (std + 1e-8)) + mean
            err_persist.append(y_persist_real - y_true_real)
            
            # 2. Transformer
            if transformer:
                y_trans_real = (transformer(X_batch).cpu().numpy() * (std + 1e-8)) + mean
                err_trans.append(y_trans_real - y_true_real)
                
            # 3. LongConv
            if longconv:
                y_lconv_real = (longconv(X_batch).cpu().numpy() * (std + 1e-8)) + mean
                err_lconv.append(y_lconv_real - y_true_real)

    # Get the aligned targets for the statistical model comparison (original scale)
    y_true_all = []
    for _, y_batch in test_loader:
        y_true_real = (y_batch.numpy() * (std + 1e-8)) + mean
        y_true_all.append(y_true_real)
    y_true_all = np.concatenate(y_true_all, axis=0) # shape (N_test_seq, 21)
    N_test_seq = y_true_all.shape[0]

    # Fit and run rolling forecast on statistical models parameter by parameter
    forecast_ewma = np.zeros_like(y_true_all)
    forecast_ar = np.zeros_like(y_true_all)
    forecast_garch = np.zeros_like(y_true_all)
    forecast_argarch = np.zeros_like(y_true_all)
    
    print("Fitting and running rolling forecasts for statistical models...")
    for col_idx in range(D):
        col_series = data_values[:, col_idx]
        train_series = pd.Series(col_series[:split_idx + 60])
        
        # 1. EWMA
        ewma = EWMAModel()
        ewma.fit(train_series)
        ewma.optimize_alpha(min_history=split_idx)
        ewma.series = col_series
        _, f_ewma, _, _ = ewma.rolling_forecast(min_history=split_idx + 60)
        forecast_ewma[:, col_idx] = f_ewma[:N_test_seq]
        
        # 2. AR
        ar = ARModel(max_order=5)
        ar.fit(train_series)
        ar.series = col_series
        _, f_ar, _, _ = ar.rolling_forecast(min_history=split_idx + 60)
        forecast_ar[:, col_idx] = f_ar[:N_test_seq]

        # 3. GARCH
        garch = GARCHModel()
        garch.fit(train_series)
        garch.series = col_series
        _, f_garch, _, _ = garch.rolling_forecast(min_history=split_idx + 60)
        forecast_garch[:, col_idx] = f_garch[:N_test_seq]

        # 4. AR-GARCH
        argarch = ARGARCHModel(max_ar_order=5)
        argarch.fit(train_series)
        argarch.series = col_series
        _, f_argarch, _, _ = argarch.rolling_forecast(min_history=split_idx + 60)
        forecast_argarch[:, col_idx] = f_argarch[:N_test_seq]

    # Compute aggregate errors
    err_ewma = forecast_ewma - y_true_all
    err_ar = forecast_ar - y_true_all
    err_garch = forecast_garch - y_true_all
    err_argarch = forecast_argarch - y_true_all

    # Compute aggregate metrics helper
    def get_metrics_from_errors(errs):
        rmse = np.sqrt(np.mean(errs**2))
        mae = np.mean(np.abs(errs))
        return rmse, mae

    def get_metrics(err_list):
        if not err_list: return None, None
        errs = np.concatenate(err_list, axis=0)
        return get_metrics_from_errors(errs)

    p_rmse, p_mae = get_metrics(err_persist)
    t_rmse, t_mae = get_metrics(err_trans)
    l_rmse, l_mae = get_metrics(err_lconv)
    
    ewma_rmse, ewma_mae = get_metrics_from_errors(err_ewma)
    ar_rmse, ar_mae = get_metrics_from_errors(err_ar)
    garch_rmse, garch_mae = get_metrics_from_errors(err_garch)
    argarch_rmse, argarch_mae = get_metrics_from_errors(err_argarch)

    print("\n" + "="*60)
    print(" FINAL eSSVI PARAMETER FORECASTING RESULTS (Original Scale)")
    print("="*60)
    print("| Model                | RMSE     | MAE      |")
    print("|----------------------|----------|----------|")
    print(f"| Persistence Baseline | {p_rmse:<8.5f} | {p_mae:<8.5f} |")
    print(f"| EWMA Baseline        | {ewma_rmse:<8.5f} | {ewma_mae:<8.5f} |")
    print(f"| AR(p) Baseline       | {ar_rmse:<8.5f} | {ar_mae:<8.5f} |")
    print(f"| GARCH(1,1)           | {garch_rmse:<8.5f} | {garch_mae:<8.5f} |")
    print(f"| AR-GARCH             | {argarch_rmse:<8.5f} | {argarch_mae:<8.5f} |")
    if transformer:
        print(f"| Transformer          | {t_rmse:<8.5f} | {t_mae:<8.5f} |")
    if longconv:
        print(f"| LongConv Causal      | {l_rmse:<8.5f} | {l_mae:<8.5f} |")
    print("="*60 + "\n")

if __name__ == "__main__":
    evaluate_models()