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

from sequence_models import ParamSequenceDataset, LongConvForecaster, TransformerForecaster
from param_evolution import EWMAModel, ARModel, NaiveModel
from garch_forecast import GARCHModel, ARGARCHModel
from scipy.stats import norm
from ssvi_pipeline import essvi_total_variance, essvi_interpolate
from param_evolution import repair_predicted_params, FIXED_TENORS_DAYS

def main():
    print("Loading data...")
    data_path = os.path.join(BASE_DIR, "data", "unified", "essvi_21_params.csv")
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    data_values = df.values
    N, D = data_values.shape
    
    models_dir = os.path.join(BASE_DIR, "data", "unified", "models")
    norm_path = os.path.join(models_dir, "norm_params.npz")
    norm_data = np.load(norm_path)
    mean = norm_data['mean']
    std = norm_data['std']
    
    data_normalized = (data_values - mean) / (std + 1e-8)
    split_idx = int(len(data_normalized) * 0.8)
    
    # Correct causal slicing
    test_data = data_normalized[split_idx - 60 :] # Keep historical padding to align test index 0
    seq_len = 60
    
    test_dataset = ParamSequenceDataset(test_data, seq_len=seq_len)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running level-space evaluation on: {device}")
    
    # 1. Naive Persistence Baseline
    err_persist = []
    y_true_real_list = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            y_true_real = (y_batch.numpy() * (std + 1e-8)) + mean
            y_persist_real = (X_batch[:, -1, :].numpy() * (std + 1e-8)) + mean
            err_persist.append(y_persist_real - y_true_real)
            y_true_real_list.append(y_true_real)
            
    y_true_real_all = np.concatenate(y_true_real_list, axis=0)
    N_test_seq = len(y_true_real_all)
    
    # Let's fit and run statistical baselines
    forecast_ewma = np.zeros_like(y_true_real_all)
    forecast_ar = np.zeros_like(y_true_real_all)
    
    for col_idx in range(D):
        col_series = data_values[:, col_idx]
        train_series = pd.Series(col_series[:split_idx])
        
        # EWMA
        ewma = EWMAModel()
        ewma.fit(train_series)
        ewma.optimize_alpha(min_history=split_idx)
        ewma.series = col_series
        _, f_ewma, _, _ = ewma.rolling_forecast(min_history=split_idx)
        forecast_ewma[:, col_idx] = f_ewma[:N_test_seq]
        
        # AR(p)
        ar = ARModel(max_order=5)
        ar.fit(train_series)
        ar.series = col_series
        _, f_ar, _, _ = ar.rolling_forecast(min_history=split_idx)
        forecast_ar[:, col_idx] = f_ar[:N_test_seq]

    err_ewma = forecast_ewma - y_true_real_all
    err_ar = forecast_ar - y_true_real_all
    
    print("\nLevel-space parameters RMSE / MAE:")
    def print_metric(name, errs):
        rmse = np.sqrt(np.mean(errs**2))
        mae = np.mean(np.abs(errs))
        print(f"| {name:<30} | RMSE: {rmse:.5f} | MAE: {mae:.5f} |")
        
    print_metric("Persistence", np.concatenate(err_persist, axis=0))
    print_metric("EWMA", err_ewma)
    print_metric("AR(p)", err_ar)

if __name__ == "__main__":
    main()
