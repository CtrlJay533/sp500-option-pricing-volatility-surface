import os
import sys
import numpy as np
from pathlib import Path

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"
sys.path.append(os.path.join(BASE_DIR, "code_files", "pipeline_A_lattice"))

from dln_pca_forecast import load_dln_surfaces, compute_pca, fit_var1

def evaluate_dln_var1_levels():
    surfaces_pkl = Path(BASE_DIR) / "data" / "unified" / "surfaces" / "L.pkl"
    dates, X = load_dln_surfaces(surfaces_pkl)
    n_dates = len(dates)
    split_idx = int(n_dates * 0.8)
    X_train = X[:split_idx]
    X_test = X[split_idx:]
    
    mu, basis, scores_train, r, explained_var = compute_pca(X_train, var_thresh=0.95)
    
    # Train on levels!
    A_level, _, _ = fit_var1(scores_train)
    
    err_persist = []
    err_var1_levels = []
    
    for i in range(len(X_test) - 1):
        x_t = X_test[i]
        x_next_true = X_test[i+1]
        
        err_persist.append(x_t - x_next_true)
        
        # Level VAR(1)
        score_t = (x_t - mu).dot(basis)
        score_next_pred = A_level.dot(score_t)
        x_next_pred = mu + basis.dot(score_next_pred)
        
        err_var1_levels.append(x_next_pred - x_next_true)
        
    errs_persist = np.stack(err_persist, axis=0)
    errs_var1 = np.stack(err_var1_levels, axis=0)
    
    print("\n=======================================================")
    print(" LEVEL-BASED VAR(1) FORECASTING RESULTS (L_dln)")
    print("=======================================================")
    print(f"| Persistence Baseline   | IV RMSE: {np.sqrt(np.mean(errs_persist**2)):.5f} | IV MAE: {np.mean(np.abs(errs_persist)):.5f} |")
    print(f"| PCA + VAR(1) on Levels | IV RMSE: {np.sqrt(np.mean(errs_var1**2)):.5f} | IV MAE: {np.mean(np.abs(errs_var1)):.5f} |")
    print("=======================================================\n")

if __name__ == "__main__":
    evaluate_dln_var1_levels()
