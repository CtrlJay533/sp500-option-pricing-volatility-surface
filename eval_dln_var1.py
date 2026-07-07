import os
import sys
import numpy as np
from pathlib import Path

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"
sys.path.append(os.path.join(BASE_DIR, "code_files", "pipeline_A_lattice"))

# Import the utilities you've already prepared based on the professor's PDF
from dln_pca_forecast import load_dln_surfaces, compute_pca, fit_var1, fit_var1_on_diffs

def evaluate_dln_var1():
    surfaces_pkl = Path(BASE_DIR) / "data" / "unified" / "surfaces" / "L.pkl"
    if not surfaces_pkl.exists():
        print(f"Error: Could not find DLN surfaces at {surfaces_pkl}.")
        print("Please ensure Pipeline L has been run and surfaces are generated.")
        return
        
    print("Loading DLN surfaces...")
    dates, X = load_dln_surfaces(surfaces_pkl)
    n_dates = len(dates)
    
    # 80/20 Train/Test split (matches the time-series forecasting split)
    split_idx = int(n_dates * 0.8)
    X_train = X[:split_idx]
    X_test = X[split_idx:]
    
    print(f"Train samples: {len(X_train)} days, Test samples: {len(X_test)} days")
    
    # 1. Fit PCA on Training Set
    print("Fitting PCA on training set (95% variance threshold)...")
    mu, basis, scores_train, r, explained_var = compute_pca(X_train, var_thresh=0.95)
    print(f"  Retained {r} principal components (Explained variance: {np.sum(explained_var)*100:.2f}%)")
    
    # 2. Fit VAR(1) on differences of Training Scores
    print("Fitting VAR(1) on first differences of PCA scores...")
    A_diff, _, _ = fit_var1_on_diffs(scores_train)
    
    # 3. Evaluate on Test Set
    print("Running next-day forecasting on test set...")
    err_persist = []
    err_var1 = []
    
    # Need t-1 and t to predict t+1
    for i in range(1, len(X_test) - 1):
        x_tm1 = X_test[i-1]
        x_t = X_test[i]
        x_next_true = X_test[i+1]
        
        # Persistence Baseline: Predict tomorrow's surface is exactly today's surface
        err_persist.append(x_t - x_next_true)
        
        # VAR(1) Forecast
        # Project t and t-1 surfaces into PCA space
        score_tm1 = (x_tm1 - mu).dot(basis)
        score_t = (x_t - mu).dot(basis)
        
        # Calculate the most recent score difference
        delta_score_t = score_t - score_tm1
        
        # Forecast the *next* score difference
        delta_score_next_pred = A_diff.dot(delta_score_t)
        # Reconstruct the next score
        score_next_pred = score_t + delta_score_next_pred
        
        # Reconstruct tomorrow's surface from forecasted score
        x_next_pred = mu + basis.dot(score_next_pred)
        
        err_var1.append(x_next_pred - x_next_true)
        
    # 4. Compute Aggregate Metrics
    errs_persist = np.stack(err_persist, axis=0) # (N_test-1, 132)
    errs_var1 = np.stack(err_var1, axis=0)       # (N_test-1, 132)
    
    print("\n" + "="*55)
    print(" FINAL DLN SURFACE FORECASTING RESULTS (Phase-2 Proxy)")
    print("="*55)
    print("| Model                | IV RMSE  | IV MAE   |")
    print("|----------------------|----------|----------|")
    print(f"| Persistence Baseline   | {np.sqrt(np.mean(errs_persist**2)):<8.5f} | {np.mean(np.abs(errs_persist)):<8.5f} |")
    print(f"| PCA + VAR(1) on Diffs  | {np.sqrt(np.mean(errs_var1**2)):<8.5f} | {np.mean(np.abs(errs_var1)):<8.5f} |")
    print("="*55 + "\n")

if __name__ == "__main__":
    evaluate_dln_var1()