import sys
import os
import pandas as pd

# Define paths
JAS_BASE_DIR = "/Users/jayadityashah/Library/CloudStorage/GoogleDrive-202301254@dau.ac.in/.shortcut-targets-by-id/1ED8wNc7YoXVtfiJWLOH1Emr9uZO6eWVr/Option price simulation/Jas"
JAS_CODE_DIR = os.path.join(JAS_BASE_DIR, "SSVI_Code/Code_files_separately")
PARSHV_DIR = "/Users/jayadityashah/Downloads/Parshv"

# Temporarily add Jas's directory to the python path so we can import his tools
sys.path.append(JAS_CODE_DIR)

from ssvi_pipeline import load_batch_results
from param_evolution import build_param_panel, PARAM_NAMES, FIXED_TENORS_DAYS

def find_results_dir(base_path, filename="essvi_batch_results.pkl"):
    print(f"Searching for '{filename}' in {base_path}...")
    for root, dirs, files in os.walk(base_path):
        if filename in files:
            return root
    return None

def main():
    results_dir = find_results_dir(JAS_BASE_DIR)
    if not results_dir:
        print("\nERROR: Could not find 'essvi_batch_results.pkl' anywhere in Jas's folder.")
        print("Please check if the file was uploaded to the Drive. If not, you may need to run his eSSVI calibration script to generate it first.")
        return
        
    print(f"Found batch results in: {results_dir}")
    print("Loading Jas's eSSVI batch results...")
    try:
        all_results = load_batch_results(results_dir)
    except Exception as e:
        print(f"Could not load batch results. Make sure they exist in Jas's data folder. Error: {e}")
        return

    print("Building parameter panel...")
    panel = build_param_panel(all_results)
    
    # We only want the 21 continuous parameter columns (7 tenors * 3 params)
    param_cols = [f"{param}_{tenor}" for tenor in FIXED_TENORS_DAYS for param in PARAM_NAMES]
    df_clean = panel[param_cols].dropna()
    
    out_dir = os.path.join(PARSHV_DIR, "data", "unified")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "essvi_21_params.csv")
    df_clean.to_csv(out_path)
    print(f"Extracted clean dataset of shape {df_clean.shape}. Saved to: {out_path}")

if __name__ == "__main__":
    main()