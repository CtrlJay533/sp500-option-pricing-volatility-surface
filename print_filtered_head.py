import pickle
import os
import pandas as pd

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"
pkl_path = os.path.join(BASE_DIR, "data", "shared", "filtered_dict.pkl")

print("Loading Moussa-filtered option quotes...")
with open(pkl_path, "rb") as fh:
    filtered_dict = pickle.load(fh)

# Get the first date in the dataset
first_date = sorted(filtered_dict.keys())[0]
df_all = filtered_dict[first_date]

# Moussa filtered quotes use moussa_price, moussa_C_norm, and is_changed
df_filtered = df_all[[
    'date', 'exdate', 'strike', 'volume', 'best_bid', 'best_offer', 
    'fwd_price', 'discount', 'maturity_days', 'Spot', 'moussa_price', 'moussa_C_norm', 'is_changed'
]].copy()

print(f"\n--- Moussa-Filtered Option Quotes Head for Date: {first_date} ---")
print(f"Total Rows: {len(df_filtered)}")
print(df_filtered.head(10))
