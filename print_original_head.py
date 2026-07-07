import pickle
import os
import pandas as pd

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"
pkl_path = os.path.join(BASE_DIR, "data", "shared", "filtered_dict.pkl")

print("Loading original (unfiltered) option quotes...")
with open(pkl_path, "rb") as fh:
    filtered_dict = pickle.load(fh)

# Get the first date in the dataset
first_date = sorted(filtered_dict.keys())[0]
df_all = filtered_dict[first_date]

# original unfiltered quotes use midP and C_norm
df_original = df_all[[
    'date', 'exdate', 'strike', 'volume', 'best_bid', 'best_offer', 
    'fwd_price', 'discount', 'maturity_days', 'Spot', 'midP', 'C_norm'
]].copy()

print(f"\n--- Original Option Quotes Head for Date: {first_date} ---")
print(f"Total Rows: {len(df_original)}")
print(df_original.head(10))
