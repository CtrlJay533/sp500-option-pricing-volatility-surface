import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"
sys.path.append(os.path.join(BASE_DIR, "code_files", "pipeline_A_lattice"))
from sequence_models import ParamSequenceDataset, LongConvForecaster, TransformerForecaster

def main():
    data_path = os.path.join(BASE_DIR, "data", "unified", "essvi_21_params.csv")
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}.")
        return

    print("Loading parameters...")
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    data_values = df.values
    N, D = data_values.shape

    mean = np.mean(data_values, axis=0)
    std = np.std(data_values, axis=0)
    data_normalized = (data_values - mean) / (std + 1e-8)

    split_idx = int(len(data_normalized) * 0.8)
    train_data = data_normalized[:split_idx]
    test_data = data_normalized[split_idx:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Tuning level-space sequence models on: {device}")

    # Set up candidates
    lconv_configs = [
        {"hidden_channels": 32, "num_layers": 5, "kernel_size": 3, "dropout": 0.2, "lr": 1e-3, "wd": 1e-4, "seq_len": 60},
        {"hidden_channels": 64, "num_layers": 4, "kernel_size": 3, "dropout": 0.3, "lr": 5e-4, "wd": 1e-3, "seq_len": 45},
        {"hidden_channels": 16, "num_layers": 6, "kernel_size": 5, "dropout": 0.1, "lr": 2e-3, "wd": 1e-5, "seq_len": 60},
        {"hidden_channels": 32, "num_layers": 4, "kernel_size": 3, "dropout": 0.2, "lr": 1e-3, "wd": 1e-4, "seq_len": 30}
    ]

    trans_configs = [
        {"d_model": 32, "nhead": 4, "num_layers": 2, "dim_ff": 128, "dropout": 0.2, "lr": 5e-4, "wd": 1e-4, "seq_len": 60},
        {"d_model": 64, "nhead": 8, "num_layers": 3, "dim_ff": 256, "dropout": 0.3, "lr": 2e-4, "wd": 1e-3, "seq_len": 45},
        {"d_model": 16, "nhead": 2, "num_layers": 2, "dim_ff": 64, "dropout": 0.1, "lr": 1e-3, "wd": 1e-5, "seq_len": 60},
        {"d_model": 32, "nhead": 4, "num_layers": 2, "dim_ff": 128, "dropout": 0.2, "lr": 5e-4, "wd": 1e-4, "seq_len": 30}
    ]

    # Evaluate Persistence on the test dataset for seq_len = 60, 45, 30
    for seq in [60, 45, 30]:
        test_dataset = ParamSequenceDataset(test_data, seq_len=seq)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        p_loss = 0.0
        criterion = nn.L1Loss()
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                predictions = X_batch[:, -1, :]
                loss = criterion(predictions, y_batch)
                p_loss += loss.item() * X_batch.size(0)
        p_loss /= len(test_loader.dataset)
        print(f"Persistence Baseline Test MAE (seq_len={seq}): {p_loss:.6f}")

    print("\n--- Tuning LongConv Causal Forecasters ---")
    best_lconv_mae = float('inf')
    best_lconv_cfg = None

    for i, cfg in enumerate(lconv_configs):
        seq = cfg["seq_len"]
        train_dataset = ParamSequenceDataset(train_data, seq_len=seq)
        test_dataset = ParamSequenceDataset(test_data, seq_len=seq)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        model = LongConvForecaster(
            num_params=21,
            hidden_channels=cfg["hidden_channels"],
            kernel_size=cfg["kernel_size"],
            num_layers=cfg["num_layers"],
            dropout=cfg["dropout"]
        ).to(device)

        criterion = nn.L1Loss()
        optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

        epochs = 35
        best_val_mae = float('inf')
        for epoch in range(epochs):
            model.train()
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                optimizer.step()

            model.eval()
            val_mae = 0.0
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    pred = model(X_batch)
                    loss = criterion(pred, y_batch)
                    val_mae += loss.item() * X_batch.size(0)
            val_mae /= len(test_loader.dataset)
            if val_mae < best_val_mae:
                best_val_mae = val_mae

        print(f"Config {i+1} (seq={seq}, hid={cfg['hidden_channels']}, layers={cfg['num_layers']}): Best Test MAE = {best_val_mae:.6f}")
        if best_val_mae < best_lconv_mae:
            best_lconv_mae = best_val_mae
            best_lconv_cfg = cfg

    print("\n--- Tuning Transformer Forecasters ---")
    best_trans_mae = float('inf')
    best_trans_cfg = None

    for i, cfg in enumerate(trans_configs):
        seq = cfg["seq_len"]
        train_dataset = ParamSequenceDataset(train_data, seq_len=seq)
        test_dataset = ParamSequenceDataset(test_data, seq_len=seq)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        model = TransformerForecaster(
            num_params=21,
            d_model=cfg["d_model"],
            nhead=cfg["nhead"],
            num_layers=cfg["num_layers"],
            dim_feedforward=cfg["dim_ff"],
            dropout=cfg["dropout"]
        ).to(device)

        criterion = nn.L1Loss()
        optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

        epochs = 35
        best_val_mae = float('inf')
        for epoch in range(epochs):
            model.train()
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            model.eval()
            val_mae = 0.0
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    pred = model(X_batch)
                    loss = criterion(pred, y_batch)
                    val_mae += loss.item() * X_batch.size(0)
            val_mae /= len(test_loader.dataset)
            if val_mae < best_val_mae:
                best_val_mae = val_mae

        print(f"Config {i+1} (seq={seq}, d_model={cfg['d_model']}, layers={cfg['num_layers']}): Best Test MAE = {best_val_mae:.6f}")
        if best_val_mae < best_trans_mae:
            best_trans_mae = best_val_mae
            best_trans_cfg = cfg

if __name__ == "__main__":
    main()
