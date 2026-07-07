import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np

import sys

BASE_DIR = "/Users/jayadityashah/Downloads/Parshv"

# Tell Python exactly where sequence_models.py is saved
sys.path.append(os.path.join(BASE_DIR, "code_files", "pipeline_A_lattice"))
from sequence_models import ParamSequenceDataset, LongConvForecaster

def train_model():
    data_path = os.path.join(BASE_DIR, "data", "unified", "essvi_21_params.csv")
    if not os.path.exists(data_path):
        print(f"Data not found at {data_path}. Please run extract_essvi_dataset.py first.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    data_values = df.values  # Shape: (N_days, 21)

    # 1. Normalization (Crucial for Neural Networks!)
    # We save mean and std so we can un-normalize predictions later in Phase 3
    mean = np.mean(data_values, axis=0)
    std = np.std(data_values, axis=0)
    data_normalized = (data_values - mean) / (std + 1e-8)

    # 2. Train/Test Split (80% train, 20% test)
    split_idx = int(len(data_normalized) * 0.8)
    train_data = data_normalized[:split_idx]
    test_data = data_normalized[split_idx:]

    # 3. Create Datasets and DataLoaders
    seq_len = 60  # Look back at the past 60 days
    train_dataset = ParamSequenceDataset(train_data, seq_len=seq_len)
    test_dataset = ParamSequenceDataset(test_data, seq_len=seq_len)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # 4. Initialize Model, Loss, Optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Update instantiation with the new structural regularizations
    model = LongConvForecaster(num_params=21, hidden_channels=32, kernel_size=3, num_layers=5, dropout=0.2).to(device)
    
    # Use L1Loss to directly optimize for Mean Absolute Error (MAE)
    criterion = nn.L1Loss()
    # Add weight decay to match the transformer's regularization
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Calculate and print the exact Persistence Baseline to establish our goal
    persistence_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            # Persistence: Output today's exact values for tomorrow
            predictions = X_batch[:, -1, :] 
            loss = criterion(predictions, y_batch)
            persistence_loss += loss.item() * X_batch.size(0)
    persistence_loss /= len(test_loader.dataset)
    print(f"\n--- Persistence Baseline Test MAE: {persistence_loss:.6f} ---\n")

    # 5. Training Loop
    epochs = 50
    best_test_loss = float('inf')
    best_model_state = None
    print(f"Starting training on {device} for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * X_batch.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Evaluate on test set at the end of every epoch
        model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                test_loss += loss.item() * X_batch.size(0)
        test_loss /= len(test_loader.dataset)
        
        # Save best model
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:03d}/{epochs} | Train MAE: {train_loss:.6f} | Test MAE: {test_loss:.6f} (Best: {best_test_loss:.6f})")

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    print(f"\n---> Best Test Set MAE achieved: {best_test_loss:.6f} <---")

    # 7. Save Artifacts
    models_dir = os.path.join(BASE_DIR, "data", "unified", "models")
    os.makedirs(models_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(models_dir, "longconv_essvi.pth"))
    np.savez(os.path.join(models_dir, "norm_params.npz"), mean=mean, std=std)
    print("Training complete! Model weights and normalization parameters saved.")

if __name__ == "__main__":
    train_model()
