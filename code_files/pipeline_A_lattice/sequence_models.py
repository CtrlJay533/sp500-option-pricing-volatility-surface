import torch
import torch.nn as nn
from torch.utils.data import Dataset
import math

# =============================================================================
# 1. Sequence Dataset Preparation
# =============================================================================

class ParamSequenceDataset(Dataset):
    """
    Converts a 2D array of (N_days, Num_Params) into sliding windows.
    Example: If seq_len=60, it takes days 0-59 as X, and day 60 as y.
    """
    def __init__(self, data, seq_len=60):
        # data should be a numpy array or torch tensor of shape (N_days, 21)
        self.data = torch.tensor(data, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        # X: (seq_len, 21)
        X = self.data[idx : idx + self.seq_len]
        # y: (21,)
        y = self.data[idx + self.seq_len]
        return X, y


# =============================================================================
# 2. Causal Dilated Convolution Block
# =============================================================================

class CausalConv1d(nn.Module):
    """
    A 1D Convolution that only looks backwards in time.
    Achieved by padding the left side of the sequence and slicing off the right.
    """
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super().__init__()
        # Calculate padding needed to ensure causality
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, 
            out_channels, 
            kernel_size,
            padding=self.padding, 
            dilation=dilation
        )

    def forward(self, x):
        # x shape: (batch_size, in_channels, seq_len)
        out = self.conv(x)
        # Slice off the right-side elements to prevent looking into the future
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out


# =============================================================================
# 3. LongConv Forecaster Model
# =============================================================================

class LongConvForecaster(nn.Module):
    def __init__(self, num_params=21, hidden_channels=32, kernel_size=3, num_layers=5, dropout=0.2):
        super().__init__()
        
        layers = []
        in_channels = num_params
        
        # Build causal dilated convolutions
        # Dilation increases exponentially (1, 2, 4, 8) to create a massive receptive field
        for i in range(num_layers):
            dilation_size = 2 ** i
            layers += [
                CausalConv1d(in_channels, hidden_channels, kernel_size, dilation=dilation_size),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_channels),
                nn.Dropout(dropout)
            ]
            in_channels = hidden_channels
            
        self.network = nn.Sequential(*layers)
        
        # Predict tomorrow's parameters from the final time step's features
        self.regressor = nn.Linear(hidden_channels, num_params)

    def forward(self, x):
        # Save the original input to use as the persistence baseline
        x_in = x
        # PyTorch Conv1d expects shape: (batch, channels, seq_len)
        x = x.transpose(1, 2)
        out = self.network(x)
        
        # Take the features from the very last time step for forecasting
        last_step_features = out[:, :, -1]
        predicted_change = self.regressor(last_step_features)
        
        # Return Today's Value + Predicted Change (Residual Forecasting)
        return x_in[:, -1, :] + predicted_change


# =============================================================================
# 4. Transformer Forecaster Model
# =============================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        # Handle odd d_model just in case
        if d_model % 2 != 0:
            pe[:, 1::2] = torch.cos(position * div_term)[:, :-1]
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return x

class TransformerForecaster(nn.Module):
    def __init__(self, num_params=21, d_model=32, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.2):
        super().__init__()
        self.input_projection = nn.Linear(num_params, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, 
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
        
        self.regressor = nn.Linear(d_model, num_params)

    def forward(self, x):
        # Save the original input to use as the persistence baseline
        x_in = x
        # x shape: (batch_size, seq_len, num_params)
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        
        # Causal mask ensures strict autoregressive learning
        seq_len = x.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
        
        out = self.transformer_encoder(x, mask=causal_mask)
        last_step_features = out[:, -1, :]
        predicted_change = self.regressor(last_step_features)
        
        # Return Today's Value + Predicted Change (Residual Forecasting)
        return x_in[:, -1, :] + predicted_change


# =============================================================================
# 5. LSTM Forecaster Model
# =============================================================================

class LSTMForecaster(nn.Module):
    def __init__(self, num_params=21, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_params,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.regressor = nn.Linear(hidden_size, num_params)

    def forward(self, x):
        x_in = x
        # LSTM output: (batch, seq_len, hidden_size)
        out, (h_n, c_n) = self.lstm(x)
        last_step_features = out[:, -1, :]
        predicted_change = self.regressor(last_step_features)
        return x_in[:, -1, :] + predicted_change


# =============================================================================
# 6. GRU Forecaster Model
# =============================================================================

class GRUForecaster(nn.Module):
    def __init__(self, num_params=21, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=num_params,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.regressor = nn.Linear(hidden_size, num_params)

    def forward(self, x):
        x_in = x
        # GRU output: (batch, seq_len, hidden_size)
        out, h_n = self.gru(x)
        last_step_features = out[:, -1, :]
        predicted_change = self.regressor(last_step_features)
        return x_in[:, -1, :] + predicted_change


# =============================================================================
# 7. TCN Forecaster Model
# =============================================================================

class TCNResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.2):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        if self.downsample is not None:
            residual = self.downsample(x)
            
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout2(out)
        
        out = self.relu2(out + residual)
        return out

class TCNForecaster(nn.Module):
    def __init__(self, num_params=21, num_channels=[32, 32, 32], kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        in_channels = num_params
        for i, out_channels in enumerate(num_channels):
            dilation_size = 2 ** i
            layers.append(TCNResidualBlock(in_channels, out_channels, kernel_size, dilation_size, dropout))
            in_channels = out_channels
            
        self.network = nn.Sequential(*layers)
        self.regressor = nn.Linear(num_channels[-1], num_params)

    def forward(self, x):
        x_in = x
        # Transpose to (batch, channels, seq_len)
        x = x.transpose(1, 2)
        out = self.network(x)
        last_step_features = out[:, :, -1]
        predicted_change = self.regressor(last_step_features)
        return x_in[:, -1, :] + predicted_change