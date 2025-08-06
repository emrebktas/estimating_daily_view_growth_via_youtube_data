import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')  # Set non-interactive backend before importing pyplot
import matplotlib.pyplot as plt
import time
from tqdm import tqdm
import math
import copy
from contextlib import nullcontext
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import seaborn as sns
from scipy import stats
from scipy.fftpack import fft, ifft

# Constants (Same as TFT model)
PROCESSED_DIR = 'processed_data'
RESULTS_DIR = 'model_results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model parameters (Same as TFT model)
d_model = 128
n_heads = 4  # Safer head dimension = 32
dropout = 0.32
stochastic_depth_rate = 0.1
n_encoder_layers = 6
batch_size = 32
accumulation_steps = 4
learning_rate = 5e-5  # Less aggressive, safer with Huber
weight_decay = 5e-3  # Strong, but not excessive
early_stop_patience = 10
num_epochs = 80
gradient_clip = 1.0
huber_beta = 0.5

class MovingAvg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x

class SeriesDecomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class AutoCorrelation(nn.Module):
    """
    Simplified AutoCorrelation Mechanism without FFT to avoid device compatibility issues
    This implements a correlation-based attention mechanism
    """
    def __init__(self, mask_flag=True, factor=1, scale=None, attention_dropout=0.1, output_attention=False):
        super(AutoCorrelation, self).__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        
        if L > S:
            zeros = torch.zeros_like(queries[:, :(L - S), :]).float()
            values = torch.cat([values, zeros], dim=1)
            keys = torch.cat([keys, zeros], dim=1)
        else:
            values = values[:, :L, :, :]
            keys = keys[:, :L, :, :]

        # Simplified correlation using attention mechanism
        scale = self.scale or 1. / math.sqrt(E)
        
        # Compute attention scores
        scores = torch.einsum("blhe,bshe->bhls", queries, keys) * scale
        
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores.masked_fill_(attn_mask, -np.inf)
            else:
                scores += attn_mask
        
        # Apply attention weights
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply to values
        out = torch.einsum("bhls,bshd->blhd", attn_weights, values)
        
        if self.output_attention:
            return (out.contiguous(), attn_weights)
        else:
            return (out.contiguous(), None)

class AutoCorrelationLayer(nn.Module):
    def __init__(self, correlation, d_model, n_heads, d_keys=None,
                 d_values=None):
        super(AutoCorrelationLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_correlation = correlation
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_correlation(
            queries,
            keys,
            values,
            attn_mask
        )
        out = out.view(B, L, -1)

        return self.out_projection(out), attn

class EncoderLayer(nn.Module):
    """
    Autoformer encoder layer with the characteristic of inheriting the decomposition architecture
    """
    def __init__(self, attention, d_model, d_ff=None, moving_avg=25, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1, bias=False)
        self.decomp1 = SeriesDecomp(moving_avg)
        self.decomp2 = SeriesDecomp(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        new_x, attn = self.attention(
            x, x, x,
            attn_mask=attn_mask
        )
        x = x + self.dropout(new_x)
        x, _ = self.decomp1(x)
        
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        res, _ = self.decomp2(x + y)
        return res, attn

class Encoder(nn.Module):
    """
    Autoformer encoder
    """
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        attns = []
        if self.conv_layers is not None:
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns

class DecoderLayer(nn.Module):
    """
    Autoformer decoder layer with the characteristic of inheriting the decomposition architecture
    """
    def __init__(self, self_attention, cross_attention, d_model, c_out, d_ff=None,
                 moving_avg=25, dropout=0.1, activation="relu"):
        super(DecoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1, bias=False)
        self.decomp1 = SeriesDecomp(moving_avg)
        self.decomp2 = SeriesDecomp(moving_avg)
        self.decomp3 = SeriesDecomp(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Conv1d(in_channels=d_model, out_channels=c_out, kernel_size=3, stride=1, padding=1,
                                    padding_mode='circular', bias=False)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask
        )[0])
        x, trend1 = self.decomp1(x)
        x = x + self.dropout(self.cross_attention(
            x, cross, cross,
            attn_mask=cross_mask
        )[0])
        x, trend2 = self.decomp2(x)
        
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        x, trend3 = self.decomp3(x + y)

        residual_trend = trend1 + trend2 + trend3
        residual_trend = self.projection(residual_trend.permute(0, 2, 1)).transpose(1, 2)
        return x, residual_trend

class Decoder(nn.Module):
    """
    Autoformer decoder
    """
    def __init__(self, layers, norm_layer=None, projection=None):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None, trend=None):
        for layer in self.layers:
            x, residual_trend = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)
            trend = trend + residual_trend

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)
        return x, trend

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=60):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class StochasticDepth(nn.Module):
    def __init__(self, drop_rate):
        super().__init__()
        self.drop_rate = drop_rate
        
    def forward(self, x):
        if not self.training:
            return x
        
        keep_rate = 1 - self.drop_rate
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_rate + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binarize
        return x.div(keep_rate) * random_tensor

def custom_loss(pred, target, beta=huber_beta, alpha=0.5):
    """Custom loss combining Huber with relative error component"""
    # Huber loss for stability
    huber = F.huber_loss(pred, target, reduction='none', delta=beta)
    
    # Enhanced relative error component with gradient clipping
    epsilon = 1e-6
    scale = torch.clamp(torch.abs(target), min=epsilon, max=1e6)
    abs_diff = torch.abs(pred - target)
    rel_error = abs_diff / (scale + epsilon)
    
    # Symmetric component to handle both over and under predictions
    symmetric_rel = 2.0 * abs_diff / (torch.abs(pred) + torch.abs(target) + epsilon)
    
    # Combine relative error terms with clipping
    relative_term = torch.clamp(0.5 * (rel_error + symmetric_rel), max=10.0)
    
    # Weighted combination
    return alpha * huber.mean() + (1 - alpha) * relative_term.mean()

class Autoformer(nn.Module):
    """
    Autoformer model adapted for our use case
    """
    def __init__(self, input_dim, static_dim, num_channels, d_model, n_heads, 
                 n_encoder_layers, dropout, seq_len=30, pred_len=1, moving_avg=25, factor=1):
        super(Autoformer, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.d_model = d_model
        
        # Channel embedding - same as TFT
        self.channel_embedding = nn.Embedding(num_channels+1, d_model * 2)
        self.channel_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, elementwise_affine=True),
            nn.Dropout(dropout)
        )
        
        # Static feature processing - same as TFT
        self.static_proj_local = nn.Sequential(
            nn.Linear(static_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, elementwise_affine=True)
        )
        self.static_proj_global = nn.Sequential(
            nn.Linear(static_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, elementwise_affine=True)
        )
        
        # Dynamic feature processing
        self.dynamic_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, elementwise_affine=True)
        )
        
        # Feature fusion
        self.fusion_layer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, elementwise_affine=True)
        )
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        self.pos_dropout = nn.Dropout(dropout)
        
        # Decomposition
        self.decomp = SeriesDecomp(moving_avg)
        
        # Encoder
        encoder_layers = []
        for _ in range(n_encoder_layers):
            encoder_layers.append(
                EncoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(False, factor, attention_dropout=dropout),
                        d_model, n_heads
                    ),
                    d_model,
                    d_ff=d_model * 4,
                    moving_avg=moving_avg,
                    dropout=dropout,
                    activation='gelu'
                )
            )
        
        self.encoder = Encoder(encoder_layers, norm_layer=nn.LayerNorm(d_model))
        
        # Decoder for prediction (simplified)
        self.decoder_layer = DecoderLayer(
            AutoCorrelationLayer(
                AutoCorrelation(True, factor, attention_dropout=dropout),
                d_model, n_heads
            ),
            AutoCorrelationLayer(
                AutoCorrelation(False, factor, attention_dropout=dropout),
                d_model, n_heads
            ),
            d_model,
            1,  # c_out for final projection
            d_ff=d_model * 4,
            moving_avg=moving_avg,
            dropout=dropout,
            activation='gelu'
        )
        
        # Final projection
        self.final_projection = nn.Linear(d_model, 1)
        
        # Stochastic depth
        self.stochastic_depth = StochasticDepth(stochastic_depth_rate)

    def forward(self, x_dynamic, x_static):
        batch_size, seq_len, _ = x_dynamic.shape
        
        # Process channel information - same as TFT
        channel_ids = x_static[:, 0].long()
        channel_embed = self.channel_embedding(channel_ids)
        channel_embed = self.channel_proj(channel_embed)
        
        # Process static features - same as TFT
        static_numeric = x_static[:, 1:].float()
        static_local = self.static_proj_local(static_numeric)
        static_global = self.static_proj_global(static_numeric)
        static_features = static_local + static_global + channel_embed
        
        # Expand static features
        static_features = static_features.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Process dynamic features
        dynamic_features = self.dynamic_proj(x_dynamic)
        
        # Combine features
        combined_features = torch.cat([dynamic_features, static_features], dim=-1)
        features = self.fusion_layer(combined_features)
        
        # Add positional encoding
        features = self.pos_encoder(features)
        features = self.pos_dropout(features)
        
        # Decomposition
        seasonal_init, trend_init = self.decomp(features)
        
        # Encoder
        enc_out, _ = self.encoder(seasonal_init)
        
        # For prediction, we use the last timestep
        # Create decoder input (zeros for prediction)
        dec_inp = torch.zeros([batch_size, 1, self.d_model]).to(features.device)
        
        # Decoder
        seasonal_part, trend_part = self.decoder_layer(dec_inp, enc_out)
        
        # Final prediction
        dec_out = seasonal_part + trend_part
        output = self.final_projection(dec_out.squeeze(1))
        
        return output.squeeze(-1)

def load_data():
    """Load preprocessed data - same as TFT"""
    print("Loading data...")
    
    # Load training data
    X_train = np.load(os.path.join(PROCESSED_DIR, 'X_train.npy'))
    y_train = np.load(os.path.join(PROCESSED_DIR, 'y_train.npy'))
    X_static_train = np.load(os.path.join(PROCESSED_DIR, 'X_static_train.npy'))
    
    # Load validation data
    X_val = np.load(os.path.join(PROCESSED_DIR, 'X_val.npy'))
    y_val = np.load(os.path.join(PROCESSED_DIR, 'y_val.npy'))
    X_static_val = np.load(os.path.join(PROCESSED_DIR, 'X_static_val.npy'))
    
    # Load test data
    X_test = np.load(os.path.join(PROCESSED_DIR, 'X_test.npy'))
    y_test = np.load(os.path.join(PROCESSED_DIR, 'y_test.npy'))
    X_static_test = np.load(os.path.join(PROCESSED_DIR, 'X_static_test.npy'))
    
    print(f"Data shapes:")
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}, X_static_train: {X_static_train.shape}")
    print(f"X_val: {X_val.shape}, y_val: {y_val.shape}, X_static_val: {X_static_val.shape}")
    print(f"X_test: {X_test.shape}, y_test: {y_test.shape}, X_static_test: {X_static_test.shape}")
    
    # Apply signed-log transform
    def signed_log_transform(y):
        return np.sign(y) * np.log1p(np.abs(y))
    
    y_train_log = signed_log_transform(y_train)
    y_val_log = signed_log_transform(y_val)
    y_test_log = signed_log_transform(y_test)
    
    # Global z-score scaling
    y_mean = np.mean(y_train_log)
    y_std = np.std(y_train_log)
    print(f"Global target mean: {y_mean:.2f}, std: {y_std:.2f}")
    
    y_train_scaled = (y_train_log - y_mean) / (y_std + 1e-8)
    y_val_scaled = (y_val_log - y_mean) / (y_std + 1e-8)
    y_test_scaled = (y_test_log - y_mean) / (y_std + 1e-8)
    
    # Channel-wise z-score scaling with minimum σ threshold
    channel_stats = {}
    print("\nChannel-wise scaling statistics:")
    print("Channel ID | Sample Count | Mean     | Std Dev  | Original Std | Clipped")
    print("-" * 70)
    
    for channel in np.unique(X_static_train[:, 0]):
        mask = X_static_train[:, 0] == channel
        channel_data = y_train_scaled[mask]
        
        channel_mean = np.mean(channel_data)
        channel_std_orig = np.std(channel_data)
        channel_std = max(channel_std_orig, 0.1)  # Apply minimum σ threshold
        
        channel_stats[int(channel)] = {
            'mean': channel_mean,
            'std': channel_std,
            'sample_count': np.sum(mask)
        }
        
        # Apply channel-wise scaling
        y_train_scaled[mask] = (y_train_scaled[mask] - channel_mean) / channel_std
        
        # Apply same scaling to validation and test
        mask_val = X_static_val[:, 0] == channel
        y_val_scaled[mask_val] = (y_val_scaled[mask_val] - channel_mean) / channel_std
        
        mask_test = X_static_test[:, 0] == channel
        y_test_scaled[mask_test] = (y_test_scaled[mask_test] - channel_mean) / channel_std
        
        # Log channel statistics
        print(f"{int(channel):10d} | {np.sum(mask):11d} | {channel_mean:8.3f} | {channel_std:8.3f} | {channel_std_orig:11.3f} | {'*' if channel_std > channel_std_orig else ' '}")
    
    print("-" * 70)
    print("* indicates channels where std dev was clipped to minimum threshold (0.1)")
    
    # Store scaling parameters for inverse transform
    target_scaler = {
        'global': {'mean': y_mean, 'std': y_std},
        'channel_stats': channel_stats
    }
    
    # Count unique channel IDs for embedding size
    all_channel_ids = np.concatenate([
        X_static_train[:, 0], X_static_val[:, 0], X_static_test[:, 0]
    ])
    num_channels = int(np.max(all_channel_ids))
    print(f"\nNumber of unique channels: {num_channels}")
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train_scaled)
    X_static_train_tensor = torch.FloatTensor(X_static_train)
    
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val_scaled)
    X_static_val_tensor = torch.FloatTensor(X_static_val)
    
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test_scaled)
    X_static_test_tensor = torch.FloatTensor(X_static_test)
    
    # Create DataLoaders
    train_dataset = TensorDataset(X_train_tensor, X_static_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, X_static_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, X_static_test_tensor, y_test_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, num_channels, True, target_scaler

def mean_absolute_percentage_error(y_true, y_pred):
    """Calculate MAPE avoiding division by zero"""
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def symmetric_mean_absolute_percentage_error(y_true, y_pred):
    """Calculate SMAPE metric"""
    return 100 * np.mean(2.0 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))

def inverse_transform_target(y, target_scaler, channel_ids=None):
    """Inverse transform the target with channel-wise and global scaling"""
    y_copy = y.copy()
    
    # Inverse channel-wise scaling if channel_ids are provided
    if channel_ids is not None and 'channel_stats' in target_scaler:
        for channel, stats in target_scaler['channel_stats'].items():
            mask = channel_ids == channel
            y_copy[mask] = y_copy[mask] * (stats['std'] + 1e-8) + stats['mean']
    
    # Inverse global scaling
    y_copy = y_copy * target_scaler['global']['std'] + target_scaler['global']['mean']
    
    # Inverse log transform
    return np.sign(y_copy) * (np.exp(np.abs(y_copy)) - 1)

def evaluate_model(model, data_loader, target_transformed=False, target_scaler=None):
    """Evaluate model on the provided data loader"""
    model.eval()
    all_preds = []
    all_targets = []
    all_channel_ids = []
    running_loss = 0.0
    criterion = custom_loss
    
    with torch.no_grad():
        for X_dynamic, X_static, y in data_loader:
            X_dynamic, X_static, y = X_dynamic.to(device), X_static.to(device), y.to(device)
            outputs = model(X_dynamic, X_static)
            # Calculate loss on normalized values
            loss = criterion(outputs, y)
            running_loss += loss.item()
            all_preds.extend(outputs.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_channel_ids.extend(X_static[:, 0].cpu().numpy())
    
    # Average custom loss on normalized values
    avg_custom_loss = running_loss / len(data_loader)
    
    # Convert to numpy arrays
    predictions = np.array(all_preds)
    targets = np.array(all_targets)
    channel_ids = np.array(all_channel_ids)
    
    # Calculate normalized metrics
    normalized_mae = mean_absolute_error(targets, predictions)
    normalized_rmse = np.sqrt(mean_squared_error(targets, predictions))
    normalized_r2 = r2_score(targets, predictions)
    
    # Inverse transform scaling for denormalized metrics
    if target_scaler is not None:
        predictions = inverse_transform_target(predictions, target_scaler, channel_ids)
        targets = inverse_transform_target(targets, target_scaler, channel_ids)
    
    # Calculate denormalized metrics
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    r2 = r2_score(targets, predictions)
    mape = mean_absolute_percentage_error(targets, predictions)
    smape = symmetric_mean_absolute_percentage_error(targets, predictions)
    
    return {
        'custom_loss': avg_custom_loss,
        'normalized_mae': normalized_mae,
        'normalized_rmse': normalized_rmse,
        'normalized_r2': normalized_r2,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape,
        'smape': smape,
        'predictions': predictions,
        'targets': targets
    }

# Add EMA model averaging
class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]

def create_time_series_plots(test_metrics, results_dir):
    """
    Create comprehensive time series analysis plots for Autoformer
    """
    targets = test_metrics['targets']
    predictions = test_metrics['predictions']
    residuals = targets - predictions
    
    # Set up the plotting style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create a large figure with subplots
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Scatter Plot: Predictions vs Actuals
    plt.subplot(3, 3, 1)
    plt.scatter(targets, predictions, alpha=0.6, s=20, color='blue', edgecolors='darkblue', linewidth=0.5)
    plt.plot([min(targets), max(targets)], [min(targets), max(targets)], 'r--', linewidth=2)
    plt.xlabel('Gerçek Değerler (Actual Values)', fontsize=10)
    plt.ylabel('Tahmin Değerleri (Predicted Values)', fontsize=10)
    plt.title('Autoformer: Tahmin vs Gerçek Değerler\n(Predictions vs Actuals)', fontsize=11, pad=10)
    plt.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    corr = np.corrcoef(targets, predictions)[0, 1]
    plt.text(0.05, 0.95, f'Korelasyon: {corr:.3f}', transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=9)
    
    # 2. Line Plot: Time Series - Actual vs Predicted (first 200 points for clarity)
    plt.subplot(3, 3, 2)
    n_show = min(200, len(targets))
    time_indices = range(n_show)
    plt.plot(time_indices, targets[:n_show], 'b-', label='Gerçek Değerler', linewidth=1.5, alpha=0.8)
    plt.plot(time_indices, predictions[:n_show], 'r-', label='Autoformer Tahmini', linewidth=1.5, alpha=0.8)
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=10)
    plt.ylabel('Değerler (Values)', fontsize=10)
    plt.title(f'Autoformer Zaman Serisi Karşılaştırması\n(İlk {n_show} Gözlem)', fontsize=11, pad=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    # 3. Residuals vs Time
    plt.subplot(3, 3, 3)
    plt.plot(time_indices, residuals[:n_show], 'g-', linewidth=1, alpha=0.7)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8)
    plt.axhline(y=np.mean(residuals), color='orange', linestyle='--', alpha=0.8, label=f'Ortalama: {np.mean(residuals):.3f}')
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=10)
    plt.ylabel('Artık Değerler (Residuals)', fontsize=10)
    plt.title('Autoformer: Artık Değerler - Zaman Grafiği\n(Residuals vs Time)', fontsize=11, pad=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    # 4. Residuals Distribution
    plt.subplot(3, 3, 4)
    plt.hist(residuals, bins=50, density=True, alpha=0.7, color='skyblue', edgecolor='navy')
    mu, sigma = stats.norm.fit(residuals)
    x = np.linspace(residuals.min(), residuals.max(), 100)
    plt.plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label=f'Normal Dağılım\nμ={mu:.3f}, σ={sigma:.3f}')
    plt.xlabel('Artık Değerler (Residuals)', fontsize=10)
    plt.ylabel('Yoğunluk (Density)', fontsize=10)
    plt.title('Autoformer: Artık Değerlerin Dağılımı\n(Residuals Distribution)', fontsize=11, pad=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    # 5. Q-Q Plot for Residuals
    plt.subplot(3, 3, 5)
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title('Autoformer: Q-Q Plot (Normallik Testi)\n(Normality Test)', fontsize=11, pad=10)
    plt.xlabel('Teorik Kantiller (Theoretical Quantiles)', fontsize=10)
    plt.ylabel('Gözlem Kantilleri (Sample Quantiles)', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # 6. Residuals vs Fitted Values
    plt.subplot(3, 3, 6)
    plt.scatter(predictions, residuals, alpha=0.6, s=20, color='purple', edgecolors='darkviolet', linewidth=0.5)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8)
    plt.xlabel('Tahmin Değerleri (Fitted Values)', fontsize=10)
    plt.ylabel('Artık Değerler (Residuals)', fontsize=10)
    plt.title('Autoformer: Artık vs Tahmin Değerleri\n(Residuals vs Fitted)', fontsize=11, pad=10)
    plt.grid(True, alpha=0.3)
    
    # 7. ACF Plot
    plt.subplot(3, 3, 7)
    try:
        max_lags = min(40, len(residuals) // 4)
        acf_vals = acf(residuals, nlags=max_lags, fft=True)
        lags = range(len(acf_vals))
        
        plt.plot(lags, acf_vals, 'b-', linewidth=2, alpha=0.8)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.8)
        
        n = len(residuals)
        conf_int = 1.96 / np.sqrt(n)
        plt.axhline(y=conf_int, color='r', linestyle='--', alpha=0.8, label='%95 Güven Aralığı')
        plt.axhline(y=-conf_int, color='r', linestyle='--', alpha=0.8)
        plt.fill_between(lags, -conf_int, conf_int, alpha=0.2, color='red')
        
        plt.xlabel('Gecikme (Lag)', fontsize=10)
        plt.ylabel('Otokorelasyon (ACF)', fontsize=10)
        plt.title('Autoformer: Otokorelasyon Fonksiyonu\n(Autocorrelation Function)', fontsize=11, pad=10)
        plt.legend(fontsize=9)
        plt.grid(True, alpha=0.3)
    except Exception as e:
        plt.text(0.5, 0.5, f'ACF Hesaplanamadı\n{str(e)}', ha='center', va='center', transform=plt.gca().transAxes)
    
    # 8. PACF Plot
    plt.subplot(3, 3, 8)
    try:
        max_lags_pacf = min(20, len(residuals) // 8)
        pacf_vals = pacf(residuals, nlags=max_lags_pacf, method='ols')
        lags = range(len(pacf_vals))
        
        plt.plot(lags, pacf_vals, 'g-', linewidth=2, alpha=0.8)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.8)
        
        conf_int = 1.96 / np.sqrt(n)
        plt.axhline(y=conf_int, color='r', linestyle='--', alpha=0.8, label='%95 Güven Aralığı')
        plt.axhline(y=-conf_int, color='r', linestyle='--', alpha=0.8)
        plt.fill_between(lags, -conf_int, conf_int, alpha=0.2, color='red')
        
        plt.xlabel('Gecikme (Lag)', fontsize=10)
        plt.ylabel('Kısmi Otokorelasyon (PACF)', fontsize=10)
        plt.title('Autoformer: Kısmi Otokorelasyon Fonksiyonu\n(Partial Autocorrelation Function)', fontsize=11, pad=10)
        plt.legend(fontsize=9)
        plt.grid(True, alpha=0.3)
    except Exception as e:
        plt.text(0.5, 0.5, f'PACF Hesaplanamadı\n{str(e)}', ha='center', va='center', transform=plt.gca().transAxes)
    
    # 9. Error Metrics Summary
    plt.subplot(3, 3, 9)
    plt.axis('off')
    
    # Calculate additional metrics
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals**2))
    mape = np.mean(np.abs(residuals / (targets + 1e-8))) * 100
    
    # Create metrics text
    metrics_text = f"""
    AUTOFORMER PERFORMANS METRİKLERİ
    (Autoformer Performance Metrics)
    
    MAE: {mae:.4f}
    RMSE: {rmse:.4f}
    MAPE: {mape:.2f}%
    
    Korelasyon: {corr:.4f}
    R²: {np.corrcoef(targets, predictions)[0,1]**2:.4f}
    
    ARTIK DEĞERLERİN ÖZETİ
    (Residuals Summary)
    
    Ortalama: {np.mean(residuals):.4f}
    Std. Sapma: {np.std(residuals):.4f}
    Medyan: {np.median(residuals):.4f}
    
    Skewness: {stats.skew(residuals):.4f}
    Kurtosis: {stats.kurtosis(residuals):.4f}
    
    Jarque-Bera Test:
    JB İstatistik: {stats.jarque_bera(residuals)[0]:.4f}
    p-değer: {stats.jarque_bera(residuals)[1]:.4f}
    """
    
    plt.text(0.1, 0.9, metrics_text, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout(pad=3.0)
    plt.savefig(os.path.join(results_dir, 'autoformer_time_series_analysis_test.png'), 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Autoformer zaman serisi analiz grafikleri {results_dir} klasörüne kaydedildi:")
    print("- autoformer_time_series_analysis_test.png")

def train_model(model, train_loader, val_loader, target_transformed, target_scaler):
    """Train the Autoformer model"""
    criterion = custom_loss
    best_val_loss = float('inf')
    best_model = None
    patience_counter = 0
    
    # Lists to store losses for plotting
    train_losses = []
    val_losses = []
    val_maes = []
    learning_rates = []
    
    # Initialize EMA
    ema = EMA(model, decay=0.999)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.99),
        eps=1e-8
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=num_epochs,
        steps_per_epoch=len(train_loader) // accumulation_steps + 1,
        pct_start=0.3,
        anneal_strategy='cos',
        final_div_factor=1e4,
        div_factor=25.0
    )
    
    print("\nAutoformer Training Progress:")
    print("=" * 80)
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Val MAE':>12} {'LR':>10}")
    print("-" * 80)
    
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        optimizer.zero_grad(set_to_none=True)
        
        pbar = tqdm(train_loader, desc=f"Autoformer Epoch {epoch+1}/{num_epochs}", leave=False)
        for batch_idx, (X_dynamic, X_static, y) in enumerate(pbar):
            X_dynamic, X_static, y = X_dynamic.to(device), X_static.to(device), y.to(device)
            
            # Forward pass - disable autocast for Autoformer to avoid FFT issues
            outputs = model(X_dynamic, X_static)
            loss = criterion(outputs, y) / accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update()
            
            train_loss += loss.item() * accumulation_steps
            pbar.set_postfix({'loss': loss.item() * accumulation_steps, 'lr': scheduler.get_last_lr()[0]})
        
        # Calculate average training loss
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation with EMA
        ema.apply_shadow()
        val_metrics = evaluate_model(model, val_loader, target_transformed, target_scaler)
        ema.restore()
        
        val_loss = val_metrics['custom_loss']
        val_mae = val_metrics['mae']
        val_losses.append(val_loss)
        val_maes.append(val_mae)
        current_lr = scheduler.get_last_lr()[0]
        learning_rates.append(current_lr)
        
        # Print epoch summary
        print(f"{epoch+1:6d} {avg_train_loss:12.4f} {val_loss:12.4f} {val_mae:12.4f} {current_lr:10.2e}")
        
        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
    
    print("=" * 80)
    print(f"Autoformer training finished. Best validation loss: {best_val_loss:.4f}")
    
    # Save training curves
    epochs_range = range(1, len(train_losses) + 1)
    
    # Plot training curves
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(epochs_range, train_losses, 'b-', label='Training Loss', marker='o')
    plt.plot(epochs_range, val_losses, 'r-', label='Validation Loss', marker='s')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Autoformer: Training and Validation Loss')
    plt.legend()
    
    plt.subplot(1, 3, 2)
    plt.plot(epochs_range, val_maes, 'g-', label='Validation MAE', marker='o')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.title('Autoformer: Validation MAE')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.plot(epochs_range, learning_rates, 'c-', label='Learning Rate', marker='o')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Autoformer: Learning Rate Schedule')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'autoformer_training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'epoch': epochs_range,
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_mae': val_maes,
        'learning_rate': learning_rates
    })
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'autoformer_results.csv'), index=False)
    
    # Load best model
    if best_model is not None:
        model.load_state_dict(best_model)
    
    return model, best_val_loss

def main():
    """Main execution function for Autoformer"""
    print("Starting Autoformer Training...")
    print("=" * 50)
    
    # Load data
    train_loader, val_loader, test_loader, num_channels, target_transformed, target_scaler = load_data()
    
    # Get input dimensions from data
    x_sample, static_sample, _ = next(iter(train_loader))
    input_dim = x_sample.size(2)  # Features dimension
    static_dim = static_sample.size(1) - 1  # Exclude channel_id
    seq_len = x_sample.size(1)  # Sequence length
    
    print(f"Input dimensions: {input_dim}, Static dimensions: {static_dim}, Sequence length: {seq_len}")
    
    # Initialize Autoformer model
    model = Autoformer(
        input_dim=input_dim,
        static_dim=static_dim,
        num_channels=num_channels,
        d_model=d_model,
        n_heads=n_heads,
        n_encoder_layers=n_encoder_layers,
        dropout=dropout,
        seq_len=seq_len
    ).to(device)
    
    print(f"Autoformer model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Train model
    print("Training Autoformer model...")
    start_time = time.time()
    model, best_val_loss = train_model(model, train_loader, val_loader, target_transformed, target_scaler)
    training_time = time.time() - start_time
    print(f"Autoformer training completed in {training_time:.2f} seconds")
    
    # Evaluate on validation set
    print("\nEvaluating Autoformer on validation set...")
    val_metrics = evaluate_model(model, val_loader, target_transformed, target_scaler)
    print(f"Validation MAE: {val_metrics['mae']:.4f}")
    print(f"Validation RMSE: {val_metrics['rmse']:.4f}")
    print(f"Validation R²: {val_metrics['r2']:.4f}")
    print(f"Validation MAPE: {val_metrics['mape']:.4f}%")
    print(f"Validation SMAPE: {val_metrics['smape']:.4f}%")
    
    # Evaluate on test set
    print("\nEvaluating Autoformer on test set...")
    test_metrics = evaluate_model(model, test_loader, target_transformed, target_scaler)
    print(f"Test MAE: {test_metrics['mae']:.4f}")
    print(f"Test RMSE: {test_metrics['rmse']:.4f}")
    print(f"Test R²: {test_metrics['r2']:.4f}")
    print(f"Test MAPE: {test_metrics['mape']:.4f}%")
    print(f"Test SMAPE: {test_metrics['smape']:.4f}%")
    
    # Create comprehensive time series analysis plots
    create_time_series_plots(test_metrics, RESULTS_DIR)
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'architecture': {
            'input_dim': input_dim,
            'static_dim': static_dim,
            'num_channels': num_channels,
            'd_model': d_model,
            'n_heads': n_heads,
            'n_encoder_layers': n_encoder_layers,
            'dropout': dropout,
            'seq_len': seq_len
        },
        'target_scaler': target_scaler,
        'metrics': {
            'val': val_metrics,
            'test': test_metrics
        },
        'training_time': training_time
    }, os.path.join(RESULTS_DIR, 'best_autoformer_model.pth'))
    
    print(f"\nAutoformer model and results saved to {RESULTS_DIR}/")
    print("Files saved:")
    print("- best_autoformer_model.pth (model checkpoint)")
    print("- autoformer_results.csv (training metrics)")
    print("- autoformer_training_curves.png (training visualization)")
    print("- autoformer_time_series_analysis_test.png (test results)")

if __name__ == "__main__":
    main()
