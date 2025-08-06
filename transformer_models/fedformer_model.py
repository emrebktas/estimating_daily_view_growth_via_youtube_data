import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('Agg')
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Constants - Same as transformer_model.py
PROCESSED_DIR = 'processed_data'
RESULTS_DIR = 'model_results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model parameters - Same as transformer_model.py
d_model = 128
n_heads = 4
dropout = 0.32
stochastic_depth_rate = 0.1
n_encoder_layers = 6
batch_size = 32
accumulation_steps = 4
learning_rate = 5e-5
weight_decay = 5e-3
early_stop_patience = 10
num_epochs = 80
gradient_clip = 1.0
huber_beta = 0.5

# FEDFormer specific parameters
modes = 32  # Top-k frequencies to keep
mode_select = 'random'  # Mode selection method
version = 'Fourier'  # Fourier or Wavelets
moving_avg = 25  # Moving average window size 

class SeriesDecomp(nn.Module):
    """Series decomposition block"""
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class MovingAvg(nn.Module):
    """Moving average block to highlight the trend of time series"""
    def __init__(self, kernel_size, stride):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # Padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x

class FourierBlock(nn.Module):
    def __init__(self, in_channels, out_channels, seq_len, modes=0, mode_select='random'):
        super(FourierBlock, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes
        self.mode_select = mode_select

        if self.mode_select == 'random':
            self.index = list(range(0, self.modes1))
        elif self.mode_select == 'low':
            self.index = list(range(0, self.modes1))

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, len(self.index), dtype=torch.cfloat))

    def forward(self, q, k, v, attn_mask=None):
        # size = [B, L, H, E]
        B, L, H, E = q.shape
        x = q.permute(0, 2, 3, 1)  # [B, H, E, L]
        
        # Compute Fourier coefficients up to factor of e^(- something constant)
        x_ft = torch.fft.rfft(x, dim=-1)
        
        # Multiply relevant Fourier modes
        out_ft = torch.zeros(B, H, E, L//2 + 1, dtype=torch.cfloat, device=x.device)
        for wi, i in enumerate(self.index):
            if i >= x_ft.shape[3]:
                break
            out_ft[:, :, :, i] = torch.einsum('bhi,io->bho', x_ft[:, :, :, i], self.weights1[:, :, wi])

        # Return to physical space
        x = torch.fft.irfft(out_ft, n=L, dim=-1)
        return x.permute(0, 3, 1, 2)  # [B, L, H, E]

class MultiWaveletTransform(nn.Module):
    """
    1D Multiwavelet block.
    """
    def __init__(self, ich=1, L=1, base='legendre', mode='symmetric', activation='tanh'):
        super(MultiWaveletTransform, self).__init__()
        self.mode = mode
        self.width = L
        self.activation = activation

        self.base = base
        __all__ = ['legendre', 'chebyshev', 'haar', 'daubechies']

        if base not in __all__:
            raise Exception('{} filter is not supported.'.format(base))

        if base == 'legendre':  # Legendre polynomials
            if L == 1:
                self.phi = np.array([1.])
                self.psi = np.array([-1., 1.])
            elif L == 2:
                self.phi = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
                self.psi = np.array([[-1., -1.], [1., -1.]]) / np.sqrt(2)
            elif L == 3:
                self.phi = np.array([[1., 1., 1.], [1., 0., -1.], [1., -2., 1.]]) / np.sqrt(3)
                self.psi = np.array([[-1., -1., -1.], [1., 0., -1.], [-1., 2., -1.]]) / np.sqrt(3)

        self.phi_tensor = torch.tensor(self.phi, dtype=torch.float)
        self.psi_tensor = torch.tensor(self.psi, dtype=torch.float)

        if ich == 1:
            self.phi_tensor = self.phi_tensor.unsqueeze(2).unsqueeze(1)
            self.psi_tensor = self.psi_tensor.unsqueeze(2).unsqueeze(1)
        else:
            self.phi_tensor = self.phi_tensor.unsqueeze(2).expand(-1, ich, -1)
            self.psi_tensor = self.psi_tensor.unsqueeze(2).expand(-1, ich, -1)

    def forward(self, q, k, v, attn_mask=None):
        B, L, H, E = q.shape
        
        # Simplified wavelet transform
        phi = self.phi_tensor.to(q.device)
        psi = self.psi_tensor.to(q.device)
        
        # Apply convolution-like operation
        q_pad = F.pad(q, (0, 0, 0, 0, 1, 1))  # Pad sequence length
        k_pad = F.pad(k, (0, 0, 0, 0, 1, 1))
        v_pad = F.pad(v, (0, 0, 0, 0, 1, 1))
        
        # Simple implementation: apply a linear transformation
        return q 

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
        random_tensor.floor_()
        return x.div(keep_rate) * random_tensor

def custom_loss(pred, target, beta=huber_beta, alpha=0.5):
    """Custom loss combining Huber with relative error component"""
    huber = F.huber_loss(pred, target, reduction='none', delta=beta)

    epsilon = 1e-6
    scale = torch.clamp(torch.abs(target), min=epsilon, max=1e6)
    abs_diff = torch.abs(pred - target)
    rel_error = abs_diff / (scale + epsilon)

    symmetric_rel = 2.0 * abs_diff / (torch.abs(pred) + torch.abs(target) + epsilon)
    relative_term = torch.clamp(0.5 * (rel_error + symmetric_rel), max=10.0)

    return alpha * huber.mean() + (1 - alpha) * relative_term.mean()

class FEDFormerLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, moving_avg=25, dropout=0.1, activation="relu"):
        super(FEDFormerLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1, bias=False)
        self.decomp1 = SeriesDecomp(moving_avg)
        self.decomp2 = SeriesDecomp(moving_avg)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        # Reshape x for multi-head attention: [B, L, d_model] -> [B, L, n_heads, d_head]
        B, L, d_model = x.shape
        n_heads = 8  # Default number of heads
        d_head = d_model // n_heads
        
        # Reshape for attention computation
        x_reshaped = x.view(B, L, n_heads, d_head)
        
        new_x, attn = self.attention(
            x_reshaped, x_reshaped, x_reshaped,
            attn_mask=attn_mask
        )
        
        # Reshape back to [B, L, d_model]
        new_x = new_x.view(B, L, d_model)
        
        x = x + self.dropout(new_x)
        x, _ = self.decomp1(x)
        
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        res, _ = self.decomp2(x + y)
        return res, attn

class FEDFormerEncoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super(FEDFormerEncoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        attns = []
        for attn_layer in self.attn_layers:
            x, attn = attn_layer(x, attn_mask=attn_mask)
            attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns 

class FourierCrossAttention(nn.Module):
    def __init__(self, in_channels, out_channels, seq_len_q, seq_len_kv, modes=16, mode_select='random', activation='tanh', policy=0):
        super(FourierCrossAttention, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes
        self.activation = activation
        
        # Apply FourierBlock
        self.fourier_block = FourierBlock(in_channels, out_channels, seq_len_q, modes, mode_select)
        
    def forward(self, q, k, v, attn_mask=None):
        B, L, H, E = q.shape
        xq = q.permute(0, 2, 3, 1)  # size = [B, H, E, L]
        xk = k.permute(0, 2, 3, 1)
        xv = v.permute(0, 2, 3, 1)
        
        # Apply Fourier Cross Attention
        out = self.fourier_block(q, k, v, attn_mask)
        
        return out, None

class MultiWaveletCross(nn.Module):
    def __init__(self, in_channels, out_channels, seq_len_q, seq_len_kv, modes=16, ich=1, base='legendre', activation='tanh'):
        super(MultiWaveletCross, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes
        self.activation = activation
        
        # Apply MultiWaveletTransform
        self.wavelet_block = MultiWaveletTransform(ich, L=1, base=base, activation=activation)
        
    def forward(self, q, k, v, attn_mask=None):
        return self.wavelet_block(q, k, v, attn_mask), None

class FEDFormer(nn.Module):
    def __init__(self, input_dim, static_dim, num_channels, d_model, n_heads, num_encoder_layers, 
                 dropout, version='Fourier', mode_select='random', modes=32, seq_len=60):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.version = version
        
        # Enhanced channel embedding
        self.channel_embedding = nn.Embedding(num_channels+1, d_model * 2)
        self.channel_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, elementwise_affine=True),
            nn.Dropout(dropout)
        )
        
        # Multi-scale static processing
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
        
        # Enhanced dynamic processing
        self.dynamic_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model, elementwise_affine=True)
            ) for _ in range(2)
        ])
        
        # Feature fusion
        self.fusion_layer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, elementwise_affine=True)
        )
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, seq_len)
        self.pos_dropout = nn.Dropout(dropout)
        
        # Encoder layers
        if version == 'Fourier':
            encoder_layers = [
                FEDFormerLayer(
                    FourierCrossAttention(d_model, d_model, seq_len, seq_len, modes, mode_select),
                    d_model, d_model * 4, moving_avg, dropout, activation="gelu"
                ) for _ in range(num_encoder_layers)
            ]
        else:  # Wavelets
            encoder_layers = [
                FEDFormerLayer(
                    MultiWaveletCross(d_model, d_model, seq_len, seq_len, modes, ich=d_model),
                    d_model, d_model * 4, moving_avg, dropout, activation="gelu"
                ) for _ in range(num_encoder_layers)
            ]
        
        self.encoder = FEDFormerEncoder(encoder_layers, norm_layer=nn.LayerNorm(d_model))
        
        # Decomposition
        self.decomp = SeriesDecomp(moving_avg)
        
        # Output processing
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model, elementwise_affine=True)
        )
        
        self.final_layer = nn.Linear(d_model, 1)
        
    def forward(self, x_dynamic, x_static):
        batch_size, seq_len, _ = x_dynamic.shape
        
        # Enhanced channel processing
        channel_ids = x_static[:, 0].long()
        channel_embed = self.channel_embedding(channel_ids)
        channel_embed = self.channel_proj(channel_embed)
        
        # Multi-scale static processing
        static_numeric = x_static[:, 1:].float()
        static_local = self.static_proj_local(static_numeric)
        static_global = self.static_proj_global(static_numeric)
        static_features = static_local + static_global + channel_embed
        
        # Expand static features
        static_features = static_features.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Multi-scale dynamic processing
        dynamic_features = []
        for proj in self.dynamic_proj:
            dynamic_features.append(proj(x_dynamic))
        
        # Feature fusion
        combined_dynamic = torch.cat(dynamic_features, dim=-1)
        dynamic_features = self.fusion_layer(combined_dynamic)
        
        # Combine static and dynamic
        features = dynamic_features + static_features
        
        # Apply positional encoding
        features = self.pos_encoder(features)
        features = self.pos_dropout(features)
        
        # Decomposition
        seasonal_part, trend_part = self.decomp(features)
        
        # Apply FEDFormer encoder
        enc_out, attns = self.encoder(seasonal_part)
        
        # Combine with trend
        out = enc_out + trend_part
        
        # Output processing
        out = out[:, -1, :]  # Take last timestep
        out = self.output_proj(out)
        out = self.final_layer(out)
        
        return out.squeeze(-1) 

def load_data():
    """Load preprocessed data - Same as transformer_model.py"""
    print("Loading data...")
    
    X_train = np.load(os.path.join(PROCESSED_DIR, 'X_train.npy'))
    y_train = np.load(os.path.join(PROCESSED_DIR, 'y_train.npy'))
    X_static_train = np.load(os.path.join(PROCESSED_DIR, 'X_static_train.npy'))
    
    X_val = np.load(os.path.join(PROCESSED_DIR, 'X_val.npy'))
    y_val = np.load(os.path.join(PROCESSED_DIR, 'y_val.npy'))
    X_static_val = np.load(os.path.join(PROCESSED_DIR, 'X_static_val.npy'))
    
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
    
    # Channel-wise z-score scaling
    channel_stats = {}
    print("\nChannel-wise scaling statistics:")
    print("Channel ID | Sample Count | Mean     | Std Dev  | Original Std | Clipped")
    print("-" * 70)
    
    for channel in np.unique(X_static_train[:, 0]):
        mask = X_static_train[:, 0] == channel
        channel_data = y_train_scaled[mask]
        
        channel_mean = np.mean(channel_data)
        channel_std_orig = np.std(channel_data)
        channel_std = max(channel_std_orig, 0.1)
        
        channel_stats[int(channel)] = {
            'mean': channel_mean,
            'std': channel_std,
            'sample_count': np.sum(mask)
        }
        
        y_train_scaled[mask] = (y_train_scaled[mask] - channel_mean) / channel_std
        
        mask_val = X_static_val[:, 0] == channel
        y_val_scaled[mask_val] = (y_val_scaled[mask_val] - channel_mean) / channel_std
        
        mask_test = X_static_test[:, 0] == channel
        y_test_scaled[mask_test] = (y_test_scaled[mask_test] - channel_mean) / channel_std
        
        print(f"{int(channel):10d} | {np.sum(mask):11d} | {channel_mean:8.3f} | {channel_std:8.3f} | {channel_std_orig:11.3f} | {'*' if channel_std > channel_std_orig else ' '}")
    
    print("-" * 70)
    print("* indicates channels where std dev was clipped to minimum threshold (0.1)")
    
    target_scaler = {
        'global': {'mean': y_mean, 'std': y_std},
        'channel_stats': channel_stats
    }
    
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
    
    if channel_ids is not None and 'channel_stats' in target_scaler:
        for channel, stats in target_scaler['channel_stats'].items():
            mask = channel_ids == channel
            y_copy[mask] = y_copy[mask] * (stats['std'] + 1e-8) + stats['mean']
    
    y_copy = y_copy * target_scaler['global']['std'] + target_scaler['global']['mean']
    return np.sign(y_copy) * (np.exp(np.abs(y_copy)) - 1)

def evaluate_model(model, data_loader, target_transformed=False, target_scaler=None):
    """Evaluate model on the provided data loader"""
    model.eval()
    all_preds = []
    all_targets = []
    all_channel_ids = []
    running_loss = 0.0
    criterion = custom_loss
    
    inference_start_time = time.time()
    
    with torch.no_grad():
        for X_dynamic, X_static, y in data_loader:
            X_dynamic, X_static, y = X_dynamic.to(device), X_static.to(device), y.to(device)
            outputs = model(X_dynamic, X_static)
            loss = criterion(outputs, y)
            running_loss += loss.item()
            all_preds.extend(outputs.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_channel_ids.extend(X_static[:, 0].cpu().numpy())
    
    inference_time = time.time() - inference_start_time
    
    avg_custom_loss = running_loss / len(data_loader)
    
    predictions = np.array(all_preds)
    targets = np.array(all_targets)
    channel_ids = np.array(all_channel_ids)
    
    normalized_mae = mean_absolute_error(targets, predictions)
    normalized_rmse = np.sqrt(mean_squared_error(targets, predictions))
    normalized_r2 = r2_score(targets, predictions)
    
    if target_scaler is not None:
        predictions = inverse_transform_target(predictions, target_scaler, channel_ids)
        targets = inverse_transform_target(targets, target_scaler, channel_ids)
    
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    mse = mean_squared_error(targets, predictions)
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
        'mse': mse,
        'r2': r2,
        'mape': mape,
        'smape': smape,
        'predictions': predictions,
        'targets': targets,
        'inference_time': inference_time
    } 

def create_time_series_plots(test_metrics, results_dir):
    """Create comprehensive time series analysis plots for FEDFormer"""
    targets = test_metrics['targets']
    predictions = test_metrics['predictions']
    residuals = targets - predictions
    
    plt.style.use('default')
    sns.set_palette("husl")
    
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Scatter Plot: Predictions vs Actuals
    plt.subplot(3, 3, 1)
    plt.scatter(targets, predictions, alpha=0.6, s=20, color='blue', edgecolors='darkblue', linewidth=0.5)
    plt.plot([min(targets), max(targets)], [min(targets), max(targets)], 'r--', linewidth=2)
    plt.xlabel('Gerçek Değerler (Actual Values)', fontsize=10)
    plt.ylabel('Tahmin Değerleri (Predicted Values)', fontsize=10)
    plt.title('FEDFormer: Tahmin vs Gerçek Değerler\n(Predictions vs Actuals)', fontsize=11, pad=10)
    plt.grid(True, alpha=0.3)
    
    corr = np.corrcoef(targets, predictions)[0, 1]
    plt.text(0.05, 0.95, f'Korelasyon: {corr:.3f}', transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=9)
    
    # 2. Line Plot: Time Series - Actual vs Predicted
    plt.subplot(3, 3, 2)
    n_show = min(200, len(targets))
    time_indices = range(n_show)
    plt.plot(time_indices, targets[:n_show], 'b-', label='Gerçek Değerler', linewidth=1.5, alpha=0.8)
    plt.plot(time_indices, predictions[:n_show], 'r-', label='Tahmin Değerleri', linewidth=1.5, alpha=0.8)
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=10)
    plt.ylabel('Değerler (Values)', fontsize=10)
    plt.title(f'FEDFormer: Zaman Serisi Karşılaştırması\n(İlk {n_show} Gözlem)', fontsize=11, pad=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    # 3. Residuals vs Time
    plt.subplot(3, 3, 3)
    plt.plot(time_indices, residuals[:n_show], 'g-', linewidth=1, alpha=0.7)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8)
    plt.axhline(y=np.mean(residuals), color='orange', linestyle='--', alpha=0.8, label=f'Ortalama: {np.mean(residuals):.3f}')
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=10)
    plt.ylabel('Artık Değerler (Residuals)', fontsize=10)
    plt.title('FEDFormer: Artık Değerler - Zaman Grafiği\n(Residuals vs Time)', fontsize=11, pad=10)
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
    plt.title('FEDFormer: Artık Değerlerin Dağılımı\n(Residuals Distribution)', fontsize=11, pad=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    # 5. Q-Q Plot for Residuals
    plt.subplot(3, 3, 5)
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title('FEDFormer: Q-Q Plot (Normallik Testi)\n(Normality Test)', fontsize=11, pad=10)
    plt.xlabel('Teorik Kantiller (Theoretical Quantiles)', fontsize=10)
    plt.ylabel('Gözlem Kantilleri (Sample Quantiles)', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # 6. Residuals vs Fitted Values
    plt.subplot(3, 3, 6)
    plt.scatter(predictions, residuals, alpha=0.6, s=20, color='purple', edgecolors='darkviolet', linewidth=0.5)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8)
    plt.xlabel('Tahmin Değerleri (Fitted Values)', fontsize=10)
    plt.ylabel('Artık Değerler (Residuals)', fontsize=10)
    plt.title('FEDFormer: Artık vs Tahmin Değerleri\n(Residuals vs Fitted)', fontsize=11, pad=10)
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
        plt.title('FEDFormer: Otokorelasyon Fonksiyonu\n(Autocorrelation Function)', fontsize=11, pad=10)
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
        plt.title('FEDFormer: Kısmi Otokorelasyon Fonksiyonu\n(Partial Autocorrelation Function)', fontsize=11, pad=10)
        plt.legend(fontsize=9)
        plt.grid(True, alpha=0.3)
    except Exception as e:
        plt.text(0.5, 0.5, f'PACF Hesaplanamadı\n{str(e)}', ha='center', va='center', transform=plt.gca().transAxes)
    
    # 9. Error Metrics Summary
    plt.subplot(3, 3, 9)
    plt.axis('off')
    
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals**2))
    mse = np.mean(residuals**2)
    mape = np.mean(np.abs(residuals / (targets + 1e-8))) * 100
    
    metrics_text = f"""
    FEDFORMER MODELİ PERFORMANSI
    (FEDFormer Model Performance)
    
    MAE: {mae:.4f}
    RMSE: {rmse:.4f}
    MSE: {mse:.4f}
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
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    plt.tight_layout(pad=3.0)
    plt.savefig(os.path.join(results_dir, 'fedformer_comprehensive_time_series_analysis.png'), 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # Individual plots
    # ACF Plot
    plt.figure(figsize=(12, 6))
    try:
        max_lags = min(40, len(residuals) // 4)
        plot_acf(residuals, lags=max_lags, alpha=0.05, title='FEDFormer: Otokorelasyon Fonksiyonu (ACF)')
        plt.xlabel('Gecikme (Lag)', fontsize=12)
        plt.ylabel('Otokorelasyon', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'fedformer_acf_plot.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"FEDFormer ACF plot could not be generated: {e}")
    
    # PACF Plot
    plt.figure(figsize=(12, 6))
    try:
        max_lags = min(20, len(residuals) // 8)
        plot_pacf(residuals, lags=max_lags, alpha=0.05, title='FEDFormer: Kısmi Otokorelasyon Fonksiyonu (PACF)')
        plt.xlabel('Gecikme (Lag)', fontsize=12)
        plt.ylabel('Kısmi Otokorelasyon', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'fedformer_pacf_plot.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"FEDFormer PACF plot could not be generated: {e}")
    
    # Detailed time series comparison
    plt.figure(figsize=(15, 8))
    n_show_extended = min(500, len(targets))
    time_indices = range(n_show_extended)
    
    plt.subplot(2, 1, 1)
    plt.plot(time_indices, targets[:n_show_extended], 'b-', label='Gerçek Değerler', linewidth=1, alpha=0.8)
    plt.plot(time_indices, predictions[:n_show_extended], 'r-', label='Tahmin Değerleri', linewidth=1, alpha=0.8)
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=12)
    plt.ylabel('Değerler (Values)', fontsize=12)
    plt.title(f'FEDFormer: Detaylı Zaman Serisi Karşılaştırması (İlk {n_show_extended} Gözlem)', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 1, 2)
    plt.plot(time_indices, residuals[:n_show_extended], 'g-', linewidth=1, alpha=0.7, label='Artık Değerler')
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8, label='Sıfır Çizgisi')
    plt.axhline(y=np.mean(residuals), color='orange', linestyle='--', alpha=0.8, 
                label=f'Ortalama: {np.mean(residuals):.3f}')
    plt.fill_between(time_indices, 
                     residuals[:n_show_extended] - np.std(residuals), 
                     residuals[:n_show_extended] + np.std(residuals), 
                     alpha=0.2, color='green', label='±1 Std. Sapma')
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=12)
    plt.ylabel('Artık Değerler (Residuals)', fontsize=12)
    plt.title('FEDFormer: Artık Değerlerin Zaman İçindeki Değişimi', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'fedformer_detailed_time_series_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"FEDFormer zaman serisi analiz grafikleri {results_dir} klasörüne kaydedildi:")
    print("- fedformer_comprehensive_time_series_analysis.png (Ana analiz)")
    print("- fedformer_acf_plot.png (Otokorelasyon)")
    print("- fedformer_pacf_plot.png (Kısmi Otokorelasyon)")
    print("- fedformer_detailed_time_series_comparison.png (Detaylı karşılaştırma)")

class EMA:
    """Exponential Moving Average for model parameters"""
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

def train_model(model, train_loader, val_loader, target_transformed, target_scaler):
    """Train the FEDFormer model"""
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
    
    # Optimizer with gradient clipping
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.99),
        eps=1e-8
    )
    
    # Learning rate scheduler with cosine warmup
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
    
    print("\nFEDFormer Training Progress:")
    print("=" * 80)
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Val MAE':>12} {'LR':>10}")
    print("-" * 80)
    
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        optimizer.zero_grad(set_to_none=True)
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        for batch_idx, (X_dynamic, X_static, y) in enumerate(pbar):
            X_dynamic, X_static, y = X_dynamic.to(device), X_static.to(device), y.to(device)
            
            # Forward pass with mixed precision
            with torch.amp.autocast('cuda') if torch.cuda.is_available() else nullcontext():
                outputs = model(X_dynamic, X_static)
                loss = criterion(outputs, y) / accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Gradient accumulation
            if (batch_idx + 1) % accumulation_steps == 0:
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                
                # Update EMA
                ema.update()
            
            train_loss += loss.item() * accumulation_steps
            pbar.set_postfix({'loss': loss.item() * accumulation_steps, 'lr': scheduler.get_last_lr()[0]})
        
        # Calculate average training loss for the epoch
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
    print(f"Training finished. Best validation loss: {best_val_loss:.4f}")
    
    # Save training curves
    epochs_range = range(1, len(train_losses) + 1)
    
    # Plot training vs validation loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, train_losses, 'b-', label='Training Loss', marker='o')
    plt.plot(epochs_range, val_losses, 'r-', label='Validation Loss', marker='s')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('FEDFormer: Training and Validation Loss Over Time', fontsize=14, pad=15)
    plt.legend(fontsize=10)
    plt.xticks(epochs_range)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'fedformer_loss_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot validation MAE
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, val_maes, 'g-', label='Validation MAE', marker='o')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MAE', fontsize=12)
    plt.title('FEDFormer: Validation MAE Over Time', fontsize=14, pad=15)
    plt.legend(fontsize=10)
    plt.xticks(epochs_range)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'fedformer_mae_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot learning rate
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, learning_rates, 'c-', label='Learning Rate', marker='o')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Learning Rate', fontsize=12)
    plt.title('FEDFormer: Learning Rate Schedule', fontsize=14, pad=15)
    plt.legend(fontsize=10)
    plt.xticks(epochs_range)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'fedformer_lr_schedule.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'epoch': epochs_range,
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_mae': val_maes,
        'learning_rate': learning_rates
    })
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'fedformer_training_metrics.csv'), index=False)
    
    # Load best model
    if best_model is not None:
        model.load_state_dict(best_model)
    
    return model, best_val_loss

def main():
    """Main execution function"""
    print("=" * 60)
    print("FEDFORMER MODEL TRAINING AND EVALUATION")
    print("=" * 60)
    
    # Load data
    train_loader, val_loader, test_loader, num_channels, target_transformed, target_scaler = load_data()
    
    # Get input dimensions from data
    x_sample, static_sample, _ = next(iter(train_loader))
    input_dim = x_sample.size(2)  # Features dimension
    static_dim = static_sample.size(1) - 1  # Exclude channel_id
    seq_len = x_sample.size(1)  # Sequence length
    
    # Initialize model
    model = FEDFormer(
        input_dim=input_dim,
        static_dim=static_dim,
        num_channels=num_channels,
        d_model=d_model,
        n_heads=n_heads,
        num_encoder_layers=n_encoder_layers,
        dropout=dropout,
        version=version,
        mode_select=mode_select,
        modes=modes,
        seq_len=seq_len
    ).to(device)
    
    print(f"FEDFormer model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Train model
    print("Training FEDFormer model...")
    start_time = time.time()
    model, best_val_loss = train_model(model, train_loader, val_loader, target_transformed, target_scaler)
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")
    
    # Evaluate on validation set
    print("\nEvaluating FEDFormer on validation set...")
    val_metrics = evaluate_model(model, val_loader, target_transformed, target_scaler)
    print(f"Validation MAE: {val_metrics['mae']:.4f}")
    print(f"Validation RMSE: {val_metrics['rmse']:.4f}")
    print(f"Validation MSE: {val_metrics['mse']:.4f}")
    print(f"Validation R²: {val_metrics['r2']:.4f}")
    print(f"Validation MAPE: {val_metrics['mape']:.4f}%")
    print(f"Validation SMAPE: {val_metrics['smape']:.4f}%")
    
    # Evaluate on test set
    print("\nEvaluating FEDFormer on test set...")
    test_metrics = evaluate_model(model, test_loader, target_transformed, target_scaler)
    print(f"Test MAE: {test_metrics['mae']:.4f}")
    print(f"Test RMSE: {test_metrics['rmse']:.4f}")
    print(f"Test MSE: {test_metrics['mse']:.4f}")
    print(f"Test R²: {test_metrics['r2']:.4f}")
    print(f"Test MAPE: {test_metrics['mape']:.4f}%")
    print(f"Test SMAPE: {test_metrics['smape']:.4f}%")
    
    # Performance timing summary
    print("\n" + "=" * 60)
    print("FEDFORMER PERFORMANCE TIMING SUMMARY")
    print("=" * 60)
    print(f"Training Time: {training_time:.2f} seconds")
    print(f"Inference Time (Test Set): {test_metrics['inference_time']:.4f} seconds")
    print(f"Inference Time per Sample: {test_metrics['inference_time']/len(test_loader.dataset):.6f} seconds")
    print("=" * 60)
    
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
            'num_encoder_layers': n_encoder_layers,
            'dropout': dropout,
            'version': version,
            'mode_select': mode_select,
            'modes': modes,
            'seq_len': seq_len
        },
        'target_scaler': target_scaler,
        'metrics': {
            'val': val_metrics,
            'test': test_metrics
        },
        'training_time': training_time,
        'inference_time': test_metrics['inference_time']
    }, os.path.join(RESULTS_DIR, 'fedformer_model.pth'))
    
    print(f"FEDFormer model and results saved to {RESULTS_DIR}/")
    
    # Summary of all metrics
    print("\n" + "=" * 60)
    print("FINAL FEDFORMER MODEL METRICS SUMMARY")
    print("=" * 60)
    print("VALIDATION SET:")
    print(f"  MAE: {val_metrics['mae']:.6f}")
    print(f"  RMSE: {val_metrics['rmse']:.6f}")
    print(f"  MSE: {val_metrics['mse']:.6f}")
    print(f"  R²: {val_metrics['r2']:.6f}")
    print(f"  MAPE: {val_metrics['mape']:.4f}%")
    print(f"  SMAPE: {val_metrics['smape']:.4f}%")
    print()
    print("TEST SET:")
    print(f"  MAE: {test_metrics['mae']:.6f}")
    print(f"  RMSE: {test_metrics['rmse']:.6f}")
    print(f"  MSE: {test_metrics['mse']:.6f}")
    print(f"  R²: {test_metrics['r2']:.6f}")
    print(f"  MAPE: {test_metrics['mape']:.4f}%")
    print(f"  SMAPE: {test_metrics['smape']:.4f}%")
    print("=" * 60)

if __name__ == "__main__":
    main() 