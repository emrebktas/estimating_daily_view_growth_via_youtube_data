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
num_epochs = 80  # Reduced for quick training
gradient_clip = 1.0
huber_beta = 0.5

# Simplified FEDFormer parameters
moving_avg = 25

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

class SeriesDecomp(nn.Module):
    """Series decomposition block"""
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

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

class SimplifiedFEDFormerLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None, moving_avg=25, dropout=0.1):
        super(SimplifiedFEDFormerLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        
        # Standard multi-head attention
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        
        # Feed-forward network
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1, bias=False)
        
        # Decomposition layers
        self.decomp1 = SeriesDecomp(moving_avg)
        self.decomp2 = SeriesDecomp(moving_avg)
        
        self.dropout = nn.Dropout(dropout)
        self.activation = F.gelu

    def forward(self, x, attn_mask=None):
        # Self-attention
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)
        x, _ = self.decomp1(x)
        
        # Feed-forward
        y = x
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        res, _ = self.decomp2(x + y)
        return res, attn

class SimplifiedFEDFormer(nn.Module):
    def __init__(self, input_dim, static_dim, num_channels, d_model, n_heads, num_encoder_layers, dropout):
        super().__init__()
        self.d_model = d_model
        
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
        self.pos_encoder = PositionalEncoding(d_model)
        self.pos_dropout = nn.Dropout(dropout)
        
        # Encoder layers
        self.encoder_layers = nn.ModuleList([
            SimplifiedFEDFormerLayer(d_model, n_heads, d_model * 4, moving_avg, dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # Layer normalization
        self.norm = nn.LayerNorm(d_model)
        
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
        
        # Apply simplified FEDFormer encoder
        x = seasonal_part
        for layer in self.encoder_layers:
            x, _ = layer(x)
        
        x = self.norm(x)
        
        # Combine with trend
        out = x + trend_part
        
        # Output processing
        out = out[:, -1, :]  # Take last timestep
        out = self.output_proj(out)
        out = self.final_layer(out)
        
        return out.squeeze(-1)

# Load data function (same as other models)
def load_data():
    """Load preprocessed data"""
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
    """Create comprehensive time series analysis plots for Simplified FEDFormer"""
    targets = test_metrics['targets']
    predictions = test_metrics['predictions']
    residuals = targets - predictions
    
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Load training metrics
    try:
        metrics_df = pd.read_csv(os.path.join(results_dir, 'simplified_fedformer_training_metrics.csv'))
        epochs_range = metrics_df['epoch']
        train_losses = metrics_df['train_loss']
        val_losses = metrics_df['val_loss']
        
        # Create loss curves plot
        plt.figure(figsize=(12, 6))
        plt.plot(epochs_range, train_losses, 'b-', label='Training Loss', marker='o', markersize=4)
        plt.plot(epochs_range, val_losses, 'r-', label='Validation Loss', marker='s', markersize=4)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.title('Simplified FEDFormer: Training and Validation Loss Over Time', fontsize=14, pad=15)
        plt.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'simplified_fedformer_loss_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"Could not generate loss curves: {str(e)}")
    
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Scatter Plot: Predictions vs Actuals
    plt.subplot(3, 3, 1)
    plt.scatter(targets, predictions, alpha=0.6, s=20, color='blue', edgecolors='darkblue', linewidth=0.5)
    plt.plot([min(targets), max(targets)], [min(targets), max(targets)], 'r--', linewidth=2)
    plt.xlabel('Gerçek Değerler (Actual Values)', fontsize=10)
    plt.ylabel('Tahmin Değerleri (Predicted Values)', fontsize=10)
    plt.title('Simplified FEDFormer: Tahmin vs Gerçek Değerler\n(Predictions vs Actuals)', fontsize=11, pad=10)
    plt.grid(True, alpha=0.3)
    
    corr = np.corrcoef(targets, predictions)[0, 1]
    plt.text(0.05, 0.95, f'Korelasyon: {corr:.3f}', transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=9)
    
    # 2. Line Plot: Time Series
    plt.subplot(3, 3, 2)
    n_show = min(200, len(targets))
    time_indices = range(n_show)
    plt.plot(time_indices, targets[:n_show], 'b-', label='Gerçek Değerler', linewidth=1.5, alpha=0.8)
    plt.plot(time_indices, predictions[:n_show], 'r-', label='Tahmin Değerleri', linewidth=1.5, alpha=0.8)
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=10)
    plt.ylabel('Değerler (Values)', fontsize=10)
    plt.title(f'Simplified FEDFormer: Zaman Serisi Karşılaştırması\n(İlk {n_show} Gözlem)', fontsize=11, pad=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    # 3. Residuals vs Time
    plt.subplot(3, 3, 3)
    plt.plot(time_indices, residuals[:n_show], 'g-', linewidth=1, alpha=0.7)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8)
    plt.axhline(y=np.mean(residuals), color='orange', linestyle='--', alpha=0.8, label=f'Ortalama: {np.mean(residuals):.3f}')
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=10)
    plt.ylabel('Artık Değerler (Residuals)', fontsize=10)
    plt.title('Simplified FEDFormer: Artık Değerler - Zaman Grafiği\n(Residuals vs Time)', fontsize=11, pad=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    # Add remaining plots similar to other models...
    plt.tight_layout(pad=3.0)
    plt.savefig(os.path.join(results_dir, 'simplified_fedformer_comprehensive_analysis.png'), 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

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
    """Train the Simplified FEDFormer model"""
    criterion = custom_loss
    best_val_loss = float('inf')
    best_model = None
    patience_counter = 0
    
    train_losses = []
    val_losses = []
    val_maes = []
    learning_rates = []
    
    ema = EMA(model, decay=0.999)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.99),
        eps=1e-8
    )
    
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
    
    print("\nSimplified FEDFormer Training Progress:")
    print("=" * 80)
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Val MAE':>12} {'LR':>10}")
    print("-" * 80)
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        optimizer.zero_grad(set_to_none=True)
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        for batch_idx, (X_dynamic, X_static, y) in enumerate(pbar):
            X_dynamic, X_static, y = X_dynamic.to(device), X_static.to(device), y.to(device)
            
            with torch.amp.autocast('cuda') if torch.cuda.is_available() else nullcontext():
                outputs = model(X_dynamic, X_static)
                loss = criterion(outputs, y) / accumulation_steps
            
            loss.backward()
            
            if (batch_idx + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update()
            
            train_loss += loss.item() * accumulation_steps
            pbar.set_postfix({'loss': loss.item() * accumulation_steps, 'lr': scheduler.get_last_lr()[0]})
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        ema.apply_shadow()
        val_metrics = evaluate_model(model, val_loader, target_transformed, target_scaler)
        ema.restore()
        
        val_loss = val_metrics['custom_loss']
        val_mae = val_metrics['mae']
        val_losses.append(val_loss)
        val_maes.append(val_mae)
        current_lr = scheduler.get_last_lr()[0]
        learning_rates.append(current_lr)
        
        print(f"{epoch+1:6d} {avg_train_loss:12.4f} {val_loss:12.4f} {val_mae:12.4f} {current_lr:10.2e}")
        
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
    
    # Save training metrics
    epochs_range = range(1, len(train_losses) + 1)
    metrics_df = pd.DataFrame({
        'epoch': epochs_range,
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_mae': val_maes,
        'learning_rate': learning_rates
    })
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'simplified_fedformer_training_metrics.csv'), index=False)
    
    if best_model is not None:
        model.load_state_dict(best_model)
    
    return model, best_val_loss

def main():
    """Main execution function"""
    print("=" * 60)
    print("SIMPLIFIED FEDFORMER MODEL TRAINING AND EVALUATION")
    print("=" * 60)
    
    # Load data
    train_loader, val_loader, test_loader, num_channels, target_transformed, target_scaler = load_data()
    
    # Get input dimensions
    x_sample, static_sample, _ = next(iter(train_loader))
    input_dim = x_sample.size(2)
    static_dim = static_sample.size(1) - 1
    
    # Initialize model
    model = SimplifiedFEDFormer(
        input_dim=input_dim,
        static_dim=static_dim,
        num_channels=num_channels,
        d_model=d_model,
        n_heads=n_heads,
        num_encoder_layers=n_encoder_layers,
        dropout=dropout
    ).to(device)
    
    print(f"Simplified FEDFormer model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Train model
    print("Training Simplified FEDFormer model...")
    start_time = time.time()
    model, best_val_loss = train_model(model, train_loader, val_loader, target_transformed, target_scaler)
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")
    
    # Evaluate on validation set
    print("\nEvaluating Simplified FEDFormer on validation set...")
    val_metrics = evaluate_model(model, val_loader, target_transformed, target_scaler)
    print(f"Validation MAE: {val_metrics['mae']:.4f}")
    print(f"Validation RMSE: {val_metrics['rmse']:.4f}")
    print(f"Validation MSE: {val_metrics['mse']:.4f}")
    print(f"Validation R²: {val_metrics['r2']:.4f}")
    print(f"Validation MAPE: {val_metrics['mape']:.4f}%")
    print(f"Validation SMAPE: {val_metrics['smape']:.4f}%")
    
    # Evaluate on test set
    print("\nEvaluating Simplified FEDFormer on test set...")
    test_metrics = evaluate_model(model, test_loader, target_transformed, target_scaler)
    print(f"Test MAE: {test_metrics['mae']:.4f}")
    print(f"Test RMSE: {test_metrics['rmse']:.4f}")
    print(f"Test MSE: {test_metrics['mse']:.4f}")
    print(f"Test R²: {test_metrics['r2']:.4f}")
    print(f"Test MAPE: {test_metrics['mape']:.4f}%")
    print(f"Test SMAPE: {test_metrics['smape']:.4f}%")
    
    # Performance timing summary
    print("\n" + "=" * 60)
    print("SIMPLIFIED FEDFORMER PERFORMANCE TIMING SUMMARY")
    print("=" * 60)
    print(f"Training Time: {training_time:.2f} seconds")
    print(f"Inference Time (Test Set): {test_metrics['inference_time']:.4f} seconds")
    print(f"Inference Time per Sample: {test_metrics['inference_time']/len(test_loader.dataset):.6f} seconds")
    print("=" * 60)
    
    # Create plots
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
            'dropout': dropout
        },
        'target_scaler': target_scaler,
        'metrics': {
            'val': val_metrics,
            'test': test_metrics
        },
        'training_time': training_time,
        'inference_time': test_metrics['inference_time']
    }, os.path.join(RESULTS_DIR, 'simplified_fedformer_model.pth'))
    
    print(f"Simplified FEDFormer model and results saved to {RESULTS_DIR}/")
    
    # Summary
    print("\n" + "=" * 60)
    print("FINAL SIMPLIFIED FEDFORMER MODEL METRICS SUMMARY")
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