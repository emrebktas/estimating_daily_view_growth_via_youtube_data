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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.stattools import acf, pacf
import seaborn as sns

# Configuration
PROCESSED_DIR = 'processed_data'
RESULTS_DIR = 'model_results'
os.makedirs(RESULTS_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Parameters from transformer_model.py
d_model = 128
n_heads = 4
dropout = 0.32
n_encoder_layers = 6
batch_size = 32
accumulation_steps = 4
learning_rate = 5e-5
weight_decay = 5e-3
early_stop_patience = 10
num_epochs = 80 # Reduced for quick training
gradient_clip = 1.0
huber_beta = 0.5

# FEDFormer parameters
moving_avg = 25

class MovingAvg(nn.Module):
    def __init__(self, kernel_size, stride):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x

class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

def custom_loss(pred, target, beta=huber_beta, alpha=0.5):
    huber = F.huber_loss(pred, target, reduction='none', delta=beta)
    epsilon = 1e-6
    scale = torch.clamp(torch.abs(target), min=epsilon, max=1e6)
    abs_diff = torch.abs(pred - target)
    rel_error = abs_diff / (scale + epsilon)
    symmetric_rel = 2.0 * abs_diff / (torch.abs(pred) + torch.abs(target) + epsilon)
    relative_term = torch.clamp(0.5 * (rel_error + symmetric_rel), max=10.0)
    return alpha * huber.mean() + (1 - alpha) * relative_term.mean()

class SimpleFEDFormer(nn.Module):
    def __init__(self, input_dim, static_dim, num_channels, d_model, n_heads, num_encoder_layers, dropout):
        super().__init__()
        self.d_model = d_model
        
        # Channel embedding
        self.channel_embedding = nn.Embedding(num_channels+1, d_model)
        
        # Static processing
        self.static_proj = nn.Linear(static_dim, d_model)
        
        # Dynamic processing
        self.dynamic_proj = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = nn.Parameter(torch.randn(1, 60, d_model))
        
        # Decomposition
        self.decomp = SeriesDecomp(moving_avg)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation=F.gelu,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )
        
        # Output layers
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model)
        )
        
        self.final_layer = nn.Linear(d_model, 1)
        
    def forward(self, x_dynamic, x_static):
        batch_size, seq_len, _ = x_dynamic.shape
        
        # Process features
        channel_ids = x_static[:, 0].long()
        channel_embed = self.channel_embedding(channel_ids)
        static_features = self.static_proj(x_static[:, 1:].float())
        static_features = static_features + channel_embed
        static_features = static_features.unsqueeze(1).expand(-1, seq_len, -1)
        
        dynamic_features = self.dynamic_proj(x_dynamic)
        features = dynamic_features + static_features
        
        # Add positional encoding
        features = features + self.pos_encoder[:, :seq_len, :]
        
        # Decomposition
        seasonal_part, trend_part = self.decomp(features)
        
        # Transformer
        transformer_out = self.transformer_encoder(seasonal_part)
        
        # Combine with trend
        out = transformer_out + trend_part
        
        # Output
        out = out[:, -1, :]  # Take last timestep
        out = self.output_proj(out)
        out = self.final_layer(out)
        
        return out.squeeze(-1)

def load_data():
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
    print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
    
    # Apply transformations
    def signed_log_transform(y):
        return np.sign(y) * np.log1p(np.abs(y))
    
    y_train_log = signed_log_transform(y_train)
    y_val_log = signed_log_transform(y_val)
    y_test_log = signed_log_transform(y_test)
    
    # Global scaling
    y_mean = np.mean(y_train_log)
    y_std = np.std(y_train_log)
    
    y_train_scaled = (y_train_log - y_mean) / (y_std + 1e-8)
    y_val_scaled = (y_val_log - y_mean) / (y_std + 1e-8)
    y_test_scaled = (y_test_log - y_mean) / (y_std + 1e-8)
    
    # Channel-wise scaling
    channel_stats = {}
    for channel in np.unique(X_static_train[:, 0]):
        mask = X_static_train[:, 0] == channel
        channel_data = y_train_scaled[mask]
        
        channel_mean = np.mean(channel_data)
        channel_std = max(np.std(channel_data), 0.1)
        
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
    
    target_scaler = {
        'global': {'mean': y_mean, 'std': y_std},
        'channel_stats': channel_stats
    }
    
    num_channels = int(np.max(np.concatenate([
        X_static_train[:, 0], X_static_val[:, 0], X_static_test[:, 0]
    ])))
    
    # Create tensors and loaders
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.FloatTensor(X_static_train),
        torch.FloatTensor(y_train_scaled)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.FloatTensor(X_static_val),
        torch.FloatTensor(y_val_scaled)
    )
    test_dataset = TensorDataset(
        torch.FloatTensor(X_test),
        torch.FloatTensor(X_static_test),
        torch.FloatTensor(y_test_scaled)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, num_channels, True, target_scaler

def inverse_transform_target(y, target_scaler, channel_ids=None):
    y_copy = y.copy()
    
    if channel_ids is not None and 'channel_stats' in target_scaler:
        for channel, stats in target_scaler['channel_stats'].items():
            mask = channel_ids == channel
            y_copy[mask] = y_copy[mask] * (stats['std'] + 1e-8) + stats['mean']
    
    y_copy = y_copy * target_scaler['global']['std'] + target_scaler['global']['mean']
    return np.sign(y_copy) * (np.exp(np.abs(y_copy)) - 1)

def evaluate_model(model, data_loader, target_scaler=None):
    model.eval()
    all_preds = []
    all_targets = []
    all_channel_ids = []
    running_loss = 0.0
    
    inference_start_time = time.time()
    
    with torch.no_grad():
        for X_dynamic, X_static, y in data_loader:
            X_dynamic, X_static, y = X_dynamic.to(device), X_static.to(device), y.to(device)
            outputs = model(X_dynamic, X_static)
            loss = custom_loss(outputs, y)
            running_loss += loss.item()
            all_preds.extend(outputs.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_channel_ids.extend(X_static[:, 0].cpu().numpy())
    
    inference_time = time.time() - inference_start_time
    
    predictions = np.array(all_preds)
    targets = np.array(all_targets)
    channel_ids = np.array(all_channel_ids)
    
    if target_scaler is not None:
        predictions = inverse_transform_target(predictions, target_scaler, channel_ids)
        targets = inverse_transform_target(targets, target_scaler, channel_ids)
    
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mean_squared_error(targets, predictions))
    mse = mean_squared_error(targets, predictions)
    r2 = r2_score(targets, predictions)
    
    # MAPE and SMAPE
    mask = targets != 0
    mape = np.mean(np.abs((targets[mask] - predictions[mask]) / targets[mask])) * 100 if np.any(mask) else 0
    smape = 100 * np.mean(2.0 * np.abs(predictions - targets) / (np.abs(targets) + np.abs(predictions) + 1e-8))
    
    return {
        'custom_loss': running_loss / len(data_loader),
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

def create_training_plots(train_losses, val_losses, val_maes, learning_rates, epochs_range):
    """Create comprehensive training plots"""
    plt.figure(figsize=(20, 15))
    
    # Training and Validation Loss
    plt.subplot(2, 2, 1)
    plt.plot(epochs_range, train_losses, 'b-', label='Training Loss', marker='o')
    plt.plot(epochs_range, val_losses, 'r-', label='Validation Loss', marker='s')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    
    # Validation MAE
    plt.subplot(2, 2, 2)
    plt.plot(epochs_range, val_maes, 'g-', label='Validation MAE', marker='o')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.title('Validation MAE vs Epoch')
    plt.legend()
    
    # Learning Rate
    plt.subplot(2, 2, 3)
    plt.plot(epochs_range, learning_rates, 'c-', label='Learning Rate', marker='o')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'simple_fedformer_training_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()

def create_time_series_analysis(predictions, targets, save_prefix='simple_fedformer'):
    """Create comprehensive time series analysis plots"""
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Simple FEDFormer - Time Series Analysis', fontsize=16)
    
    # 1. Actual vs Predicted Values
    ax1 = axes[0, 0]
    time_steps = range(len(targets))
    ax1.plot(time_steps, targets, 'b-', label='Actual Values', linewidth=1, alpha=0.8)
    ax1.plot(time_steps, predictions, 'r-', label='Predicted Values', linewidth=1, alpha=0.8)
    ax1.set_xlabel('Time Steps')
    ax1.set_ylabel('Values')
    ax1.set_title('Actual vs Predicted Values')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Scatter plot of Actual vs Predicted
    ax2 = axes[0, 1]
    ax2.scatter(targets, predictions, alpha=0.5)
    min_val = min(targets.min(), predictions.min())
    max_val = max(targets.max(), predictions.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    ax2.set_xlabel('Actual Values')
    ax2.set_ylabel('Predicted Values')
    ax2.set_title('Actual vs Predicted Scatter Plot')
    ax2.grid(True, alpha=0.3)
    
    # 3. Residuals over time
    residuals = targets - predictions
    ax3 = axes[0, 2]
    ax3.plot(time_steps, residuals, 'g-', linewidth=1)
    ax3.axhline(y=0, color='r', linestyle='--')
    ax3.set_xlabel('Time Steps')
    ax3.set_ylabel('Residuals')
    ax3.set_title('Residuals Over Time')
    ax3.grid(True, alpha=0.3)
    
    # 4. Residuals histogram
    ax4 = axes[1, 0]
    ax4.hist(residuals, bins=50, alpha=0.7, color='b')
    ax4.set_xlabel('Residuals')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Residuals Distribution')
    ax4.grid(True, alpha=0.3)
    
    # 5. ACF Plot
    ax5 = axes[1, 1]
    acf_values = acf(residuals, nlags=40)
    lags = range(len(acf_values))
    ax5.bar(lags, acf_values, alpha=0.7)
    ax5.axhline(y=0, color='black', linestyle='-')
    ax5.axhline(y=1.96/np.sqrt(len(residuals)), color='r', linestyle='--')
    ax5.axhline(y=-1.96/np.sqrt(len(residuals)), color='r', linestyle='--')
    ax5.set_xlabel('Lag')
    ax5.set_ylabel('ACF')
    ax5.set_title('Autocorrelation Function (ACF)')
    ax5.grid(True, alpha=0.3)
    
    # 6. PACF Plot
    ax6 = axes[1, 2]
    pacf_values = pacf(residuals, nlags=40)
    lags = range(len(pacf_values))
    ax6.bar(lags, pacf_values, alpha=0.7)
    ax6.axhline(y=0, color='black', linestyle='-')
    ax6.axhline(y=1.96/np.sqrt(len(residuals)), color='r', linestyle='--')
    ax6.axhline(y=-1.96/np.sqrt(len(residuals)), color='r', linestyle='--')
    ax6.set_xlabel('Lag')
    ax6.set_ylabel('PACF')
    ax6.set_title('Partial Autocorrelation Function (PACF)')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{save_prefix}_time_series_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()

def create_timing_plot(training_time, inference_time):
    """Create timing comparison plot"""
    plt.figure(figsize=(10, 6))
    times = [training_time, inference_time]
    labels = ['Training Time', 'Inference Time']
    
    plt.bar(labels, times, color=['blue', 'green'], alpha=0.7)
    plt.ylabel('Time (seconds)')
    plt.title('Simple FEDFormer - Training and Inference Time')
    
    # Add value labels on bars
    for i, v in enumerate(times):
        plt.text(i, v, f'{v:.2f}s', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'simple_fedformer_timing.png'), dpi=300, bbox_inches='tight')
    plt.close()

def train_model(model, train_loader, val_loader, target_scaler):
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
    
    print("\nSimple FEDFormer Training Progress:")
    print("=" * 70)
    print(f"{'Epoch':>6} {'Train Loss':>12} {'Val Loss':>12} {'Val MAE':>12}")
    print("-" * 70)
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        optimizer.zero_grad(set_to_none=True)
        
        for batch_idx, (X_dynamic, X_static, y) in enumerate(train_loader):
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
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation
        ema.apply_shadow()
        val_metrics = evaluate_model(model, val_loader, target_scaler)
        ema.restore()
        
        val_loss = val_metrics['custom_loss']
        val_mae = val_metrics['mae']
        val_losses.append(val_loss)
        val_maes.append(val_mae)
        current_lr = scheduler.get_last_lr()[0]
        learning_rates.append(current_lr)
        
        print(f"{epoch+1:6d} {avg_train_loss:12.4f} {val_loss:12.4f} {val_mae:12.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
    
    print("=" * 70)
    
    # Create training plots
    epochs_range = range(1, len(train_losses) + 1)
    create_training_plots(train_losses, val_losses, val_maes, learning_rates, epochs_range)
    
    # Save training metrics
    metrics_df = pd.DataFrame({
        'epoch': epochs_range,
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_mae': val_maes,
        'learning_rate': learning_rates
    })
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'simple_fedformer_training_metrics.csv'), index=False)
    
    if best_model is not None:
        model.load_state_dict(best_model)
    
    return model, best_val_loss

def main():
    print("=" * 60)
    print("SIMPLE FEDFORMER MODEL TRAINING")
    print("=" * 60)
    
    # Load data
    train_loader, val_loader, test_loader, num_channels, _, target_scaler = load_data()
    
    # Get dimensions
    x_sample, static_sample, _ = next(iter(train_loader))
    input_dim = x_sample.size(2)
    static_dim = static_sample.size(1) - 1
    
    # Initialize model
    model = SimpleFEDFormer(
        input_dim=input_dim,
        static_dim=static_dim,
        num_channels=num_channels,
        d_model=d_model,
        n_heads=n_heads,
        num_encoder_layers=n_encoder_layers,
        dropout=dropout
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Train
    start_time = time.time()
    model, _ = train_model(model, train_loader, val_loader, target_scaler)
    training_time = time.time() - start_time
    
    # Evaluate
    print("\nEvaluating...")
    val_metrics = evaluate_model(model, val_loader, target_scaler)
    
    test_start_time = time.time()
    test_metrics = evaluate_model(model, test_loader, target_scaler)
    inference_time = time.time() - test_start_time
    
    print(f"\nValidation - MAE: {val_metrics['mae']:.4f}, RMSE: {val_metrics['rmse']:.4f}, R²: {val_metrics['r2']:.4f}")
    print(f"Test - MAE: {test_metrics['mae']:.4f}, RMSE: {test_metrics['rmse']:.4f}, R²: {test_metrics['r2']:.4f}")
    
    # Create timing plot
    create_timing_plot(training_time, inference_time)
    
    # Create time series analysis plots
    create_time_series_analysis(
        predictions=test_metrics['predictions'],
        targets=test_metrics['targets']
    )
    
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
        'inference_time': inference_time
    }, os.path.join(RESULTS_DIR, 'simple_fedformer_model.pth'))
    
    print(f"\nModel saved. Training time: {training_time:.1f}s, Inference time: {inference_time:.1f}s")

if __name__ == "__main__":
    main() 