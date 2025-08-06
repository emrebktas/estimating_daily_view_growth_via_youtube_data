import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import time
import copy
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Config
PROCESSED_DIR = 'processed_data'
RESULTS_DIR = 'model_results'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Parameters
d_model = 128
n_heads = 4
dropout = 0.32
n_encoder_layers = 6
batch_size = 32
learning_rate = 5e-5
weight_decay = 5e-3
num_epochs = 10
gradient_clip = 1.0

class SeriesDecomp(nn.Module):
    def __init__(self, kernel_size=25):
        super().__init__()
        self.kernel_size = kernel_size
        
    def forward(self, x):
        # Simple moving average for trend
        padding = (self.kernel_size - 1) // 2
        front = x[:, :1, :].repeat(1, padding, 1)
        end = x[:, -1:, :].repeat(1, padding, 1)
        x_padded = torch.cat([front, x, end], dim=1)
        
        trend = F.avg_pool1d(x_padded.transpose(1, 2), 
                           kernel_size=self.kernel_size, 
                           stride=1, padding=0).transpose(1, 2)
        seasonal = x - trend
        return seasonal, trend

class SimpleFEDFormer(nn.Module):
    def __init__(self, input_dim, static_dim, num_channels, d_model, n_heads, n_layers, dropout):
        super().__init__()
        
        # Embeddings
        self.channel_embedding = nn.Embedding(num_channels+1, d_model)
        self.static_proj = nn.Linear(static_dim, d_model)
        self.dynamic_proj = nn.Linear(input_dim, d_model)
        
        # Decomposition
        self.decomp = SeriesDecomp()
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_model*4, dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
        
        # Output
        self.output = nn.Sequential(
            nn.Linear(d_model, d_model*2),
            nn.GELU(),
            nn.Linear(d_model*2, 1)
        )
        
    def forward(self, x_dynamic, x_static):
        batch_size, seq_len, _ = x_dynamic.shape
        
        # Process inputs
        channel_ids = x_static[:, 0].long()
        channel_embed = self.channel_embedding(channel_ids)
        static_feat = self.static_proj(x_static[:, 1:].float()) + channel_embed
        static_feat = static_feat.unsqueeze(1).expand(-1, seq_len, -1)
        
        dynamic_feat = self.dynamic_proj(x_dynamic)
        features = dynamic_feat + static_feat
        
        # Decomposition
        seasonal, trend = self.decomp(features)
        
        # Transform seasonal part
        out = self.transformer(seasonal)
        
        # Combine with trend
        out = out + trend
        
        # Final prediction
        return self.output(out[:, -1, :]).squeeze(-1)

def load_data():
    # Load data
    X_train = np.load(os.path.join(PROCESSED_DIR, 'X_train.npy'))
    y_train = np.load(os.path.join(PROCESSED_DIR, 'y_train.npy'))
    X_static_train = np.load(os.path.join(PROCESSED_DIR, 'X_static_train.npy'))
    
    X_val = np.load(os.path.join(PROCESSED_DIR, 'X_val.npy'))
    y_val = np.load(os.path.join(PROCESSED_DIR, 'y_val.npy'))
    X_static_val = np.load(os.path.join(PROCESSED_DIR, 'X_static_val.npy'))
    
    X_test = np.load(os.path.join(PROCESSED_DIR, 'X_test.npy'))
    y_test = np.load(os.path.join(PROCESSED_DIR, 'y_test.npy'))
    X_static_test = np.load(os.path.join(PROCESSED_DIR, 'X_static_test.npy'))
    
    # Simple preprocessing
    y_train_log = np.sign(y_train) * np.log1p(np.abs(y_train))
    y_val_log = np.sign(y_val) * np.log1p(np.abs(y_val))
    y_test_log = np.sign(y_test) * np.log1p(np.abs(y_test))
    
    y_mean = np.mean(y_train_log)
    y_std = np.std(y_train_log)
    
    y_train_scaled = (y_train_log - y_mean) / y_std
    y_val_scaled = (y_val_log - y_mean) / y_std
    y_test_scaled = (y_test_log - y_mean) / y_std
    
    # Channel stats for inverse transform
    channel_stats = {}
    for channel in np.unique(X_static_train[:, 0]):
        mask = X_static_train[:, 0] == channel
        channel_data = y_train_scaled[mask]
        channel_mean = np.mean(channel_data)
        channel_std = max(np.std(channel_data), 0.1)
        
        channel_stats[int(channel)] = {'mean': channel_mean, 'std': channel_std}
        
        y_train_scaled[mask] = (y_train_scaled[mask] - channel_mean) / channel_std
        
        mask_val = X_static_val[:, 0] == channel
        y_val_scaled[mask_val] = (y_val_scaled[mask_val] - channel_mean) / channel_std
        
        mask_test = X_static_test[:, 0] == channel
        y_test_scaled[mask_test] = (y_test_scaled[mask_test] - channel_mean) / channel_std
    
    target_scaler = {'global': {'mean': y_mean, 'std': y_std}, 'channel_stats': channel_stats}
    num_channels = int(np.max(X_static_train[:, 0]))
    
    # Create datasets
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(X_static_train), torch.FloatTensor(y_train_scaled)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(X_static_val), torch.FloatTensor(y_val_scaled)),
        batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(X_static_test), torch.FloatTensor(y_test_scaled)),
        batch_size=batch_size, shuffle=False
    )
    
    return train_loader, val_loader, test_loader, num_channels, target_scaler

def inverse_transform(y, target_scaler, channel_ids=None):
    y_copy = y.copy()
    
    if channel_ids is not None:
        for channel, stats in target_scaler['channel_stats'].items():
            mask = channel_ids == channel
            y_copy[mask] = y_copy[mask] * stats['std'] + stats['mean']
    
    y_copy = y_copy * target_scaler['global']['std'] + target_scaler['global']['mean']
    return np.sign(y_copy) * (np.exp(np.abs(y_copy)) - 1)

def evaluate(model, loader, target_scaler):
    model.eval()
    preds, targets, channel_ids = [], [], []
    
    start_time = time.time()
    with torch.no_grad():
        for X_dynamic, X_static, y in loader:
            X_dynamic, X_static, y = X_dynamic.to(device), X_static.to(device), y.to(device)
            pred = model(X_dynamic, X_static)
            preds.extend(pred.cpu().numpy())
            targets.extend(y.cpu().numpy())
            channel_ids.extend(X_static[:, 0].cpu().numpy())
    
    inference_time = time.time() - start_time
    
    preds = np.array(preds)
    targets = np.array(targets)
    channel_ids = np.array(channel_ids)
    
    # Inverse transform
    preds_orig = inverse_transform(preds, target_scaler, channel_ids)
    targets_orig = inverse_transform(targets, target_scaler, channel_ids)
    
    mae = mean_absolute_error(targets_orig, preds_orig)
    rmse = np.sqrt(mean_squared_error(targets_orig, preds_orig))
    mse = mean_squared_error(targets_orig, preds_orig)
    r2 = r2_score(targets_orig, preds_orig)
    
    mask = targets_orig != 0
    mape = np.mean(np.abs((targets_orig[mask] - preds_orig[mask]) / targets_orig[mask])) * 100 if np.any(mask) else 0
    smape = 100 * np.mean(2.0 * np.abs(preds_orig - targets_orig) / (np.abs(targets_orig) + np.abs(preds_orig) + 1e-8))
    
    return {
        'mae': mae, 'rmse': rmse, 'mse': mse, 'r2': r2, 'mape': mape, 'smape': smape,
        'predictions': preds_orig, 'targets': targets_orig, 'inference_time': inference_time
    }

def train_model(model, train_loader, val_loader, target_scaler):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, epochs=num_epochs, steps_per_epoch=len(train_loader))
    
    best_val_loss = float('inf')
    best_model = None
    
    train_losses, val_losses, val_maes = [], [], []
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        
        for X_dynamic, X_static, y in train_loader:
            X_dynamic, X_static, y = X_dynamic.to(device), X_static.to(device), y.to(device)
            
            optimizer.zero_grad()
            pred = model(X_dynamic, X_static)
            loss = F.mse_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            scheduler.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        val_metrics = evaluate(model, val_loader, target_scaler)
        val_loss = val_metrics['mae']  # Use MAE as validation metric
        val_losses.append(val_loss)
        val_maes.append(val_metrics['mae'])
        
        print(f"Epoch {epoch+1:2d}: Train Loss: {train_loss:.4f}, Val MAE: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = copy.deepcopy(model.state_dict())
    
    # Save training metrics
    pd.DataFrame({
        'epoch': range(1, len(train_losses) + 1),
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_mae': val_maes,
        'learning_rate': [scheduler.get_last_lr()[0]] * len(train_losses)
    }).to_csv(os.path.join(RESULTS_DIR, 'fedformer_training_metrics.csv'), index=False)
    
    if best_model:
        model.load_state_dict(best_model)
    
    return model

def main():
    print("Quick FEDFormer Training")
    print("=" * 40)
    
    # Load data
    train_loader, val_loader, test_loader, num_channels, target_scaler = load_data()
    
    # Get dimensions
    x_sample, static_sample, _ = next(iter(train_loader))
    input_dim = x_sample.size(2)
    static_dim = static_sample.size(1) - 1
    
    # Create model
    model = SimpleFEDFormer(
        input_dim, static_dim, num_channels, 
        d_model, n_heads, n_encoder_layers, dropout
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    start_time = time.time()
    model = train_model(model, train_loader, val_loader, target_scaler)
    training_time = time.time() - start_time
    
    # Evaluate
    val_metrics = evaluate(model, val_loader, target_scaler)
    test_metrics = evaluate(model, test_loader, target_scaler)
    
    print(f"\nResults:")
    print(f"Validation - MAE: {val_metrics['mae']:.2f}, RMSE: {val_metrics['rmse']:.2f}, R²: {val_metrics['r2']:.4f}")
    print(f"Test - MAE: {test_metrics['mae']:.2f}, RMSE: {test_metrics['rmse']:.2f}, R²: {test_metrics['r2']:.4f}")
    print(f"Training time: {training_time:.1f}s")
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'architecture': {
            'input_dim': input_dim, 'static_dim': static_dim, 'num_channels': num_channels,
            'd_model': d_model, 'n_heads': n_heads, 'num_encoder_layers': n_encoder_layers, 'dropout': dropout
        },
        'target_scaler': target_scaler,
        'metrics': {'val': val_metrics, 'test': test_metrics},
        'training_time': training_time, 'inference_time': test_metrics['inference_time']
    }, os.path.join(RESULTS_DIR, 'fedformer_model.pth'))
    
    print("Model saved!")

if __name__ == "__main__":
    main() 