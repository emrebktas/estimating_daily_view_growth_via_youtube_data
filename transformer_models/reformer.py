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
import random

# Constants - Same as Informer
PROCESSED_DIR = 'processed_data'
RESULTS_DIR = 'model_results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model parameters - Same as Informer
d_model = 256
n_heads = 8
dropout = 0.1
stochastic_depth_rate = 0.2
n_encoder_layers = 4
batch_size = 32
accumulation_steps = 4
learning_rate = 1e-4
weight_decay = 1e-4
early_stop_patience = 15
num_epochs = 1
gradient_clip = 1.0
huber_beta = 0.5

# Reformer specific parameters
n_buckets = 64  # Number of buckets for LSH
n_rounds = 4    # Number of hashing rounds
chunk_size = 64 # Chunk size for memory efficiency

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

def hash_vectors(vecs, n_buckets, n_rounds):
    """LSH hashing function"""
    batch_size, seq_len, d_model = vecs.shape
    
    # Create random projection vectors for each round
    random_rotations = torch.randn(n_rounds, d_model, n_buckets // 2, device=vecs.device, dtype=vecs.dtype)
    
    # Project vectors
    rotated_vecs = torch.einsum('bld,rdk->brlk', vecs, random_rotations)
    
    # Hash by taking sign and converting to bucket indices
    hash_codes = torch.where(rotated_vecs >= 0, 1, 0)
    
    # Convert binary codes to bucket indices
    powers_of_two = torch.arange(n_buckets // 2, device=vecs.device, dtype=torch.long)
    bucket_indices = torch.sum(hash_codes * (2 ** powers_of_two), dim=-1)
    
    return bucket_indices

def sort_by_buckets(x, bucket_indices):
    """Sort sequences by bucket assignments"""
    batch_size, n_rounds, seq_len = bucket_indices.shape
    
    # Use first round of hashing for sorting
    first_round_buckets = bucket_indices[:, 0, :]  # [batch_size, seq_len]
    
    # Sort indices
    sorted_indices = torch.argsort(first_round_buckets, dim=-1)
    
    # Apply sorting to input
    sorted_x = torch.gather(x, 1, sorted_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
    
    return sorted_x, sorted_indices

def unsort_by_buckets(x, sorted_indices):
    """Reverse the bucket sorting"""
    # Create inverse permutation
    inverse_indices = torch.argsort(sorted_indices, dim=-1)
    
    # Apply inverse sorting
    unsorted_x = torch.gather(x, 1, inverse_indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))
    
    return unsorted_x

class LSHAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_buckets=64, n_rounds=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_buckets = n_buckets
        self.n_rounds = n_rounds
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        
        # For smaller sequences, use standard attention
        if seq_len <= 64:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
            if mask is not None:
                scores.masked_fill_(mask, -1e9)
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            out = torch.matmul(attn_weights, v)
        else:
            # Use LSH attention for longer sequences
            # Flatten heads for hashing
            q_flat = q.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
            k_flat = k.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
            
            # Hash queries and keys
            q_buckets = hash_vectors(q_flat, self.n_buckets, self.n_rounds)
            k_buckets = hash_vectors(k_flat, self.n_buckets, self.n_rounds)
            
            # Sort by buckets (using first round)
            q_sorted, q_indices = sort_by_buckets(q.transpose(1, 2), q_buckets)
            k_sorted, k_indices = sort_by_buckets(k.transpose(1, 2), k_buckets)
            v_sorted, _ = sort_by_buckets(v.transpose(1, 2), k_buckets)
            
            # Reshape back for attention
            q_sorted = q_sorted.transpose(1, 2)
            k_sorted = k_sorted.transpose(1, 2)
            v_sorted = v_sorted.transpose(1, 2)
            
            # Apply chunked attention within sorted buckets
            out = self._chunked_attention(q_sorted, k_sorted, v_sorted)
            
            # Unsort the output
            out = out.transpose(1, 2)
            out = unsort_by_buckets(out, q_indices)
            out = out.transpose(1, 2)
        
        # Reshape and project output
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        out = self.out_proj(out)
        
        return out
    
    def _chunked_attention(self, q, k, v, chunk_size=64):
        """Apply attention in chunks for memory efficiency"""
        batch_size, n_heads, seq_len, d_head = q.shape
        
        # If sequence is small enough, use regular attention
        if seq_len <= chunk_size:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_head)
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            return torch.matmul(attn_weights, v)
        
        # Otherwise, process in chunks
        output = torch.zeros_like(q)
        
        for i in range(0, seq_len, chunk_size):
            end_i = min(i + chunk_size, seq_len)
            q_chunk = q[:, :, i:end_i, :]
            
            # Attend to a larger context window
            context_start = max(0, i - chunk_size // 2)
            context_end = min(seq_len, end_i + chunk_size // 2)
            
            k_context = k[:, :, context_start:context_end, :]
            v_context = v[:, :, context_start:context_end, :]
            
            scores = torch.matmul(q_chunk, k_context.transpose(-2, -1)) / math.sqrt(d_head)
            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            output[:, :, i:end_i, :] = torch.matmul(attn_weights, v_context)
        
        return output

class ReversibleBlock(nn.Module):
    """Reversible block for memory-efficient computation"""
    def __init__(self, f_block, g_block):
        super().__init__()
        self.f = f_block
        self.g = g_block

    def forward(self, x):
        x1, x2 = torch.chunk(x, 2, dim=-1)
        y1 = x1 + self.f(x2)
        y2 = x2 + self.g(y1)
        return torch.cat([y1, y2], dim=-1)

    def backward_pass(self, y, dy):
        """Custom backward pass for reversible computation"""
        y1, y2 = torch.chunk(y, 2, dim=-1)
        dy1, dy2 = torch.chunk(dy, 2, dim=-1)
        
        # Reconstruct x2, x1
        x2 = y2 - self.g(y1)
        x1 = y1 - self.f(x2)
        
        # Compute gradients
        with torch.enable_grad():
            y1_reconstructed = x1 + self.f(x2)
            dx1 = dy1 + torch.autograd.grad(y1_reconstructed, x1, dy1, retain_graph=True)[0]
            
            y2_reconstructed = x2 + self.g(y1_reconstructed)
            dx2 = dy2 + torch.autograd.grad(y2_reconstructed, x2, dy2, retain_graph=True)[0]
        
        return torch.cat([dx1, dx2], dim=-1)

class ReformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.1, n_buckets=64, n_rounds=4, stochastic_depth_rate=0.0):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        
        # Since we're using reversible blocks, each sub-layer processes half the dimension
        half_d = d_model // 2
        
        # LSH Self-attention
        self.attention = LSHAttention(half_d, n_heads, n_buckets, n_rounds, dropout)
        
        # Feed-forward network
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(half_d),
            nn.Linear(half_d, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, half_d),
            nn.Dropout(dropout)
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(half_d)
        self.norm2 = nn.LayerNorm(half_d)
        
        # Stochastic depth
        self.stochastic_depth = StochasticDepth(stochastic_depth_rate) if stochastic_depth_rate > 0 else None
        
        # Create reversible blocks
        self.attention_block = lambda x: self.stochastic_depth(self.attention(self.norm1(x))) if self.stochastic_depth else self.attention(self.norm1(x))
        self.ff_block = lambda x: self.stochastic_depth(self.feed_forward(x)) if self.stochastic_depth else self.feed_forward(x)
        
        self.reversible_block = ReversibleBlock(self.attention_block, self.ff_block)

    def forward(self, x):
        return self.reversible_block(x)

def custom_loss(pred, target, beta=huber_beta, alpha=0.5):
    """Custom loss combining Huber with relative error component - Same as Informer"""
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

class Reformer(nn.Module):
    def __init__(self, input_dim, static_dim, num_channels, d_model, n_heads, num_encoder_layers, dropout, n_buckets=64, n_rounds=4):
        super().__init__()
        self.d_model = d_model

        # Channel embedding (enhanced) - Same as Informer
        self.channel_embedding = nn.Embedding(num_channels+1, d_model * 2)
        self.channel_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, elementwise_affine=True),
            nn.Dropout(dropout)
        )

        # Static features processing (multi-scale) - Same as Informer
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

        # Dynamic features processing - Same as Informer
        self.dynamic_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model, elementwise_affine=True)
            ) for _ in range(2)
        ])

        # Feature fusion - Same as Informer
        self.fusion_layer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model, elementwise_affine=True)
        )

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        self.pos_dropout = nn.Dropout(dropout)

        # Reformer encoder layers with stochastic depth
        stochastic_depth_rates = [x * stochastic_depth_rate / num_encoder_layers for x in range(num_encoder_layers)]
        self.encoder_layers = nn.ModuleList([
            ReformerEncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_model * 4,
                dropout=dropout,
                n_buckets=n_buckets,
                n_rounds=n_rounds,
                stochastic_depth_rate=stochastic_depth_rates[i]
            ) for i in range(num_encoder_layers)
        ])

        # Output processing - Same as Informer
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

        # Enhanced channel processing - Same as Informer
        channel_ids = x_static[:, 0].long()
        channel_embed = self.channel_embedding(channel_ids)
        channel_embed = self.channel_proj(channel_embed)

        # Multi-scale static processing - Same as Informer
        static_numeric = x_static[:, 1:].float()
        static_local = self.static_proj_local(static_numeric)
        static_global = self.static_proj_global(static_numeric)
        static_features = static_local + static_global + channel_embed

        # Expand static features
        static_features = static_features.unsqueeze(1).expand(-1, seq_len, -1)

        # Multi-scale dynamic processing - Same as Informer
        dynamic_features = []
        for proj in self.dynamic_proj:
            dynamic_features.append(proj(x_dynamic))

        # Feature fusion - Same as Informer
        combined_dynamic = torch.cat(dynamic_features, dim=-1)
        dynamic_features = self.fusion_layer(combined_dynamic)

        # Combine static and dynamic
        features = dynamic_features + static_features

        # Apply positional encoding
        features = self.pos_encoder(features)
        features = self.pos_dropout(features)

        # Apply Reformer encoder layers
        for encoder in self.encoder_layers:
            features = encoder(features)

        # Output processing - Same as Informer
        out = features[:, -1, :]  # Take last timestep
        out = self.output_proj(out)
        out = self.final_layer(out)

        return out.squeeze(-1)

def load_data():
    """Load preprocessed data - Same as Informer"""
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

    inference_start_time = time.time()
    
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

    inference_time = time.time() - inference_start_time
    
    # Average custom loss (Huber + scaled MAE) on normalized values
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
    """
    Create comprehensive time series analysis plots for Reformer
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
    plt.title('Reformer: Tahmin vs Gerçek Değerler\n(Predictions vs Actuals)', fontsize=11, pad=10)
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
    plt.plot(time_indices, predictions[:n_show], 'r-', label='Tahmin Değerleri', linewidth=1.5, alpha=0.8)
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=10)
    plt.ylabel('Değerler (Values)', fontsize=10)
    plt.title(f'Reformer: Zaman Serisi Karşılaştırması\n(İlk {n_show} Gözlem)', fontsize=11, pad=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    # 3. Residuals vs Time
    plt.subplot(3, 3, 3)
    plt.plot(time_indices, residuals[:n_show], 'g-', linewidth=1, alpha=0.7)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8)
    plt.axhline(y=np.mean(residuals), color='orange', linestyle='--', alpha=0.8, label=f'Ortalama: {np.mean(residuals):.3f}')
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=10)
    plt.ylabel('Artık Değerler (Residuals)', fontsize=10)
    plt.title('Reformer: Artık Değerler - Zaman Grafiği\n(Residuals vs Time)', fontsize=11, pad=10)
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
    plt.title('Reformer: Artık Değerlerin Dağılımı\n(Residuals Distribution)', fontsize=11, pad=10)
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    
    # 5. Q-Q Plot for Residuals
    plt.subplot(3, 3, 5)
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title('Reformer: Q-Q Plot (Normallik Testi)\n(Normality Test)', fontsize=11, pad=10)
    plt.xlabel('Teorik Kantiller (Theoretical Quantiles)', fontsize=10)
    plt.ylabel('Gözlem Kantilleri (Sample Quantiles)', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # 6. Residuals vs Fitted Values
    plt.subplot(3, 3, 6)
    plt.scatter(predictions, residuals, alpha=0.6, s=20, color='purple', edgecolors='darkviolet', linewidth=0.5)
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.8)
    plt.xlabel('Tahmin Değerleri (Fitted Values)', fontsize=10)
    plt.ylabel('Artık Değerler (Residuals)', fontsize=10)
    plt.title('Reformer: Artık vs Tahmin Değerleri\n(Residuals vs Fitted)', fontsize=11, pad=10)
    plt.grid(True, alpha=0.3)
    
    # 7. ACF Plot (Autocorrelation Function)
    plt.subplot(3, 3, 7)
    try:
        # Calculate ACF with appropriate lags
        max_lags = min(40, len(residuals) // 4)
        acf_vals = acf(residuals, nlags=max_lags, fft=True)
        lags = range(len(acf_vals))
        
        plt.plot(lags, acf_vals, 'b-', linewidth=2, alpha=0.8)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.8)
        
        # Confidence intervals
        n = len(residuals)
        conf_int = 1.96 / np.sqrt(n)
        plt.axhline(y=conf_int, color='r', linestyle='--', alpha=0.8, label='%95 Güven Aralığı')
        plt.axhline(y=-conf_int, color='r', linestyle='--', alpha=0.8)
        plt.fill_between(lags, -conf_int, conf_int, alpha=0.2, color='red')
        
        plt.xlabel('Gecikme (Lag)', fontsize=10)
        plt.ylabel('Otokorelasyon (ACF)', fontsize=10)
        plt.title('Reformer: Otokorelasyon Fonksiyonu\n(Autocorrelation Function)', fontsize=11, pad=10)
        plt.legend(fontsize=9)
        plt.grid(True, alpha=0.3)
    except Exception as e:
        plt.text(0.5, 0.5, f'ACF Hesaplanamadı\n{str(e)}', ha='center', va='center', transform=plt.gca().transAxes)
    
    # 8. PACF Plot (Partial Autocorrelation Function)
    plt.subplot(3, 3, 8)
    try:
        # Calculate PACF with appropriate lags
        max_lags_pacf = min(20, len(residuals) // 8)
        pacf_vals = pacf(residuals, nlags=max_lags_pacf, method='ols')
        lags = range(len(pacf_vals))
        
        plt.plot(lags, pacf_vals, 'g-', linewidth=2, alpha=0.8)
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.8)
        
        # Confidence intervals
        conf_int = 1.96 / np.sqrt(n)
        plt.axhline(y=conf_int, color='r', linestyle='--', alpha=0.8, label='%95 Güven Aralığı')
        plt.axhline(y=-conf_int, color='r', linestyle='--', alpha=0.8)
        plt.fill_between(lags, -conf_int, conf_int, alpha=0.2, color='red')
        
        plt.xlabel('Gecikme (Lag)', fontsize=10)
        plt.ylabel('Kısmi Otokorelasyon (PACF)', fontsize=10)
        plt.title('Reformer: Kısmi Otokorelasyon Fonksiyonu\n(Partial Autocorrelation Function)', fontsize=11, pad=10)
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
    mse = np.mean(residuals**2)
    mean_target = np.mean(targets)
    mape = np.mean(np.abs(residuals / (targets + 1e-8))) * 100
    
    # Create metrics text
    metrics_text = f"""
    REFORMER MODELİ PERFORMANSI
    (Reformer Model Performance)
    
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
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout(pad=3.0)
    plt.savefig(os.path.join(results_dir, 'reformer_comprehensive_time_series_analysis.png'), 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    # Save additional individual plots for better resolution
    
    # Individual ACF Plot
    plt.figure(figsize=(12, 6))
    try:
        max_lags = min(40, len(residuals) // 4)
        plot_acf(residuals, lags=max_lags, alpha=0.05, title='Reformer: Otokorelasyon Fonksiyonu (ACF)')
        plt.xlabel('Gecikme (Lag)', fontsize=12)
        plt.ylabel('Otokorelasyon', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'reformer_acf_plot.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Reformer ACF plot could not be generated: {e}")
    
    # Individual PACF Plot
    plt.figure(figsize=(12, 6))
    try:
        max_lags = min(20, len(residuals) // 8)
        plot_pacf(residuals, lags=max_lags, alpha=0.05, title='Reformer: Kısmi Otokorelasyon Fonksiyonu (PACF)')
        plt.xlabel('Gecikme (Lag)', fontsize=12)
        plt.ylabel('Kısmi Otokorelasyon', fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'reformer_pacf_plot.png'), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        plt.close()
        print(f"Reformer PACF plot could not be generated: {e}")
    
    # Time Series Comparison (Extended)
    plt.figure(figsize=(15, 8))
    n_show_extended = min(500, len(targets))
    time_indices = range(n_show_extended)
    
    plt.subplot(2, 1, 1)
    plt.plot(time_indices, targets[:n_show_extended], 'b-', label='Gerçek Değerler', linewidth=1, alpha=0.8)
    plt.plot(time_indices, predictions[:n_show_extended], 'r-', label='Tahmin Değerleri', linewidth=1, alpha=0.8)
    plt.xlabel('Zaman İndeksi (Time Index)', fontsize=12)
    plt.ylabel('Değerler (Values)', fontsize=12)
    plt.title(f'Reformer: Detaylı Zaman Serisi Karşılaştırması (İlk {n_show_extended} Gözlem)', fontsize=14)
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
    plt.title('Reformer: Artık Değerlerin Zaman İçindeki Değişimi', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'reformer_detailed_time_series_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Reformer zaman serisi analiz grafikleri {results_dir} klasörüne kaydedildi:")
    print("- reformer_comprehensive_time_series_analysis.png (Ana analiz)")
    print("- reformer_acf_plot.png (Otokorelasyon)")
    print("- reformer_pacf_plot.png (Kısmi Otokorelasyon)")
    print("- reformer_detailed_time_series_comparison.png (Detaylı karşılaştırma)")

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

def train_model(model, train_loader, val_loader, target_transformed, target_scaler):
    """Train the Reformer model"""
    criterion = custom_loss
    best_val_loss = float('inf')
    best_model = None
    patience_counter = 0

    # Lists to store losses for plotting
    train_losses = []
    val_losses = []
    val_maes = []
    learning_rates = []  # Track actual learning rates

    # Initialize EMA
    ema = EMA(model, decay=0.999)

    # Optimizer with gradient clipping
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.99),  # Modified beta2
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

    print("\nReformer Training Progress:")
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

            # Forward pass with mixed precision using updated syntax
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
        learning_rates.append(current_lr)  # Store actual learning rate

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

    # Save training curves in separate files
    epochs_range = range(1, len(train_losses) + 1)

    # Plot training vs validation loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, train_losses, 'b-', label='Training Loss', marker='o')
    plt.plot(epochs_range, val_losses, 'r-', label='Validation Loss', marker='s')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Reformer: Training and Validation Loss Over Time', fontsize=14, pad=15)
    plt.legend(fontsize=10)
    plt.xticks(epochs_range)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'reformer_loss_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot validation MAE
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, val_maes, 'g-', label='Validation MAE', marker='o')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MAE', fontsize=12)
    plt.title('Reformer: Validation MAE Over Time', fontsize=14, pad=15)
    plt.legend(fontsize=10)
    plt.xticks(epochs_range)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'reformer_mae_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Plot learning rate
    plt.figure(figsize=(10, 6))
    plt.plot(epochs_range, learning_rates, 'c-', label='Learning Rate', marker='o')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Learning Rate', fontsize=12)
    plt.title('Reformer: Learning Rate Schedule', fontsize=14, pad=15)
    plt.legend(fontsize=10)
    plt.xticks(epochs_range)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'reformer_lr_schedule.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Save metrics to CSV
    metrics_df = pd.DataFrame({
        'epoch': epochs_range,
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_mae': val_maes,
        'learning_rate': learning_rates
    })
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'reformer_training_metrics.csv'), index=False)

    # Load best model
    if best_model is not None:
        model.load_state_dict(best_model)

    return model, best_val_loss

def main():
    """Main execution function"""
    print("=" * 60)
    print("REFORMER MODEL TRAINING AND EVALUATION")
    print("=" * 60)
    
    # Load data
    train_loader, val_loader, test_loader, num_channels, target_transformed, target_scaler = load_data()

    # Get input dimensions from data
    x_sample, static_sample, _ = next(iter(train_loader))
    input_dim = x_sample.size(2)  # Features dimension
    static_dim = static_sample.size(1) - 1  # Exclude channel_id

    # Initialize model
    model = Reformer(
        input_dim=input_dim,
        static_dim=static_dim,
        num_channels=num_channels,
        d_model=d_model,
        n_heads=n_heads,
        num_encoder_layers=n_encoder_layers,
        dropout=dropout,
        n_buckets=n_buckets,
        n_rounds=n_rounds
    ).to(device)

    print(f"Reformer model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Train model
    print("Training Reformer model...")
    start_time = time.time()
    model, best_val_loss = train_model(model, train_loader, val_loader, target_transformed, target_scaler)
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")

    # Evaluate on validation set
    print("\nEvaluating Reformer on validation set...")
    val_metrics = evaluate_model(model, val_loader, target_transformed, target_scaler)
    print(f"Validation MAE: {val_metrics['mae']:.4f}")
    print(f"Validation RMSE: {val_metrics['rmse']:.4f}")
    print(f"Validation MSE: {val_metrics['mse']:.4f}")
    print(f"Validation R²: {val_metrics['r2']:.4f}")
    print(f"Validation MAPE: {val_metrics['mape']:.4f}%")
    print(f"Validation SMAPE: {val_metrics['smape']:.4f}%")

    # Evaluate on test set
    print("\nEvaluating Reformer on test set...")
    test_metrics = evaluate_model(model, test_loader, target_transformed, target_scaler)
    print(f"Test MAE: {test_metrics['mae']:.4f}")
    print(f"Test RMSE: {test_metrics['rmse']:.4f}")
    print(f"Test MSE: {test_metrics['mse']:.4f}")
    print(f"Test R²: {test_metrics['r2']:.4f}")
    print(f"Test MAPE: {test_metrics['mape']:.4f}%")
    print(f"Test SMAPE: {test_metrics['smape']:.4f}%")
    
    # Performance timing summary
    print("\n" + "=" * 60)
    print("REFORMER PERFORMANCE TIMING SUMMARY")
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
            'n_buckets': n_buckets,
            'n_rounds': n_rounds
        },
        'target_scaler': target_scaler,
        'metrics': {
            'val': val_metrics,
            'test': test_metrics
        },
        'training_time': training_time,
        'inference_time': test_metrics['inference_time']
    }, os.path.join(RESULTS_DIR, 'reformer_model.pth'))

    print(f"Reformer model and results saved to {RESULTS_DIR}/")
    
    # Summary of all metrics
    print("\n" + "=" * 60)
    print("FINAL REFORMER MODEL METRICS SUMMARY")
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
