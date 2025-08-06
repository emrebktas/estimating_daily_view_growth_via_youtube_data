"""
Data Analysis and Preprocessing for YouTube Channel Views Growth Forecasting

This script performs:
1. Distribution Analysis
2. Target Transformation
3. Time-Sensitive & Channel-Balanced Data Split
4. Feature Scaling
5. Data Saving
6. Visualization & Validation
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
import pickle
import warnings
warnings.filterwarnings('ignore')

# Constants
DATA_DIR = 'sliding_window_data'
PROCESSED_DIR = 'processed_data'
PLOTS_DIR = 'analysis_plots'

# Create directories
for dir_path in [PROCESSED_DIR, PLOTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

def load_data():
    """Load the prepared sliding window data."""
    X = np.load(os.path.join(DATA_DIR, 'X.npy'))
    y = np.load(os.path.join(DATA_DIR, 'y.npy'))
    X_static = np.load(os.path.join(DATA_DIR, 'X_static.npy'))
    
    print(f"Loaded data shapes:")
    print(f"X: {X.shape} - Dynamic features")
    print(f"y: {y.shape} - Target values")
    print(f"X_static: {X_static.shape} - Static features")
    
    return X, y, X_static

def analyze_target_distribution(y, channel_ids):
    """Analyze and visualize target distribution."""
    plt.figure(figsize=(15, 5))
    
    # Original distribution
    plt.subplot(131)
    sns.histplot(y, bins=50)
    plt.title('Original Views Growth Distribution')
    plt.xlabel('views_growth')
    
    # Log transformation
    plt.subplot(132)
    y_log = np.sign(y) * np.log1p(np.abs(y))
    sns.histplot(y_log, bins=50)
    plt.title('Log-transformed Views Growth')
    plt.xlabel('log_views_growth')
    
    # Square root transformation
    plt.subplot(133)
    y_sqrt = np.sign(y) * np.sqrt(np.abs(y))
    sns.histplot(y_sqrt, bins=50)
    plt.title('Sqrt-transformed Views Growth')
    plt.xlabel('sqrt_views_growth')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'target_distributions.png'))
    plt.close()
    
    # Channel distribution
    plt.figure(figsize=(12, 6))
    channel_counts = pd.Series(channel_ids).value_counts()
    sns.barplot(x=channel_counts.index, y=channel_counts.values)
    plt.title('Samples per Channel')
    plt.xlabel('Channel ID')
    plt.ylabel('Number of Samples')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'channel_distribution.png'))
    plt.close()
    
    # Calculate outlier statistics
    q1, q3 = np.percentile(y, [25, 75])
    iqr = q3 - q1
    outlier_mask = (y < (q1 - 1.5 * iqr)) | (y > (q3 + 1.5 * iqr))
    outlier_ratio = outlier_mask.mean()
    
    print(f"\nTarget Distribution Statistics:")
    print(f"Mean: {y.mean():.2f}")
    print(f"Std: {y.std():.2f}")
    print(f"Min: {y.min():.2f}")
    print(f"Max: {y.max():.2f}")
    print(f"Outlier ratio: {outlier_ratio:.2%}")
    
    return outlier_ratio > 0.1  # Return True if outlier ratio is high

def transform_target(y):
    """Apply log1p-sign transformation to target variable."""
    y_transformed = np.sign(y) * np.log1p(np.abs(y))
    
    # Visualize before-after
    plt.figure(figsize=(12, 5))
    
    plt.subplot(121)
    sns.boxplot(y=y)
    plt.title('Original Target Distribution')
    
    plt.subplot(122)
    sns.boxplot(y=y_transformed)
    plt.title('Transformed Target Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'target_transformation.png'))
    plt.close()
    
    return y_transformed

def split_data(X, y, X_static, channel_ids):
    """
    Split data chronologically within each channel using a 65/15/20 split.
    
    Args:
        X: Dynamic features array
        y: Target array
        X_static: Static features array
        channel_ids: Array of channel IDs
    
    Returns:
        Dictionary containing train, validation, and test splits
    """
    # Initialize lists to store indices for each split
    train_indices = []
    val_indices = []
    test_indices = []
    
    print("\nSplitting data chronologically per channel:")
    print("Train: First 65% of each channel's data")
    print("Validation: Next 15% of each channel's data")
    print("Test: Last 20% of each channel's data")
    print("\nChannel-wise split statistics:")
    print("Channel ID | Total | Train | Val  | Test")
    print("-" * 45)
    
    # For each channel, split its data chronologically
    for channel in np.unique(channel_ids):
        # Get indices for this channel (already chronologically ordered)
        channel_mask = channel_ids == channel
        channel_indices = np.where(channel_mask)[0]
        n_samples = len(channel_indices)
        
        # Calculate split points
        train_end = int(0.65 * n_samples)
        val_end = int(0.80 * n_samples)  # 65% + 15% = 80%
        
        # Split chronologically
        train_indices.extend(channel_indices[:train_end])        # first 65%
        val_indices.extend(channel_indices[train_end:val_end])   # next 15%
        test_indices.extend(channel_indices[val_end:])           # last 20%
        
        # Print statistics for this channel
        print(f"{int(channel):10d} | {n_samples:5d} | {train_end:5d} | {val_end-train_end:4d} | {n_samples-val_end:4d}")
    
    # Convert to numpy arrays
    train_indices = np.array(train_indices)
    val_indices = np.array(val_indices)
    test_indices = np.array(test_indices)
    
    # Create the splits
    splits = {
        'train': {
            'X': X[train_indices],
            'y': y[train_indices],
            'X_static': X_static[train_indices]
        },
        'val': {
            'X': X[val_indices],
            'y': y[val_indices],
            'X_static': X_static[val_indices]
        },
        'test': {
            'X': X[test_indices],
            'y': y[test_indices],
            'X_static': X_static[test_indices]
        }
    }
    
    # Print overall statistics
    print("\nOverall split sizes:")
    for split_name, split_data in splits.items():
        n_channels = len(np.unique(split_data['X_static'][:, 0]))
        print(f"\n{split_name.capitalize()} set:")
        print(f"Total samples: {len(split_data['y'])}")
        print(f"Number of channels: {n_channels}")
        print(f"Shape: X={split_data['X'].shape}, y={split_data['y'].shape}, X_static={split_data['X_static'].shape}")
    
    return splits

def scale_features(splits):
    """
    Scale features using StandardScaler for dynamic features.
    """
    # Dynamic features scaler
    dynamic_scaler = StandardScaler()
    
    # Get dimensions from training data
    n_samples_train = splits['train']['X'].shape[0]
    n_timesteps = splits['train']['X'].shape[1]
    n_features = splits['train']['X'].shape[2]
    
    # Fit scaler on training data
    X_train_reshaped = splits['train']['X'].reshape(-1, n_features)
    dynamic_scaler.fit(X_train_reshaped)
    
    # Transform all splits
    for split_name in splits.keys():
        X_reshaped = splits[split_name]['X'].reshape(-1, n_features)
        X_scaled = dynamic_scaler.transform(X_reshaped)
        splits[split_name]['X'] = X_scaled.reshape(-1, n_timesteps, n_features)
    
    # Save scaler
    with open(os.path.join(PROCESSED_DIR, 'dynamic_scaler.pkl'), 'wb') as f:
        pickle.dump(dynamic_scaler, f)
    
    return splits

def save_processed_data(splits, target_transformer=None):
    """Save processed data and transformation objects."""
    # Save splits
    for split_name, split_data in splits.items():
        for data_name, data in split_data.items():
            np.save(
                os.path.join(PROCESSED_DIR, f'{data_name}_{split_name}.npy'),
                data
            )
    
    # Save target transformer if used
    if target_transformer is not None:
        with open(os.path.join(PROCESSED_DIR, 'target_transformer.pkl'), 'wb') as f:
            pickle.dump(target_transformer, f)

def validate_splits(splits, original_y=None):
    """Validate the data splits and create visualizations."""
    # Compare target distributions
    plt.figure(figsize=(15, 5))
    for i, (split_name, split_data) in enumerate(splits.items()):
        plt.subplot(131 + i)
        sns.histplot(split_data['y'], bins=50)
        plt.title(f'{split_name.capitalize()} Target Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'split_distributions.png'))
    plt.close()
    
    # Channel representation in splits
    plt.figure(figsize=(12, 6))
    channel_counts = {}
    
    for split_name, split_data in splits.items():
        channel_counts[split_name] = pd.Series(split_data['X_static'][:, 0]).value_counts()
    
    df_counts = pd.DataFrame(channel_counts)
    df_counts.plot(kind='bar')
    plt.title('Channel Distribution Across Splits')
    plt.xlabel('Channel ID')
    plt.ylabel('Number of Samples')
    plt.legend(title='Split')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'split_channel_distribution.png'))
    plt.close()
    
    # Print statistics
    print("\nDetailed Split Statistics:")
    for split_name, split_data in splits.items():
        print(f"\n{split_name.capitalize()} Set:")
        print(f"Shape: {split_data['X'].shape}")
        print(f"Target statistics:")
        print(f"  Mean: {split_data['y'].mean():.4f}")
        print(f"  Std: {split_data['y'].std():.4f}")
        print(f"  Min: {split_data['y'].min():.4f}")
        print(f"  Max: {split_data['y'].max():.4f}")
        
        # Channel statistics
        channels = np.unique(split_data['X_static'][:, 0])
        print(f"\nChannel statistics:")
        print(f"  Number of channels: {len(channels)}")
        print(f"  Samples per channel (min/mean/max): {channel_counts[split_name].min():.0f}/{channel_counts[split_name].mean():.1f}/{channel_counts[split_name].max():.0f}")

def main():
    """Main execution function."""
    print("1. Loading data...")
    X, y, X_static = load_data()
    
    print("\n2. Analyzing target distribution...")
    channel_ids = X_static[:, 0]  # Assuming first column is channel_id
    needs_transform = analyze_target_distribution(y, channel_ids)
    
    if needs_transform:
        print("\n3. Applying target transformation...")
        y = transform_target(y)
    
    print("\n4. Splitting data chronologically per channel (65/15/20)...")
    splits = split_data(X, y, X_static, channel_ids)
    
    print("\n5. Scaling features...")
    splits = scale_features(splits)
    
    print("\n6. Saving processed data...")
    save_processed_data(splits, target_transformer=needs_transform)
    
    print("\n7. Validating splits...")
    validate_splits(splits, original_y=y)
    
    print(f"\nProcessing complete!")
    print(f"Results saved to {PROCESSED_DIR}/")
    print(f"Plots saved to {PLOTS_DIR}/")

if __name__ == "__main__":
    main() 