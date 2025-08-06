# -*- coding: utf-8 -*-
"""
Sliding Window Dataset Preparation for YouTube Channel Views Growth Forecasting

This script prepares time-series data from YouTube channels for training Transformer
models to predict daily views_growth. It creates sliding windows of features and
aligns them with future targets.
"""

import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# Constants
PAST_LEN = 30  # Window size (days) - increased from 30 to 60
TARGET_HORIZON = 1  # Predict next day's views_growth
INPUT_DIR = 'channel_csv_files'
OUTPUT_DIR = 'sliding_window_data'


def build_features(df):
    """
    Engineer features from raw channel data.
    
    Args:
        df: DataFrame with raw channel data
        
    Returns:
        DataFrame with engineered features
    """
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # 1. Convert date to datetime and sort
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['channel_id', 'date']).reset_index(drop=True)
    
    # 2. Encode static categorical features
    # Note: channel_id is already encoded
    
    # 3. Add time features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['day_of_year'] = df['date'].dt.dayofyear
    
    # Add sin/cos encoding for day_of_year to capture seasonality
    df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    
    # 4. Scale large numbers by 1e6 for better learning
    df['total_views'] = df['total_views'] / 1e6
    df['total_followers'] = df['total_followers'] / 1e6
    
    # 6. Calculate rolling/momentum signals
    # Important: closed='left' ensures we don't leak current day into the average
    for channel_id in df['channel_id'].unique():
        channel_mask = df['channel_id'] == channel_id
        channel_df = df[channel_mask].copy()
        
        # Rolling averages
        channel_df['followers_growth_7d_avg'] = channel_df['followers_growth'].rolling(
            window=7, min_periods=1, closed='left').mean().fillna(0)
        
        channel_df['views_growth_7d_avg'] = channel_df['views_growth'].rolling(
            window=7, min_periods=1, closed='left').mean().fillna(0)
        
        # Add 30-day average for momentum calculation
        channel_df['views_growth_30d_avg'] = channel_df['views_growth'].rolling(
            window=30, min_periods=1, closed='left').mean().fillna(0)
        
        # Calculate momentum (avoiding division by zero)
        channel_df['views_momentum'] = channel_df['views_growth_7d_avg'] / (
            channel_df['views_growth_30d_avg'] + 1e-6)
        
        # Upload frequency in last 7 days
        channel_df['upload_frequency_7d'] = channel_df['videos_growth'].rolling(
            window=7, min_periods=1, closed='left').sum().fillna(0)
        
        # Update the main dataframe
        df.loc[channel_mask] = channel_df
    
    # 7. Calculate behavior flags
    df['is_new_video'] = (df['videos_growth'] > 0).astype(int)
    
    # Calculate days since last video
    for channel_id in df['channel_id'].unique():
        channel_mask = df['channel_id'] == channel_id
        channel_df = df[channel_mask].copy()
        
        # Find days with new videos
        new_video_days = channel_df[channel_df['is_new_video'] == 1]['date'].tolist()
        channel_df['days_since_last_video'] = 30  # Default
        
        # Calculate for each day
        for idx, row in channel_df.iterrows():
            current_date = row['date']
            prev_video_days = [d for d in new_video_days if d < current_date]
            
            if prev_video_days:
                last_video_date = max(prev_video_days)
                days_diff = (current_date - last_video_date).days
                channel_df.loc[idx, 'days_since_last_video'] = min(days_diff, 30)
        
        df.loc[channel_mask] = channel_df
    
    # Calculate trend reversal flag
    df['views_growth_prev'] = df.groupby('channel_id')['views_growth'].shift(1).fillna(0)
    df['trend_reversal_flag'] = ((np.sign(df['views_growth']) != 
                                 np.sign(df['views_growth_prev'])) & 
                                (df['views_growth_prev'] != 0)).astype(int)
    
    # Calculate subscriber to video ratio
    df['subscriber_to_video_ratio'] = df['total_followers'] / (df['videos'] + 1e-6)
    
    # 8. Data quality switches
    df['is_followers_growth_missing'] = (df['followers_growth'] == 0).astype(np.int8)
    df['is_views_growth_missing'] = (df['views_growth'] == 0).astype(np.int8)
    
    # 9. Drop unused columns
    drop_cols = ['channel_name', 'views_growth_30d_avg', 'views_growth_prev']
    df = df.drop(columns=drop_cols + ['date'], errors='ignore')
    
    # Convert column types for efficiency
    float_cols = [
        'total_views', 'total_followers', 'videos', 
        'followers_growth', 'videos_growth', 'views_growth',
        'followers_growth_7d_avg', 'views_growth_7d_avg', 'views_momentum',
        'upload_frequency_7d', 'subscriber_to_video_ratio',
        'day_of_year_sin', 'day_of_year_cos'  # Add new sin/cos features
    ]
    for col in float_cols:
        if col in df.columns:
            df[col] = df[col].astype(np.float32)
            
    int_cols = [
        'channel_id', 'is_big_channel', 'day_of_week', 'is_weekend', 
        'day_of_year', 'is_new_video', 'days_since_last_video', 
        'trend_reversal_flag', 'is_followers_growth_missing', 
        'is_views_growth_missing'
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = df[col].astype(np.int32)
    
    return df


def make_windows(df, past_len=PAST_LEN, horizon=TARGET_HORIZON):
    """s
    Create sliding windows for time series prediction.
    
    Args:
        df: DataFrame with features
        past_len: Length of the lookback window
        horizon: Prediction horizon (how many steps ahead to predict)
        
    Returns:
        X: Windows of features (3D array)
        y: Target values (1D array)
        X_static: Static features for each window (2D array)
    """
    # Define static and dynamic features
    static_features = ['channel_id', 'is_big_channel']
    
    dynamic_features = [
        # Time features
        'day_of_week', 'is_weekend', 'day_of_year',
        # Core level counts
        'total_views', 'total_followers', 'videos',
        # Short-term dynamics
        'followers_growth', 'videos_growth',
        # Rolling/momentum signals
        'followers_growth_7d_avg', 'views_growth_7d_avg', 'views_momentum',
        'upload_frequency_7d',
        # Behavior flags
        'is_new_video', 'days_since_last_video', 'trend_reversal_flag',
        'subscriber_to_video_ratio',
        # Data quality switches
        'is_followers_growth_missing', 'is_views_growth_missing'
    ]
    
    # Lists to store windows and targets
    all_X = []
    all_y = []
    all_static = []
    
    # Process each channel
    for channel_id in df['channel_id'].unique():
        channel_data = df[df['channel_id'] == channel_id].sort_values('day_of_year')
        
        # Skip channels with insufficient data
        if len(channel_data) < past_len + horizon:
            continue
        
        # Extract static features (same for all windows of this channel)
        static_data = channel_data[static_features].iloc[0].values
        
        # Make sliding windows
        for i in range(len(channel_data) - past_len - horizon + 1):
            # Window range
            window_data = channel_data.iloc[i:i+past_len]
            
            # Target: views_growth from the day after the window
            target_idx = i + past_len
            if target_idx < len(channel_data):
                target = channel_data.iloc[target_idx]['views_growth']
                
                # Skip windows where the target is missing (views_growth = 0)
                if channel_data.iloc[target_idx]['is_views_growth_missing'] == 1:
                    continue
                
                # Get dynamic features for this window
                X_window = window_data[dynamic_features].values
                
                all_X.append(X_window)
                all_y.append(target)
                all_static.append(static_data)
    
    # Convert lists to arrays
    if all_X:
        X = np.array(all_X, dtype=np.float32)
        y = np.array(all_y, dtype=np.float32)
        X_static = np.array(all_static, dtype=np.int32)
        return X, y, X_static
    else:
        print("Warning: No valid windows created!")
        return np.array([]), np.array([]), np.array([])


def main():
    """Main execution function."""
    # Get all CSV files in the channel_csv_files directory
    csv_files = glob.glob(os.path.join(INPUT_DIR, "*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {INPUT_DIR}!")
        return
    
    print(f"Found {len(csv_files)} CSV files to process")
    
    # Lists to store combined data from all files
    all_X = []
    all_y = []
    all_X_static = []
    
    # Process each CSV file
    for file_path in csv_files:
        channel_name = os.path.basename(file_path).split('.')[0]
        print(f"Processing {channel_name}...")
        
        # Load and process the data
        df = pd.read_csv(file_path)
        df_processed = build_features(df)
        
        # Create sliding windows
        X, y, X_static = make_windows(df_processed, past_len=PAST_LEN)
        
        if len(X) > 0:
            all_X.append(X)
            all_y.append(y)
            all_X_static.append(X_static)
            print(f"  Created {len(X)} windows from {channel_name}")
        else:
            print(f"  No valid windows created for {channel_name}")
    
    # Combine data from all files
    if all_X:
        X_combined = np.concatenate(all_X, axis=0)
        y_combined = np.concatenate(all_y, axis=0)
        X_static_combined = np.concatenate(all_X_static, axis=0)
        
        # Create output directory if it doesn't exist
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        # Save the prepared data
        np.save(f"{OUTPUT_DIR}/X.npy", X_combined)
        np.save(f"{OUTPUT_DIR}/y.npy", y_combined)
        np.save(f"{OUTPUT_DIR}/X_static.npy", X_static_combined)
        
        # Print summary
        print("\nData preparation complete!")
        print(f"X shape: {X_combined.shape} - Windows of time-varying features")
        print(f"y shape: {y_combined.shape} - Target values (next day's views_growth)")
        print(f"X_static shape: {X_static_combined.shape} - Static features for each window")
        print(f"\nFiles saved to {OUTPUT_DIR}/")
    else:
        print("No valid windows created from any files. Check your data.")


if __name__ == "__main__":
    main() 