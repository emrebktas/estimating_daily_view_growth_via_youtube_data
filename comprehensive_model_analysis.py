import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')

# Configuration
RESULTS_DIR = 'model_results'
ANALYSIS_DIR = 'analysis_plots'
os.makedirs(ANALYSIS_DIR, exist_ok=True)

# Model configurations
MODELS = {
    'Transformer': {
        'model_file': 'tft_model.pth',
        'training_file': 'training_metrics.csv',
        'color': '#1f77b4',
        'marker': 'o'
    },
    'Autoformer': {
        'model_file': 'best_autoformer_model.pth',
        'training_file': 'autoformer_results.csv',
        'color': '#ff7f0e',
        'marker': 's'
    },
    'Informer': {
        'model_file': 'informer_model.pth',
        'training_file': 'informer_training_metrics.csv',
        'color': '#2ca02c',
        'marker': '^'
    },
    'Reformer': {
        'model_file': 'reformer_model.pth',
        'training_file': 'reformer_training_metrics.csv',
        'color': '#d62728',
        'marker': 'D'
    },
    'FEDFormer': {
        'model_file': 'fedformer_model.pth',
        'training_file': 'fedformer_training_metrics.csv',
        'color': '#9467bd',
        'marker': 'v'
    },
    'Simplified FEDFormer': {
        'model_file': 'simplified_fedformer_model.pth',
        'training_file': 'simplified_fedformer_training_metrics.csv',
        'color': '#8c564b',
        'marker': '<'
    }
}

def load_model_metrics():
    """Load metrics from all trained models"""
    model_metrics = {}
    
    for model_name, config in MODELS.items():
        model_path = os.path.join(RESULTS_DIR, config['model_file'])
        if os.path.exists(model_path):
            try:
                model_data = torch.load(model_path, map_location='cpu')
                
                if 'metrics' in model_data and 'test' in model_data['metrics']:
                    test_metrics = model_data['metrics']['test']
                    val_metrics = model_data['metrics']['val']
                    
                    model_metrics[model_name] = {
                        'test_mae': test_metrics.get('mae', np.nan),
                        'test_rmse': test_metrics.get('rmse', np.nan),
                        'test_mse': test_metrics.get('mse', np.nan),
                        'test_r2': test_metrics.get('r2', np.nan),
                        'test_mape': test_metrics.get('mape', np.nan),
                        'test_smape': test_metrics.get('smape', np.nan),
                        'val_mae': val_metrics.get('mae', np.nan),
                        'val_rmse': val_metrics.get('rmse', np.nan),
                        'val_mse': val_metrics.get('mse', np.nan),
                        'val_r2': val_metrics.get('r2', np.nan),
                        'val_mape': val_metrics.get('mape', np.nan),
                        'val_smape': val_metrics.get('smape', np.nan),
                        'training_time': model_data.get('training_time', np.nan),
                        'inference_time': model_data.get('inference_time', np.nan),
                        'predictions': test_metrics.get('predictions', None),
                        'targets': test_metrics.get('targets', None)
                    }
                else:
                    print(f"Warning: No metrics found for {model_name}")
                    
            except Exception as e:
                print(f"Error loading {model_name}: {e}")
        else:
            print(f"Model file not found: {model_path}")
    
    return model_metrics

def load_training_curves():
    """Load training curves from all models"""
    training_data = {}
    
    for model_name, config in MODELS.items():
        training_path = os.path.join(RESULTS_DIR, config['training_file'])
        if os.path.exists(training_path):
            try:
                df = pd.read_csv(training_path)
                training_data[model_name] = df
            except Exception as e:
                print(f"Error loading training data for {model_name}: {e}")
        else:
            print(f"Training file not found: {training_path}")
    
    return training_data

def create_training_curves_comparison(training_data):
    """Create comprehensive training curves comparison"""
    if not training_data:
        print("No training data available")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    fig.suptitle('Model Training Curves Comparison', fontsize=20, fontweight='bold')
    
    # Training Loss
    ax1 = axes[0, 0]
    for model_name, df in training_data.items():
        if 'train_loss' in df.columns:
            color = MODELS[model_name]['color']
            marker = MODELS[model_name]['marker']
            ax1.plot(df['epoch'], df['train_loss'], color=color, marker=marker, 
                    label=model_name, linewidth=2, markersize=6)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Validation Loss
    ax2 = axes[0, 1]
    for model_name, df in training_data.items():
        if 'val_loss' in df.columns:
            color = MODELS[model_name]['color']
            marker = MODELS[model_name]['marker']
            ax2.plot(df['epoch'], df['val_loss'], color=color, marker=marker, 
                    label=model_name, linewidth=2, markersize=6)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Validation MAE
    ax3 = axes[1, 0]
    for model_name, df in training_data.items():
        if 'val_mae' in df.columns:
            color = MODELS[model_name]['color']
            marker = MODELS[model_name]['marker']
            ax3.plot(df['epoch'], df['val_mae'], color=color, marker=marker, 
                    label=model_name, linewidth=2, markersize=6)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Validation MAE', fontsize=12)
    ax3.set_title('Validation MAE Comparison', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    # Learning Rate
    ax4 = axes[1, 1]
    for model_name, df in training_data.items():
        if 'learning_rate' in df.columns:
            color = MODELS[model_name]['color']
            marker = MODELS[model_name]['marker']
            ax4.plot(df['epoch'], df['learning_rate'], color=color, marker=marker, 
                    label=model_name, linewidth=2, markersize=6)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Learning Rate', fontsize=12)
    ax4.set_title('Learning Rate Schedule Comparison', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(ANALYSIS_DIR, 'training_curves_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Training curves comparison saved")

def create_timing_comparison(model_metrics):
    """Create timing comparison charts"""
    if not model_metrics:
        print("No model metrics available for timing comparison")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle('Model Performance Timing Comparison', fontsize=20, fontweight='bold')
    
    # Training Time
    ax1 = axes[0]
    models = list(model_metrics.keys())
    training_times = [model_metrics[model]['training_time'] for model in models]
    colors = [MODELS[model]['color'] for model in models]
    
    bars1 = ax1.bar(models, training_times, color=colors, alpha=0.8)
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Training Time (seconds)', fontsize=12)
    ax1.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, time in zip(bars1, training_times):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + max(training_times)*0.01,
                f'{time:.1f}s', ha='center', va='bottom', fontweight='bold')
    
    # Inference Time
    ax2 = axes[1]
    inference_times = [model_metrics[model]['inference_time'] for model in models]
    
    bars2 = ax2.bar(models, inference_times, color=colors, alpha=0.8)
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Inference Time (seconds)', fontsize=12)
    ax2.set_title('Inference Time Comparison', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, time in zip(bars2, inference_times):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + max(inference_times)*0.01,
                f'{time:.4f}s', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(ANALYSIS_DIR, 'timing_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Timing comparison saved")

def create_time_series_analysis(model_metrics):
    """Create comprehensive time series analysis for each model"""
    for model_name, metrics in model_metrics.items():
        if metrics['predictions'] is None or metrics['targets'] is None:
            print(f"Skipping time series analysis for {model_name} - no prediction data")
            continue
        
        predictions = np.array(metrics['predictions'])
        targets = np.array(metrics['targets'])
        
        # Create comprehensive time series analysis
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle(f'{model_name} - Comprehensive Time Series Analysis', 
                    fontsize=20, fontweight='bold')
        
        # 1. Actual vs Predicted Values
        ax1 = axes[0, 0]
        time_steps = range(len(targets))
        ax1.plot(time_steps, targets, 'b-', label='Actual Values', linewidth=2, alpha=0.8)
        ax1.plot(time_steps, predictions, 'r-', label='Predicted Values', linewidth=2, alpha=0.8)
        ax1.set_xlabel('Time Steps', fontsize=12)
        ax1.set_ylabel('Values', fontsize=12)
        ax1.set_title('Actual vs Predicted Values', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 2. Scatter plot of Actual vs Predicted
        ax2 = axes[0, 1]
        ax2.scatter(targets, predictions, alpha=0.6, color=MODELS[model_name]['color'])
        ax2.plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--', lw=2)
        ax2.set_xlabel('Actual Values', fontsize=12)
        ax2.set_ylabel('Predicted Values', fontsize=12)
        ax2.set_title('Actual vs Predicted Scatter Plot', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # 3. Residuals over time
        ax3 = axes[0, 2]
        residuals = targets - predictions
        ax3.plot(time_steps, residuals, 'g-', linewidth=1.5, alpha=0.8)
        ax3.axhline(y=0, color='r', linestyle='--', alpha=0.7)
        ax3.set_xlabel('Time Steps', fontsize=12)
        ax3.set_ylabel('Residuals', fontsize=12)
        ax3.set_title('Residuals Over Time', fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 4. Residuals histogram
        ax4 = axes[1, 0]
        ax4.hist(residuals, bins=30, alpha=0.7, color=MODELS[model_name]['color'], edgecolor='black')
        ax4.set_xlabel('Residuals', fontsize=12)
        ax4.set_ylabel('Frequency', fontsize=12)
        ax4.set_title('Residuals Distribution', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # 5. ACF Plot
        ax5 = axes[1, 1]
        try:
            acf_values = acf(residuals, nlags=min(40, len(residuals)//4))
            lags = range(len(acf_values))
            ax5.bar(lags, acf_values, alpha=0.7, color=MODELS[model_name]['color'])
            ax5.axhline(y=0, color='black', linestyle='-', alpha=0.5)
            ax5.axhline(y=1.96/np.sqrt(len(residuals)), color='red', linestyle='--', alpha=0.7)
            ax5.axhline(y=-1.96/np.sqrt(len(residuals)), color='red', linestyle='--', alpha=0.7)
            ax5.set_xlabel('Lag', fontsize=12)
            ax5.set_ylabel('ACF', fontsize=12)
            ax5.set_title('Autocorrelation Function (ACF)', fontsize=14, fontweight='bold')
            ax5.grid(True, alpha=0.3)
        except Exception as e:
            ax5.text(0.5, 0.5, f'ACF Error: {str(e)}', ha='center', va='center', transform=ax5.transAxes)
            ax5.set_title('Autocorrelation Function (ACF)', fontsize=14, fontweight='bold')
        
        # 6. PACF Plot
        ax6 = axes[1, 2]
        try:
            pacf_values = pacf(residuals, nlags=min(40, len(residuals)//4))
            lags = range(len(pacf_values))
            ax6.bar(lags, pacf_values, alpha=0.7, color=MODELS[model_name]['color'])
            ax6.axhline(y=0, color='black', linestyle='-', alpha=0.5)
            ax6.axhline(y=1.96/np.sqrt(len(residuals)), color='red', linestyle='--', alpha=0.7)
            ax6.axhline(y=-1.96/np.sqrt(len(residuals)), color='red', linestyle='--', alpha=0.7)
            ax6.set_xlabel('Lag', fontsize=12)
            ax6.set_ylabel('PACF', fontsize=12)
            ax6.set_title('Partial Autocorrelation Function (PACF)', fontsize=14, fontweight='bold')
            ax6.grid(True, alpha=0.3)
        except Exception as e:
            ax6.text(0.5, 0.5, f'PACF Error: {str(e)}', ha='center', va='center', transform=ax6.transAxes)
            ax6.set_title('Partial Autocorrelation Function (PACF)', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(os.path.join(ANALYSIS_DIR, f'{model_name.lower().replace(" ", "_")}_time_series_analysis.png'), 
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Time series analysis saved for {model_name}")

def create_metrics_comparison(model_metrics):
    """Create comprehensive metrics comparison"""
    if not model_metrics:
        print("No model metrics available for comparison")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Model Performance Metrics Comparison', fontsize=20, fontweight='bold')
    
    models = list(model_metrics.keys())
    colors = [MODELS[model]['color'] for model in models]
    
    # Test MAE
    ax1 = axes[0, 0]
    test_mae = [model_metrics[model]['test_mae'] for model in models]
    bars1 = ax1.bar(models, test_mae, color=colors, alpha=0.8)
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Test MAE', fontsize=12)
    ax1.set_title('Test MAE Comparison', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    
    # Test RMSE
    ax2 = axes[0, 1]
    test_rmse = [model_metrics[model]['test_rmse'] for model in models]
    bars2 = ax2.bar(models, test_rmse, color=colors, alpha=0.8)
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Test RMSE', fontsize=12)
    ax2.set_title('Test RMSE Comparison', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    
    # Test R²
    ax3 = axes[0, 2]
    test_r2 = [model_metrics[model]['test_r2'] for model in models]
    bars3 = ax3.bar(models, test_r2, color=colors, alpha=0.8)
    ax3.set_xlabel('Model', fontsize=12)
    ax3.set_ylabel('Test R²', fontsize=12)
    ax3.set_title('Test R² Comparison', fontsize=14, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45)
    
    # Test MAPE
    ax4 = axes[1, 0]
    test_mape = [model_metrics[model]['test_mape'] for model in models]
    bars4 = ax4.bar(models, test_mape, color=colors, alpha=0.8)
    ax4.set_xlabel('Model', fontsize=12)
    ax4.set_ylabel('Test MAPE (%)', fontsize=12)
    ax4.set_title('Test MAPE Comparison', fontsize=14, fontweight='bold')
    ax4.tick_params(axis='x', rotation=45)
    
    # Test SMAPE
    ax5 = axes[1, 1]
    test_smape = [model_metrics[model]['test_smape'] for model in models]
    bars5 = ax5.bar(models, test_smape, color=colors, alpha=0.8)
    ax5.set_xlabel('Model', fontsize=12)
    ax5.set_ylabel('Test SMAPE (%)', fontsize=12)
    ax5.set_title('Test SMAPE Comparison', fontsize=14, fontweight='bold')
    ax5.tick_params(axis='x', rotation=45)
    
    # Training vs Validation MAE
    ax6 = axes[1, 2]
    val_mae = [model_metrics[model]['val_mae'] for model in models]
    x = np.arange(len(models))
    width = 0.35
    bars6a = ax6.bar(x - width/2, test_mae, width, label='Test MAE', color=colors, alpha=0.8)
    bars6b = ax6.bar(x + width/2, val_mae, width, label='Validation MAE', color=colors, alpha=0.6)
    ax6.set_xlabel('Model', fontsize=12)
    ax6.set_ylabel('MAE', fontsize=12)
    ax6.set_title('Test vs Validation MAE', fontsize=14, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(models, rotation=45)
    ax6.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(ANALYSIS_DIR, 'metrics_comparison.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Metrics comparison saved")

def create_summary_table(model_metrics):
    """Create comprehensive summary table"""
    if not model_metrics:
        print("No model metrics available for summary table")
        return
    
    summary_data = []
    for model_name, metrics in model_metrics.items():
        row = {
            'Model': model_name,
            'Test MAE': f"{metrics.get('test_mae', np.nan):.6f}",
            'Test RMSE': f"{metrics.get('test_rmse', np.nan):.6f}",
            'Test MSE': f"{metrics.get('test_mse', np.nan):.6f}",
            'Test R²': f"{metrics.get('test_r2', np.nan):.6f}",
            'Test MAPE (%)': f"{metrics.get('test_mape', np.nan):.4f}",
            'Test SMAPE (%)': f"{metrics.get('test_smape', np.nan):.4f}",
            'Training Time (s)': f"{metrics.get('training_time', np.nan):.2f}",
            'Inference Time (s)': f"{metrics.get('inference_time', np.nan):.6f}"
        }
        summary_data.append(row)
    
    df = pd.DataFrame(summary_data)
    
    # Save to CSV
    df.to_csv(os.path.join(ANALYSIS_DIR, 'model_comparison_summary.csv'), index=False)
    
    # Create table visualization
    fig, ax = plt.subplots(figsize=(20, 10))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 2)
    
    # Style the table
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color code best performances
    numeric_cols = ['Test MAE', 'Test RMSE', 'Test MSE', 'Test MAPE (%)', 'Test SMAPE (%)', 'Training Time (s)', 'Inference Time (s)']
    for col in numeric_cols:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors='coerce')
            if not values.isna().all():
                if col in ['Test R²']:
                    best_idx = values.idxmax()
                else:
                    best_idx = values.idxmin()
                table[(best_idx + 1, df.columns.get_loc(col))].set_facecolor('#90EE90')
    
    plt.title('Comprehensive Model Comparison Summary', fontsize=16, fontweight='bold', pad=20)
    plt.savefig(os.path.join(ANALYSIS_DIR, 'model_comparison_table.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("Summary table saved")

def main():
    """Main execution function"""
    print("=" * 60)
    print("COMPREHENSIVE MODEL ANALYSIS")
    print("=" * 60)
    
    # Load model metrics
    print("Loading model metrics...")
    model_metrics = load_model_metrics()
    
    if model_metrics:
        print(f"Loaded metrics for {len(model_metrics)} models: {list(model_metrics.keys())}")
        
        # Create metrics comparison
        print("Creating metrics comparison...")
        create_metrics_comparison(model_metrics)
        
        # Create timing comparison
        print("Creating timing comparison...")
        create_timing_comparison(model_metrics)
        
        # Create summary table
        print("Creating summary table...")
        create_summary_table(model_metrics)
        
        # Create time series analysis
        print("Creating time series analysis...")
        create_time_series_analysis(model_metrics)
    
    # Load training curves
    print("Loading training curves...")
    training_data = load_training_curves()
    
    if training_data:
        print(f"Loaded training data for {len(training_data)} models: {list(training_data.keys())}")
        
        # Create training curves comparison
        print("Creating training curves comparison...")
        create_training_curves_comparison(training_data)
    
    print("\n" + "=" * 60)
    print("COMPREHENSIVE ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"All analysis plots saved to: {ANALYSIS_DIR}/")
    print("Generated files:")
    print("- training_curves_comparison.png")
    print("- timing_comparison.png")
    print("- metrics_comparison.png")
    print("- model_comparison_table.png")
    print("- model_comparison_summary.csv")
    print("- [model_name]_time_series_analysis.png (for each model)")
    print("=" * 60)

if __name__ == "__main__":
    main() 