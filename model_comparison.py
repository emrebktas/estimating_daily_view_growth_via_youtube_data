import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import torch

# Constants
RESULTS_DIR = 'model_results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Model names and their corresponding files
MODEL_FILES = {
    'Transformer': 'tft_model.pth',
    'Autoformer': 'best_autoformer_model.pth', 
    'Informer': 'informer_model.pth',
    'Reformer': 'reformer_model.pth',
    'FEDFormer': 'fedformer_model.pth'
}

# Training metrics files
TRAINING_FILES = {
    'Transformer': 'training_metrics.csv',
    'Autoformer': 'autoformer_results.csv',
    'Informer': 'informer_training_metrics.csv', 
    'Reformer': 'reformer_training_metrics.csv',
    'FEDFormer': 'fedformer_training_metrics.csv'
}

def load_model_metrics():
    """Load metrics from all trained models"""
    model_metrics = {}
    
    for model_name, model_file in MODEL_FILES.items():
        model_path = os.path.join(RESULTS_DIR, model_file)
        if os.path.exists(model_path):
            try:
                model_data = torch.load(model_path, map_location='cpu')
                
                # Extract test metrics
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
                        'inference_time': model_data.get('inference_time', np.nan)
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
    
    for model_name, training_file in TRAINING_FILES.items():
        training_path = os.path.join(RESULTS_DIR, training_file)
        if os.path.exists(training_path):
            try:
                df = pd.read_csv(training_path)
                training_data[model_name] = df
            except Exception as e:
                print(f"Error loading training data for {model_name}: {e}")
        else:
            print(f"Training file not found: {training_path}")
    
    return training_data

def create_metrics_comparison_chart(model_metrics):
    """Create a comprehensive metrics comparison chart"""
    if not model_metrics:
        print("No model metrics available for comparison")
        return
    
    # Prepare data for plotting
    models = list(model_metrics.keys())
    metrics = ['test_mae', 'test_rmse', 'test_mse', 'test_r2', 'test_mape', 'test_smape']
    metric_labels = ['MAE', 'RMSE', 'MSE', 'R²', 'MAPE (%)', 'SMAPE (%)']
    
    # Create subplot
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3']
    
    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[i]
        
        # Extract values for this metric
        values = []
        model_names = []
        for model in models:
            if metric in model_metrics[model] and not np.isnan(model_metrics[model][metric]):
                values.append(model_metrics[model][metric])
                model_names.append(model)
        
        if values:
            # Create bar plot
            bars = ax.bar(model_names, values, color=colors[:len(model_names)], alpha=0.8, edgecolor='black', linewidth=1.2)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{value:.4f}' if metric == 'test_r2' else f'{value:.2f}',
                       ha='center', va='bottom', fontweight='bold', fontsize=10)
            
            ax.set_title(f'{label} Karşılaştırması', fontsize=14, fontweight='bold', pad=20)
            ax.set_ylabel(label, fontsize=12)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3, axis='y')
            
            # Highlight best performance
            if metric == 'test_r2':  # Higher is better for R²
                best_idx = np.argmax(values)
            else:  # Lower is better for other metrics
                best_idx = np.argmin(values)
            
            bars[best_idx].set_color('#FFD700')  # Gold color for best
            bars[best_idx].set_edgecolor('#FF8C00')
            bars[best_idx].set_linewidth(2)
        else:
            ax.text(0.5, 0.5, 'Veri Yok', ha='center', va='center', transform=ax.transAxes, fontsize=14)
            ax.set_title(f'{label} Karşılaştırması', fontsize=14, fontweight='bold')
    
    plt.tight_layout(pad=3.0)
    plt.suptitle('Model Performans Metrikleri Karşılaştırması\n(Model Performance Metrics Comparison)', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(os.path.join(RESULTS_DIR, 'metrics_comparison_chart.png'), dpi=300, bbox_inches='tight')
    plt.close()

def create_training_curves_comparison(training_data):
    """Create training curves comparison for all models"""
    if not training_data:
        print("No training data available for comparison")
        return
    
    # Create subplots for loss and MAE curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3']
    
    # Plot training and validation loss
    for i, (model_name, df) in enumerate(training_data.items()):
        color = colors[i % len(colors)]
        
        if 'train_loss' in df.columns and 'val_loss' in df.columns:
            epochs = df['epoch'] if 'epoch' in df.columns else range(1, len(df) + 1)
            
            ax1.plot(epochs, df['train_loss'], 
                    color=color, linestyle='-', alpha=0.8, linewidth=2,
                    label=f'{model_name} - Training')
            ax1.plot(epochs, df['val_loss'], 
                    color=color, linestyle='--', alpha=0.8, linewidth=2,
                    label=f'{model_name} - Validation')
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Eğitim ve Doğrulama Kayıp Eğrileri\n(Training and Validation Loss Curves)', fontsize=14, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot validation MAE
    for i, (model_name, df) in enumerate(training_data.items()):
        color = colors[i % len(colors)]
        
        if 'val_mae' in df.columns:
            epochs = df['epoch'] if 'epoch' in df.columns else range(1, len(df) + 1)
            ax2.plot(epochs, df['val_mae'], 
                    color=color, linestyle='-', alpha=0.8, linewidth=2, marker='o', markersize=3,
                    label=f'{model_name}')
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation MAE', fontsize=12)
    ax2.set_title('Doğrulama MAE Eğrileri\n(Validation MAE Curves)', fontsize=14, fontweight='bold')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'training_curves_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

def create_timing_comparison(model_metrics):
    """Create timing comparison chart"""
    if not model_metrics:
        print("No model metrics available for timing comparison")
        return
    
    # Prepare timing data
    models = []
    training_times = []
    inference_times = []
    
    for model_name, metrics in model_metrics.items():
        if 'training_time' in metrics and 'inference_time' in metrics:
            if not (np.isnan(metrics['training_time']) or np.isnan(metrics['inference_time'])):
                models.append(model_name)
                training_times.append(metrics['training_time'])
                inference_times.append(metrics['inference_time'])
    
    if not models:
        print("No timing data available")
        return
    
    # Create timing comparison chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3']
    
    # Training time comparison
    bars1 = ax1.bar(models, training_times, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=1.2)
    ax1.set_title('Eğitim Zamanı Karşılaştırması\n(Training Time Comparison)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Zaman (saniye)', fontsize=12)
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, time in zip(bars1, training_times):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
               f'{time:.1f}s', ha='center', va='bottom', fontweight='bold')
    
    # Inference time comparison  
    bars2 = ax2.bar(models, inference_times, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=1.2)
    ax2.set_title('Çıkarım Zamanı Karşılaştırması\n(Inference Time Comparison)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Zaman (saniye)', fontsize=12)
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, time in zip(bars2, inference_times):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
               f'{time:.3f}s', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'timing_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

def create_comprehensive_summary_table(model_metrics):
    """Create a comprehensive summary table"""
    if not model_metrics:
        print("No model metrics available for summary table")
        return
    
    # Create DataFrame
    summary_data = []
    for model_name, metrics in model_metrics.items():
        row = {
            'Model': model_name,
            'Test MAE': f"{metrics.get('test_mae', np.nan):.4f}",
            'Test RMSE': f"{metrics.get('test_rmse', np.nan):.4f}",
            'Test MSE': f"{metrics.get('test_mse', np.nan):.4f}",
            'Test R²': f"{metrics.get('test_r2', np.nan):.4f}",
            'Test MAPE (%)': f"{metrics.get('test_mape', np.nan):.2f}",
            'Test SMAPE (%)': f"{metrics.get('test_smape', np.nan):.2f}",
            'Training Time (s)': f"{metrics.get('training_time', np.nan):.1f}",
            'Inference Time (s)': f"{metrics.get('inference_time', np.nan):.4f}"
        }
        summary_data.append(row)
    
    df = pd.DataFrame(summary_data)
    
    # Save to CSV
    df.to_csv(os.path.join(RESULTS_DIR, 'model_comparison_summary.csv'), index=False)
    
    # Create table visualization
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.axis('tight')
    ax.axis('off')
    
    # Create table
    table = ax.table(cellText=df.values, colLabels=df.columns, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2)
    
    # Style the table
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color code best performances
    numeric_cols = ['Test MAE', 'Test RMSE', 'Test MSE', 'Test MAPE (%)', 'Test SMAPE (%)', 'Training Time (s)', 'Inference Time (s)']
    for col_idx, col_name in enumerate(df.columns):
        if col_name in numeric_cols:
            values = []
            for row_idx in range(len(df)):
                try:
                    val = float(df.iloc[row_idx][col_name])
                    if not np.isnan(val):
                        values.append((val, row_idx + 1))
                except:
                    continue
            
            if values:
                if col_name == 'Test R²':  # Higher is better
                    best_row = max(values, key=lambda x: x[0])[1]
                else:  # Lower is better
                    best_row = min(values, key=lambda x: x[0])[1]
                
                table[(best_row, col_idx)].set_facecolor('#90EE90')  # Light green for best
    
    plt.title('Model Karşılaştırma Özet Tablosu\n(Model Comparison Summary Table)', 
              fontsize=16, fontweight='bold', pad=20)
    plt.savefig(os.path.join(RESULTS_DIR, 'model_comparison_table.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Model comparison summary saved to:", os.path.join(RESULTS_DIR, 'model_comparison_summary.csv'))

def main():
    """Main execution function"""
    print("=" * 60)
    print("MODEL COMPARISON AND ANALYSIS")
    print("=" * 60)
    
    # Load metrics from all models
    print("Loading model metrics...")
    model_metrics = load_model_metrics()
    
    if model_metrics:
        print(f"Loaded metrics for {len(model_metrics)} models: {list(model_metrics.keys())}")
        
        # Create metrics comparison chart
        print("Creating metrics comparison chart...")
        create_metrics_comparison_chart(model_metrics)
        
        # Create timing comparison
        print("Creating timing comparison...")
        create_timing_comparison(model_metrics)
        
        # Create comprehensive summary table
        print("Creating comprehensive summary table...")
        create_comprehensive_summary_table(model_metrics)
        
    # Load training curves
    print("Loading training curves...")
    training_data = load_training_curves()
    
    if training_data:
        print(f"Loaded training data for {len(training_data)} models: {list(training_data.keys())}")
        
        # Create training curves comparison
        print("Creating training curves comparison...")
        create_training_curves_comparison(training_data)
    
    print("\n" + "=" * 60)
    print("MODEL COMPARISON COMPLETE")
    print("=" * 60)
    print(f"All comparison charts saved to: {RESULTS_DIR}/")
    print("Generated files:")
    print("- metrics_comparison_chart.png")
    print("- training_curves_comparison.png") 
    print("- timing_comparison.png")
    print("- model_comparison_table.png")
    print("- model_comparison_summary.csv")

if __name__ == "__main__":
    main() 