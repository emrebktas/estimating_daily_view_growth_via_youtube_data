import os
import subprocess
import sys

def run_model_training(model_script):
    """Run a model training script"""
    try:
        print(f"Running {model_script}...")
        result = subprocess.run([sys.executable, model_script], 
                              capture_output=True, text=True, timeout=3600)
        if result.returncode == 0:
            print(f"Successfully completed {model_script}")
            return True
        else:
            print(f"Error running {model_script}: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print(f"Timeout running {model_script}")
        return False
    except Exception as e:
        print(f"Exception running {model_script}: {e}")
        return False

def main():
    """Generate missing training metrics files"""
    print("=" * 60)
    print("GENERATING MISSING TRAINING METRICS")
    print("=" * 60)
    
    # Check which training metrics files are missing
    missing_models = []
    
    required_files = {
        'informer_training_metrics.csv': 'informer_model.py',
        'fedformer_training_metrics.csv': 'fedformer_model.py'
    }
    
    for csv_file, script_file in required_files.items():
        csv_path = os.path.join('model_results', csv_file)
        if not os.path.exists(csv_path):
            missing_models.append((csv_file, script_file))
            print(f"Missing: {csv_file}")
        else:
            print(f"Found: {csv_file}")
    
    if not missing_models:
        print("All training metrics files are present!")
        return
    
    print(f"\nNeed to generate {len(missing_models)} missing training metrics files:")
    for csv_file, script_file in missing_models:
        print(f"  - {csv_file} (from {script_file})")
    
    # Run the missing model training scripts
    for csv_file, script_file in missing_models:
        if os.path.exists(script_file):
            print(f"\nGenerating {csv_file}...")
            success = run_model_training(script_file)
            if success:
                print(f"✓ Successfully generated {csv_file}")
            else:
                print(f"✗ Failed to generate {csv_file}")
        else:
            print(f"✗ Script {script_file} not found")
    
    print("\n" + "=" * 60)
    print("MISSING METRICS GENERATION COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main() 