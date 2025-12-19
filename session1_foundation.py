"""
Session 1: Foundation - Data Preparation + Baseline Training
Duration: 2-3 hours
Goal: Create data splits and train baseline model
"""
import os
import sys
from session_manager import SessionManager

def run_session1():
    """Run Session 1: Foundation"""
    
    # Initialize session manager
    manager = SessionManager()
    manager.start_session("Session 1: Foundation")
    
    print("="*80)
    print("SESSION 1: FOUNDATION - DATA PREPARATION + BASELINE TRAINING")
    print("="*80)
    print("Duration: 2-3 hours")
    print("Goal: Create data splits and train baseline EfficientNet-B4 model")
    
    # Check prerequisites
    print("\n📋 Checking prerequisites...")
    required_files = ['meta_preprocessed.csv']
    if 'images_512' in os.listdir('.'):
        required_files.append('images_512')
    
    missing = [f for f in required_files if not os.path.exists(f)]
    if missing:
        print(f"❌ Missing required files: {missing}")
        print("Please ensure you have:")
        print("  - meta_preprocessed.csv (metadata file)")
        print("  - images_512/ (image directory)")
        return False
    
    print("✅ Prerequisites met!")
    
    # Step 1: Data Preparation
    print("\n" + "="*60)
    print("STEP 1: DATA PREPARATION (30 minutes)")
    print("="*60)
    
    data_files = ['train_meta.csv', 'val_meta.csv', 'test_meta.csv']
    if all(os.path.exists(f) for f in data_files):
        print("✅ Data splits already exist, skipping preparation")
        manager.complete_step("Data Preparation", data_files, "Splits already existed")
    else:
        print("🚀 Running data preparation...")
        print("Command: python prepare_data.py")
        print("\nThis will:")
        print("  - Analyze dataset and class distributions")
        print("  - Create stratified train/val/test splits")
        print("  - Generate visualization plots")
        print("  - Save split files")
        
        try:
            import subprocess
            result = subprocess.run(['python', 'prepare_data.py'], 
                                  capture_output=True, text=True, timeout=1800)  # 30 min timeout
            
            if result.returncode == 0:
                created_files = [f for f in data_files if os.path.exists(f)]
                created_files.extend(['data_analysis.png'])
                manager.complete_step("Data Preparation", created_files, "Successful data preparation")
                print("✅ Data preparation completed!")
            else:
                print(f"❌ Data preparation failed: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            print("⏰ Data preparation taking longer than expected, but likely still running...")
            manager.complete_step("Data Preparation", [], "Started but may need manual check")
        except Exception as e:
            print(f"❌ Error running data preparation: {e}")
            return False
    
    # Step 2: Baseline Training
    print("\n" + "="*60)
    print("STEP 2: BASELINE TRAINING (2-3 hours)")
    print("="*60)
    
    model_file = 'best_model.pth'
    if os.path.exists(model_file):
        print("✅ Baseline model already exists, skipping training")
        manager.complete_step("Baseline Training", [model_file], "Model already existed")
    else:
        print("🚀 Starting baseline training...")
        print("Command: python train.py")
        print("\nThis will:")
        print("  - Train EfficientNet-B4 with metadata fusion")
        print("  - Use Focal Loss for class imbalance")
        print("  - Apply early stopping")
        print("  - Save best model based on validation F1")
        print("  - Expected: ~88% accuracy, ~0.38 F1")
        
        print("\n⏰ Training will take 2-3 hours...")
        print("💡 You can monitor progress in the terminal output")
        
        try:
            import subprocess
            result = subprocess.run(['python', 'train.py'], 
                                  capture_output=False, timeout=14400)  # 4 hour timeout
            
            if result.returncode == 0:
                created_files = [f for f in ['best_model.pth', 'training_history.png', 'training_results.json'] 
                               if os.path.exists(f)]
                
                # Try to get performance metrics
                performance = {}
                try:
                    import json
                    if os.path.exists('training_results.json'):
                        with open('training_results.json', 'r') as f:
                            results = json.load(f)
                            performance = {
                                'accuracy': results.get('final_val_metrics', {}).get('accuracy'),
                                'f1': results.get('final_val_metrics', {}).get('f1')
                            }
                except:
                    pass
                
                manager.complete_step("Baseline Training", created_files, f"Performance: {performance}")
                print("✅ Baseline training completed!")
                
                # Complete Phase 1
                manager.complete_phase("Phase 1", performance)
                
            else:
                print(f"❌ Training failed with return code: {result.returncode}")
                return False
                
        except subprocess.TimeoutExpired:
            print("⏰ Training taking longer than expected...")
            print("💡 Check if training is still running in background")
            manager.complete_step("Baseline Training", [], "Started but may need manual check")
            return False
        except Exception as e:
            print(f"❌ Error during training: {e}")
            return False
    
    # Session Summary
    print("\n" + "="*80)
    print("SESSION 1 COMPLETE!")
    print("="*80)
    
    # Set next steps
    next_steps = [
        "Run Session 2: python session2_advanced.py",
        "Or continue with: python progressive_train.py",
        "Expected improvement: 88% → 90% accuracy, 0.38 → 0.47 F1"
    ]
    manager.set_next_steps(next_steps)
    
    # Show status
    manager.get_status()
    
    print(f"\n🎯 NEXT SESSION READY:")
    print(f"   Session 2: Advanced Training")
    print(f"   Command: python session2_advanced.py")
    print(f"   Duration: 3-4 hours")
    print(f"   Goal: Progressive training → 90% accuracy")
    
    return True

if __name__ == "__main__":
    success = run_session1()
    
    if success:
        print(f"\n🎉 Session 1 completed successfully!")
        print(f"📁 Check these files were created:")
        print(f"   - train_meta.csv, val_meta.csv, test_meta.csv")
        print(f"   - best_model.pth")
        print(f"   - training_results.json")
    else:
        print(f"\n❌ Session 1 encountered issues")
        print(f"💡 Check the error messages above and retry")
    
    print(f"\n📋 Progress saved to: session_progress.json")
    print(f"🔄 You can resume from any point in future sessions")