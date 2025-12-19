"""
Session 2: Advanced Training - Progressive Training with Advanced Techniques
Duration: 3-4 hours
Goal: Train advanced model with progressive resizing, TTA, advanced augmentation
"""
import os
import sys
from session_manager import SessionManager

def run_session2():
    """Run Session 2: Advanced Training"""
    
    # Initialize session manager
    manager = SessionManager()
    manager.start_session("Session 2: Advanced Training")
    
    print("="*80)
    print("SESSION 2: ADVANCED TRAINING - PROGRESSIVE + ADVANCED TECHNIQUES")
    print("="*80)
    print("Duration: 3-4 hours")
    print("Goal: Progressive training → 90% accuracy, 0.47 F1")
    
    # Check prerequisites
    print("\n📋 Checking prerequisites...")
    required_files = ['train_meta.csv', 'val_meta.csv', 'test_meta.csv']
    missing = [f for f in required_files if not os.path.exists(f)]
    
    if missing:
        print(f"❌ Missing required files: {missing}")
        print("Please run Session 1 first: python session1_foundation.py")
        return False
    
    print("✅ Prerequisites met!")
    
    # Check if already completed
    model_file = 'best_progressive_model.pth'
    if os.path.exists(model_file):
        print("✅ Progressive model already exists!")
        print("💡 You can skip to Session 3 or re-run to improve performance")
        
        choice = input("Continue anyway? (y/n): ").lower().strip()
        if choice != 'y':
            print("Skipping to next session recommendations...")
            manager.complete_step("Progressive Training", [model_file], "Model already existed")
            manager.complete_phase("Phase 2", {"note": "Pre-existing model"})
            show_next_session()
            return True
    
    # Step 1: Progressive Training
    print("\n" + "="*60)
    print("STEP 1: PROGRESSIVE TRAINING (3-4 hours)")
    print("="*60)
    
    print("🚀 Starting progressive training...")
    print("Command: python progressive_train.py")
    print("\nThis advanced training includes:")
    print("  ✨ Progressive resizing: 224→384→512")
    print("  ✨ Learning rate finder")
    print("  ✨ Advanced augmentation: Mixup, CutMix, GridMask, Elastic")
    print("  ✨ Label smoothing")
    print("  ✨ Test-time augmentation (TTA)")
    print("  ✨ Mixed precision training")
    
    print(f"\n📊 Expected improvements:")
    print(f"   Accuracy: 88% → 90%")
    print(f"   F1 Score: 0.38 → 0.47")
    
    print("\n⏰ Training stages:")
    print("   Stage 1: 224x224 for 20 epochs (~1 hour)")
    print("   Stage 2: 384x384 for 20 epochs (~1 hour)")  
    print("   Stage 3: 512x512 for 60 epochs (~2 hours)")
    print("   Total: ~4 hours")
    
    print("\n💡 Monitoring tips:")
    print("   - Watch for 'New best F1' messages")
    print("   - Training history plot will be saved")
    print("   - Early stopping if no improvement")
    
    try:
        import subprocess
        
        print(f"\n🚀 Starting training... (this will take 3-4 hours)")
        print(f"💤 You can safely close this session - training will continue")
        print(f"📊 Monitor progress with: tail -f progressive_training.log")
        
        # Run with output logging
        with open('progressive_training.log', 'w') as log_file:
            result = subprocess.run(
                ['python', 'progressive_train.py'], 
                stdout=log_file, 
                stderr=subprocess.STDOUT,
                timeout=18000  # 5 hour timeout
            )
        
        if result.returncode == 0:
            created_files = []
            
            # Check for created files
            possible_files = [
                'best_progressive_model.pth',
                'progressive_training_history.png', 
                'progressive_training_results.json'
            ]
            
            for file in possible_files:
                if os.path.exists(file):
                    created_files.append(file)
            
            # Try to get performance metrics
            performance = {}
            try:
                import json
                if os.path.exists('progressive_training_results.json'):
                    with open('progressive_training_results.json', 'r') as f:
                        results = json.load(f)
                        performance = {
                            'accuracy': results.get('tta_accuracy'),
                            'f1': results.get('tta_f1'),
                            'best_f1': results.get('best_f1')
                        }
            except:
                pass
            
            manager.complete_step("Progressive Training", created_files, f"Performance: {performance}")
            print("✅ Progressive training completed!")
            
            # Complete Phase 2
            manager.complete_phase("Phase 2", performance)
            
        else:
            print(f"❌ Training failed with return code: {result.returncode}")
            print(f"📋 Check progressive_training.log for details")
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Training exceeded 5 hour timeout")
        print("💡 Training might still be running - check processes")
        print("📋 Check progressive_training.log for current status")
        manager.complete_step("Progressive Training", [], "Timeout - may still be running")
        return False
        
    except KeyboardInterrupt:
        print("\n⏸️  Training interrupted by user")
        print("💡 You can resume training later")
        manager.complete_step("Progressive Training", [], "Interrupted by user")
        return False
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        return False
    
    # Step 2: Evaluation with TTA
    print("\n" + "="*60)
    print("STEP 2: EVALUATION WITH TTA")
    print("="*60)
    
    if os.path.exists('best_progressive_model.pth'):
        print("🚀 Running evaluation with Test-Time Augmentation...")
        
        try:
            import subprocess
            result = subprocess.run(['python', 'evaluate.py'], 
                                  capture_output=True, text=True, timeout=1800)
            
            if result.returncode == 0:
                print("✅ Evaluation completed!")
                created_files = ['test_results.json', 'test_confusion_matrix.png']
                manager.complete_step("TTA Evaluation", created_files, "Evaluation with TTA")
            else:
                print(f"⚠️  Evaluation had issues: {result.stderr}")
                
        except Exception as e:
            print(f"⚠️  Evaluation error: {e}")
    
    # Session Summary
    print("\n" + "="*80)
    print("SESSION 2 COMPLETE!")
    print("="*80)
    
    show_next_session()
    
    return True

def show_next_session():
    """Show next session information"""
    manager = SessionManager()
    
    # Set next steps
    next_steps = [
        "Run Session 3: python session3_ml_features.py",
        "Or continue with: python phase3_pipeline.py", 
        "Expected improvement: 90% → 92% accuracy, 0.47 → 0.50 F1"
    ]
    manager.set_next_steps(next_steps)
    
    # Show status
    manager.get_status()
    
    print(f"\n🎯 NEXT SESSION READY:")
    print(f"   Session 3: ML Features & Traditional ML")
    print(f"   Command: python session3_ml_features.py")
    print(f"   Duration: 2-3 hours")
    print(f"   Goal: Feature extraction + ML ensemble → 92% accuracy")

if __name__ == "__main__":
    success = run_session2()
    
    if success:
        print(f"\n🎉 Session 2 completed successfully!")
        print(f"📁 Check these files were created:")
        print(f"   - best_progressive_model.pth")
        print(f"   - progressive_training_history.png")
        print(f"   - progressive_training_results.json")
        print(f"\n📊 Expected performance: ~90% accuracy, ~0.47 F1")
    else:
        print(f"\n❌ Session 2 encountered issues")
        print(f"💡 Check progressive_training.log for details")
        print(f"🔄 You can retry or continue to next session")
    
    print(f"\n📋 Progress saved to: session_progress.json")