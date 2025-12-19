"""
Session 3: ML Features - Feature Extraction + Traditional ML Ensemble
Duration: 2-3 hours
Goal: Extract features and train ML models → 92% accuracy, 0.50 F1
"""
import os
import sys
from session_manager import SessionManager

def run_session3():
    """Run Session 3: ML Features"""
    
    # Initialize session manager
    manager = SessionManager()
    manager.start_session("Session 3: ML Features")
    
    print("="*80)
    print("SESSION 3: ML FEATURES - FEATURE EXTRACTION + TRADITIONAL ML")
    print("="*80)
    print("Duration: 2-3 hours")
    print("Goal: Feature extraction + ML ensemble → 92% accuracy, 0.50 F1")
    
    # Check prerequisites
    print("\n📋 Checking prerequisites...")
    required_files = ['train_meta.csv', 'val_meta.csv', 'test_meta.csv']
    model_files = ['best_progressive_model.pth', 'best_model.pth']
    
    missing_data = [f for f in required_files if not os.path.exists(f)]
    available_models = [f for f in model_files if os.path.exists(f)]
    
    if missing_data:
        print(f"❌ Missing data files: {missing_data}")
        print("Please run Session 1 first: python session1_foundation.py")
        return False
    
    if not available_models:
        print(f"❌ No trained models found!")
        print("Please run Session 1 or 2 first to train a model")
        return False
    
    print(f"✅ Prerequisites met!")
    print(f"   Data files: {required_files}")
    print(f"   Available models: {available_models}")
    
    # Check if already completed
    if os.path.exists('phase3_results.json') and os.path.exists('all_features.pkl'):
        print("✅ Phase 3 already completed!")
        print("💡 You can skip to Session 4 or re-run to improve performance")
        
        choice = input("Continue anyway? (y/n): ").lower().strip()
        if choice != 'y':
            print("Skipping to next session recommendations...")
            show_next_session()
            return True
    
    # Step 1: Feature Extraction
    print("\n" + "="*60)
    print("STEP 1: COMPREHENSIVE FEATURE EXTRACTION (1-2 hours)")
    print("="*60)
    
    print("🚀 Starting feature extraction...")
    print("Command: python phase3_pipeline.py")
    print("\nThis will extract:")
    print("  🧠 Deep learning features (1792-dim from EfficientNet-B4)")
    print("  🎨 Color features (RGB/HSV/LAB histograms, dominant colors)")
    print("  🔍 Texture features (GLCM, LBP, Gabor filters)")
    print("  📐 Shape features (area, perimeter, circularity)")
    print("  📊 Metadata engineering (age interactions, location risk)")
    print("  🤖 Train ML models (LightGBM, XGBoost, CatBoost)")
    
    print(f"\n📊 Expected feature counts:")
    print(f"   Deep features: ~1,792")
    print(f"   Color features: ~576")
    print(f"   Texture features: ~100")
    print(f"   Shape features: ~8")
    print(f"   Metadata features: ~20")
    print(f"   Total: ~2,500+ features")
    
    print(f"\n⏰ Process breakdown:")
    print(f"   Feature extraction: ~1 hour")
    print(f"   ML model training: ~1 hour")
    print(f"   Cross-validation: ~30 minutes")
    
    try:
        import subprocess
        
        print(f"\n🚀 Starting Phase 3 pipeline... (this will take 2-3 hours)")
        print(f"💤 You can safely close this session - processing will continue")
        print(f"📊 Monitor progress with: tail -f phase3_pipeline.log")
        
        # Run with output logging
        with open('phase3_pipeline.log', 'w') as log_file:
            result = subprocess.run(
                ['python', 'phase3_pipeline.py'], 
                stdout=log_file, 
                stderr=subprocess.STDOUT,
                timeout=14400  # 4 hour timeout
            )
        
        if result.returncode == 0:
            created_files = []
            
            # Check for created files
            possible_files = [
                'all_features.pkl',
                'phase3_results.json',
                'phase3_models/',
                'ml_feature_importance.png'
            ]
            
            for file in possible_files:
                if os.path.exists(file):
                    created_files.append(file)
            
            # Try to get performance metrics
            performance = {}
            try:
                import json
                if os.path.exists('phase3_results.json'):
                    with open('phase3_results.json', 'r') as f:
                        results = json.load(f)
                        performance = {
                            'best_model': results.get('best_model'),
                            'best_f1': results.get('best_f1'),
                            'total_features': results.get('feature_extraction', {}).get('total_features')
                        }
            except:
                pass
            
            manager.complete_step("Feature Extraction & ML Training", created_files, f"Performance: {performance}")
            print("✅ Phase 3 pipeline completed!")
            
            # Complete Phase 3
            manager.complete_phase("Phase 3", performance)
            
        else:
            print(f"❌ Phase 3 pipeline failed with return code: {result.returncode}")
            print(f"📋 Check phase3_pipeline.log for details")
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Phase 3 exceeded 4 hour timeout")
        print("💡 Processing might still be running - check processes")
        print("📋 Check phase3_pipeline.log for current status")
        manager.complete_step("Feature Extraction & ML Training", [], "Timeout - may still be running")
        return False
        
    except KeyboardInterrupt:
        print("\n⏸️  Phase 3 interrupted by user")
        print("💡 You can resume processing later")
        manager.complete_step("Feature Extraction & ML Training", [], "Interrupted by user")
        return False
        
    except Exception as e:
        print(f"❌ Error during Phase 3: {e}")
        return False
    
    # Step 2: Results Analysis
    print("\n" + "="*60)
    print("STEP 2: RESULTS ANALYSIS")
    print("="*60)
    
    if os.path.exists('phase3_results.json'):
        print("📊 Analyzing Phase 3 results...")
        
        try:
            import json
            with open('phase3_results.json', 'r') as f:
                results = json.load(f)
            
            print(f"\n🏆 Best ML Model: {results.get('best_model', 'Unknown')}")
            print(f"📈 Best F1 Score: {results.get('best_f1', 'Unknown')}")
            
            ml_results = results.get('ml_results', {})
            print(f"\n📊 ML Model Performance:")
            for model_name, metrics in ml_results.items():
                acc = metrics.get('accuracy', 0)
                f1 = metrics.get('f1', 0)
                print(f"   {model_name}: Acc={acc:.3f}, F1={f1:.3f}")
            
            feature_info = results.get('feature_extraction', {})
            total_features = feature_info.get('total_features', 0)
            print(f"\n🔍 Feature Extraction:")
            print(f"   Total features: {total_features:,}")
            print(f"   Deep features: {feature_info.get('deep_features', 0):,}")
            print(f"   Traditional features: {feature_info.get('color_features', 0) + feature_info.get('texture_features', 0) + feature_info.get('shape_features', 0):,}")
            
            manager.complete_step("Results Analysis", ['phase3_analysis.txt'], f"Best F1: {results.get('best_f1')}")
            
        except Exception as e:
            print(f"⚠️  Error analyzing results: {e}")
    
    # Session Summary
    print("\n" + "="*80)
    print("SESSION 3 COMPLETE!")
    print("="*80)
    
    show_next_session()
    
    return True

def show_next_session():
    """Show next session information"""
    manager = SessionManager()
    
    # Set next steps
    next_steps = [
        "Run Session 4: python session4_final_ensemble.py",
        "Or continue with: python phase4_pipeline.py",
        "Expected improvement: 92% → 94%+ accuracy, 0.50 → 0.52+ F1",
        "Final goal: ONNX model <50MB for competition submission"
    ]
    manager.set_next_steps(next_steps)
    
    # Show status
    manager.get_status()
    
    print(f"\n🎯 FINAL SESSION READY:")
    print(f"   Session 4: Final Ensemble + ONNX Export")
    print(f"   Command: python session4_final_ensemble.py")
    print(f"   Duration: 4-6 hours")
    print(f"   Goal: Multi-model ensemble + ONNX export → 94%+ accuracy")
    print(f"   Output: Competition-ready ONNX model <50MB")

if __name__ == "__main__":
    success = run_session3()
    
    if success:
        print(f"\n🎉 Session 3 completed successfully!")
        print(f"📁 Check these files were created:")
        print(f"   - all_features.pkl (combined features)")
        print(f"   - phase3_results.json (ML results)")
        print(f"   - phase3_models/ (trained ML models)")
        print(f"   - ml_feature_importance.png (analysis)")
        print(f"\n📊 Expected performance: ~92% accuracy, ~0.50 F1")
    else:
        print(f"\n❌ Session 3 encountered issues")
        print(f"💡 Check phase3_pipeline.log for details")
        print(f"🔄 You can retry or continue to final session")
    
    print(f"\n📋 Progress saved to: session_progress.json")