"""
Session 4: Final Ensemble - Multi-model Ensemble + ONNX Export
Duration: 4-6 hours
Goal: Train ensemble and export ONNX model → 94%+ accuracy, 0.52+ F1, <50MB
"""
import os
import sys
from session_manager import SessionManager

def run_session4():
    """Run Session 4: Final Ensemble"""
    
    # Initialize session manager
    manager = SessionManager()
    manager.start_session("Session 4: Final Ensemble")
    
    print("="*80)
    print("SESSION 4: FINAL ENSEMBLE - MULTI-MODEL + ONNX EXPORT")
    print("="*80)
    print("Duration: 4-6 hours")
    print("Goal: Multi-model ensemble + ONNX export → 94%+ accuracy, 0.52+ F1")
    
    # Check prerequisites
    print("\n📋 Checking prerequisites...")
    required_files = ['train_meta.csv', 'val_meta.csv', 'test_meta.csv']
    model_files = ['best_progressive_model.pth', 'best_model.pth']
    feature_files = ['all_features.pkl', 'phase3_results.json']
    
    missing_data = [f for f in required_files if not os.path.exists(f)]
    available_models = [f for f in model_files if os.path.exists(f)]
    available_features = [f for f in feature_files if os.path.exists(f)]
    
    if missing_data:
        print(f"❌ Missing data files: {missing_data}")
        print("Please run Session 1 first")
        return False
    
    if not available_models:
        print(f"❌ No trained models found!")
        print("Please run Session 1 or 2 first")
        return False
    
    print(f"✅ Prerequisites met!")
    print(f"   Data files: ✅")
    print(f"   Trained models: {available_models}")
    print(f"   Feature files: {available_features if available_features else '⚠️  Optional'}")
    
    # Check if already completed
    if os.path.exists('phase4_final_results.json'):
        onnx_files = [f for f in os.listdir('.') if f.endswith('.onnx')]
        if onnx_files:
            print("✅ Phase 4 already completed!")
            print(f"   ONNX models: {onnx_files}")
            
            choice = input("Continue anyway? (y/n): ").lower().strip()
            if choice != 'y':
                print("Showing final results...")
                show_final_results()
                return True
    
    # Step 1: Multi-Model Ensemble Training
    print("\n" + "="*60)
    print("STEP 1: MULTI-MODEL ENSEMBLE TRAINING (3-4 hours)")
    print("="*60)
    
    print("🚀 Starting Phase 4 pipeline...")
    print("Command: python phase4_pipeline.py")
    print("\nThis comprehensive pipeline will:")
    print("  🤖 Train multiple DL models:")
    print("     - EfficientNet-B4 (main model)")
    print("     - EfficientNet-B3 (faster variant)")
    print("     - ResNet50 (different architecture)")
    print("     - ConvNeXt-Tiny (modern architecture)")
    print("  🧠 Train meta-learner (LightGBM/XGBoost)")
    print("  🎯 Optimize thresholds per class")
    print("  📦 Create compact models for ONNX export")
    print("  🗜️  Apply model compression (quantization)")
    print("  📤 Export to ONNX format (<50MB)")
    
    print(f"\n📊 Expected final performance:")
    print(f"   Accuracy: 94%+ (target: 94%)")
    print(f"   F1 Score: 0.52+ (target: 0.5+)")
    print(f"   Model size: <50MB (requirement)")
    
    print(f"\n⏰ Process breakdown:")
    print(f"   Multi-model training: ~3 hours")
    print(f"   Ensemble optimization: ~1 hour")
    print(f"   Model compression: ~30 minutes")
    print(f"   ONNX export: ~30 minutes")
    
    print(f"\n💡 This is the final step to competition readiness!")
    
    try:
        import subprocess
        
        print(f"\n🚀 Starting Phase 4 pipeline... (this will take 4-6 hours)")
        print(f"💤 You can safely close this session - processing will continue")
        print(f"📊 Monitor progress with: tail -f phase4_pipeline.log")
        
        # Run with output logging
        with open('phase4_pipeline.log', 'w') as log_file:
            result = subprocess.run(
                ['python', 'phase4_pipeline.py'], 
                stdout=log_file, 
                stderr=subprocess.STDOUT,
                timeout=25200  # 7 hour timeout
            )
        
        if result.returncode == 0:
            created_files = []
            
            # Check for created files
            possible_files = [
                'phase4_final_results.json',
                'phase4_ensemble/',
                'compact_final.onnx',
                'student_final.onnx',
                'student_final_quantized.onnx'
            ]
            
            for file in possible_files:
                if os.path.exists(file):
                    created_files.append(file)
            
            # Check for any ONNX files
            onnx_files = [f for f in os.listdir('.') if f.endswith('.onnx')]
            created_files.extend(onnx_files)
            
            # Try to get performance metrics
            performance = {}
            try:
                import json
                if os.path.exists('phase4_final_results.json'):
                    with open('phase4_final_results.json', 'r') as f:
                        results = json.load(f)
                        ensemble_results = results.get('ensemble_results', {})
                        performance = {
                            'accuracy': ensemble_results.get('accuracy'),
                            'f1': ensemble_results.get('f1'),
                            'goals_achieved': results.get('goals_achieved', {}),
                            'onnx_models': len(results.get('onnx_models', {}))
                        }
            except:
                pass
            
            manager.complete_step("Multi-Model Ensemble + ONNX Export", created_files, f"Performance: {performance}")
            print("✅ Phase 4 pipeline completed!")
            
            # Complete Phase 4
            manager.complete_phase("Phase 4", performance)
            
        else:
            print(f"❌ Phase 4 pipeline failed with return code: {result.returncode}")
            print(f"📋 Check phase4_pipeline.log for details")
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ Phase 4 exceeded 7 hour timeout")
        print("💡 Processing might still be running - check processes")
        print("📋 Check phase4_pipeline.log for current status")
        manager.complete_step("Multi-Model Ensemble + ONNX Export", [], "Timeout - may still be running")
        return False
        
    except KeyboardInterrupt:
        print("\n⏸️  Phase 4 interrupted by user")
        print("💡 You can resume processing later")
        manager.complete_step("Multi-Model Ensemble + ONNX Export", [], "Interrupted by user")
        return False
        
    except Exception as e:
        print(f"❌ Error during Phase 4: {e}")
        return False
    
    # Step 2: Final Validation
    print("\n" + "="*60)
    print("STEP 2: FINAL VALIDATION & COMPETITION READINESS")
    print("="*60)
    
    show_final_results()
    
    return True

def show_final_results():
    """Show final results and competition readiness"""
    
    print("🏆 FINAL COMPETITION RESULTS")
    print("="*60)
    
    # Check Phase 4 results
    if os.path.exists('phase4_final_results.json'):
        try:
            import json
            with open('phase4_final_results.json', 'r') as f:
                results = json.load(f)
            
            ensemble_results = results.get('ensemble_results', {})
            goals_achieved = results.get('goals_achieved', {})
            onnx_models = results.get('onnx_models', {})
            
            print(f"\n📊 ENSEMBLE PERFORMANCE:")
            if ensemble_results:
                accuracy = ensemble_results.get('accuracy', 0)
                f1 = ensemble_results.get('f1', 0)
                precision = ensemble_results.get('precision', 0)
                recall = ensemble_results.get('recall', 0)
                
                print(f"   Accuracy: {accuracy:.4f} {'✅' if accuracy >= 0.94 else '❌'} (target: 0.94)")
                print(f"   F1 Score: {f1:.4f} {'✅' if f1 >= 0.5 else '❌'} (target: 0.5+)")
                print(f"   Precision: {precision:.4f}")
                print(f"   Recall: {recall:.4f}")
            
            print(f"\n🎯 COMPETITION GOALS:")
            print(f"   Accuracy ≥ 94%: {'✅' if goals_achieved.get('accuracy_94') else '❌'}")
            print(f"   F1 Score ≥ 0.5: {'✅' if goals_achieved.get('f1_05') else '❌'}")
            print(f"   Model Size ≤ 50MB: {'✅' if goals_achieved.get('size_compliant') else '❌'}")
            
            print(f"\n📦 ONNX MODELS FOR SUBMISSION:")
            if onnx_models:
                for model_name, model_info in onnx_models.items():
                    size_mb = model_info.get('size_mb', 0)
                    path = model_info.get('path', '')
                    description = model_info.get('description', '')
                    
                    status = "✅" if size_mb <= 50 else "❌"
                    print(f"   {status} {model_name}:")
                    print(f"      Path: {path}")
                    print(f"      Size: {size_mb:.1f}MB")
                    print(f"      Description: {description}")
            else:
                print("   ❌ No valid ONNX models found")
            
            # Recommendations
            recommendations = results.get('recommendations', [])
            if recommendations:
                print(f"\n💡 RECOMMENDATIONS:")
                for rec in recommendations:
                    print(f"   - {rec}")
            
        except Exception as e:
            print(f"⚠️  Error reading results: {e}")
    
    # Check for ONNX files manually
    onnx_files = [f for f in os.listdir('.') if f.endswith('.onnx')]
    if onnx_files:
        print(f"\n📁 AVAILABLE ONNX FILES:")
        for onnx_file in onnx_files:
            size_mb = os.path.getsize(onnx_file) / (1024 * 1024)
            status = "✅" if size_mb <= 50 else "❌"
            print(f"   {status} {onnx_file}: {size_mb:.1f}MB")
    
    # Final competition readiness check
    print(f"\n🏆 COMPETITION READINESS:")
    
    ready_for_submission = False
    if os.path.exists('phase4_final_results.json'):
        try:
            with open('phase4_final_results.json', 'r') as f:
                results = json.load(f)
            goals = results.get('goals_achieved', {})
            ready_for_submission = all([
                goals.get('accuracy_94', False),
                goals.get('f1_05', False), 
                goals.get('size_compliant', False)
            ])
        except:
            pass
    
    if ready_for_submission:
        print("🎉 CONGRATULATIONS! You are ready for competition submission!")
        print("🏆 All goals achieved:")
        print("   ✅ Accuracy ≥ 94%")
        print("   ✅ F1 Score ≥ 0.5")
        print("   ✅ ONNX model ≤ 50MB")
        
        # Find best model for submission
        if onnx_files:
            best_model = min(onnx_files, key=lambda x: os.path.getsize(x))
            size_mb = os.path.getsize(best_model) / (1024 * 1024)
            print(f"\n🎯 RECOMMENDED FOR SUBMISSION:")
            print(f"   Model: {best_model}")
            print(f"   Size: {size_mb:.1f}MB")
            print(f"   Ready to upload! 🚀")
    else:
        print("⚠️  Not quite ready for submission yet")
        print("💡 Check the recommendations above for improvements")

if __name__ == "__main__":
    success = run_session4()
    
    if success:
        print(f"\n🎉 Session 4 completed successfully!")
        print(f"📁 Check these files were created:")
        print(f"   - phase4_final_results.json (complete results)")
        print(f"   - *.onnx (ONNX models for submission)")
        print(f"   - phase4_ensemble/ (ensemble components)")
        
        # Final status
        manager = SessionManager()
        manager.get_status()
        
        print(f"\n🏆 COMPETITION PIPELINE COMPLETE!")
        print(f"🎯 You should now have everything needed for submission")
        
    else:
        print(f"\n❌ Session 4 encountered issues")
        print(f"💡 Check phase4_pipeline.log for details")
        print(f"🔄 You can retry the final session")
    
    print(f"\n📋 All progress saved to: session_progress.json")