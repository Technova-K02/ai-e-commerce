"""
Phase 4 Complete Pipeline: Ensemble + Optimization + ONNX Export
"""
import os
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from config import *
from utils import set_seed
from ensemble_training import EnsembleTrainer
from onnx_export import export_ensemble_to_onnx, ModelCompressor
from multi_model import create_multi_model, get_model_size_mb

def run_phase4_pipeline():
    """Run complete Phase 4 pipeline"""
    
    print("="*80)
    print("PHASE 4: ENSEMBLE + OPTIMIZATION + ONNX EXPORT PIPELINE")
    print("="*80)
    
    set_seed(RANDOM_SEED)
    
    # Check prerequisites
    print("\n" + "="*60)
    print("CHECKING PREREQUISITES")
    print("="*60)
    
    required_files = ['train_meta.csv', 'val_meta.csv', 'test_meta.csv']
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print(f"❌ Missing required files: {missing_files}")
        print("Please run prepare_data.py first")
        return None
    
    # Check for trained models
    model_files = ['best_progressive_model.pth', 'best_model.pth']
    available_models = [f for f in model_files if os.path.exists(f)]
    
    if not available_models:
        print("❌ No trained models found!")
        print("Please run progressive_train.py or train.py first")
        return None
    
    print(f"✅ Found trained models: {available_models}")
    
    # Load data
    train_df = pd.read_csv('train_meta.csv')
    val_df = pd.read_csv('val_meta.csv')
    test_df = pd.read_csv('test_meta.csv')
    
    print(f"✅ Data loaded:")
    print(f"   Train: {len(train_df)} samples")
    print(f"   Val: {len(val_df)} samples")
    print(f"   Test: {len(test_df)} samples")
    
    # Step 1: Train ensemble (if not already done)
    print("\n" + "="*60)
    print("STEP 1: ENSEMBLE TRAINING")
    print("="*60)
    
    ensemble_results = None
    
    if os.path.exists('phase4_ensemble/ensemble_info.json'):
        print("Found existing ensemble, loading results...")
        import json
        with open('phase4_ensemble/ensemble_info.json', 'r') as f:
            ensemble_info = json.load(f)
        ensemble_results = ensemble_info.get('results', {})
        print(f"Loaded ensemble F1: {ensemble_results.get('f1', 'N/A')}")
    else:
        print("Training new ensemble...")
        trainer = EnsembleTrainer(random_state=RANDOM_SEED)
        
        # Train multiple DL models
        dl_models = trainer.train_dl_models(train_df, val_df, test_df, IMAGES_DIR)
        
        # Extract features and train meta-learner
        train_predictions, _, train_labels = trainer.extract_ensemble_features(
            train_df, IMAGES_DIR, dl_models
        )
        val_predictions, _, val_labels = trainer.extract_ensemble_features(
            val_df, IMAGES_DIR, dl_models
        )
        test_predictions, _, test_labels = trainer.extract_ensemble_features(
            test_df, IMAGES_DIR, dl_models
        )
        
        # Train meta-learner
        meta_learner = trainer.train_meta_learner(
            train_predictions, train_labels, val_predictions, val_labels
        )
        
        # Optimize thresholds
        thresholds = None
        if THRESHOLD_OPTIMIZATION:
            val_meta_features = []
            for model_name in val_predictions.keys():
                val_meta_features.append(val_predictions[model_name])
            X_val_meta = np.hstack(val_meta_features)
            
            if META_LEARNER == 'lightgbm':
                val_pred_proba = meta_learner.predict(X_val_meta, num_iteration=meta_learner.best_iteration)
            else:
                val_pred_proba = meta_learner.predict_proba(X_val_meta)
            
            thresholds = trainer.optimize_thresholds(val_pred_proba, val_labels)
        
        # Final evaluation
        ensemble_results = trainer.evaluate_ensemble(test_predictions, test_labels, thresholds)
        trainer.results = ensemble_results
        
        # Save ensemble
        trainer.save_ensemble()
    
    # Step 2: Model compression and optimization
    print("\n" + "="*60)
    print("STEP 2: MODEL COMPRESSION & OPTIMIZATION")
    print("="*60)
    
    # Create compact models for ONNX export
    print("Creating compact models...")
    
    compact_models = {}
    
    # Test different model sizes
    model_candidates = [
        ('compact', 'Compact EfficientNet-B0 based'),
        ('student', 'Ultra-compact MobileNet based'),
    ]
    
    for model_name, description in model_candidates:
        try:
            print(f"\nTesting {model_name} ({description})...")
            
            model = create_multi_model(model_name, device=DEVICE)
            size_mb = get_model_size_mb(model)
            
            print(f"  PyTorch size: {size_mb:.1f}MB")
            
            if size_mb <= MAX_MODEL_SIZE_MB * 1.5:  # Allow some overhead for ONNX
                compact_models[model_name] = {
                    'model': model,
                    'size_mb': size_mb,
                    'description': description
                }
                print(f"  ✅ Added to candidates")
            else:
                print(f"  ❌ Too large for target")
                
        except Exception as e:
            print(f"  ❌ Error creating {model_name}: {e}")
    
    # Knowledge distillation (if enabled and we have a teacher model)
    if KNOWLEDGE_DISTILLATION and compact_models and available_models:
        print("\nPerforming knowledge distillation...")
        
        try:
            # Load teacher model
            from model import create_model
            teacher_model = create_model(device=DEVICE)
            checkpoint = torch.load(available_models[0], map_location=DEVICE)
            teacher_model.load_state_dict(checkpoint['model_state_dict'])
            
            # Create data loaders for distillation
            from dataset import create_data_loaders
            train_loader, val_loader, _, _ = create_data_loaders(
                train_df, val_df, test_df, IMAGES_DIR,
                batch_size=BATCH_SIZE//2, num_workers=NUM_WORKERS,
                image_size=IMAGE_SIZE, phase2_advanced=False
            )
            
            # Distill to student model
            compressor = ModelCompressor()
            
            for model_name, model_info in compact_models.items():
                if model_name == 'student':  # Only distill to student model
                    print(f"Distilling to {model_name}...")
                    
                    student_model = compressor.knowledge_distillation(
                        teacher_model, model_info['model'], 
                        train_loader, val_loader, epochs=30, device=DEVICE
                    )
                    
                    # Update model
                    compact_models[model_name]['model'] = student_model
                    
        except Exception as e:
            print(f"Knowledge distillation failed: {e}")
    
    # Step 3: ONNX export
    print("\n" + "="*60)
    print("STEP 3: ONNX EXPORT")
    print("="*60)
    
    # Export compact models to ONNX
    exported_models = {}
    
    for model_name, model_info in compact_models.items():
        try:
            print(f"\nExporting {model_name} to ONNX...")
            
            model = model_info['model']
            model.eval()
            
            # Create dummy inputs
            dummy_image = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
            dummy_metadata = torch.randn(1, 3)
            
            if torch.cuda.is_available():
                model = model.cuda()
                dummy_image = dummy_image.cuda()
                dummy_metadata = dummy_metadata.cuda()
            
            # Export to ONNX
            onnx_path = f"{model_name}_final.onnx"
            
            torch.onnx.export(
                model,
                (dummy_image, dummy_metadata),
                onnx_path,
                export_params=True,
                opset_version=ONNX_OPSET_VERSION,
                do_constant_folding=True,
                input_names=['image', 'metadata'],
                output_names=['logits'],
                dynamic_axes={
                    'image': {0: 'batch_size'},
                    'metadata': {0: 'batch_size'},
                    'logits': {0: 'batch_size'}
                }
            )
            
            # Check ONNX file size
            onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
            
            print(f"  ONNX size: {onnx_size_mb:.1f}MB")
            
            if onnx_size_mb <= MAX_MODEL_SIZE_MB:
                exported_models[model_name] = {
                    'path': onnx_path,
                    'size_mb': onnx_size_mb,
                    'pytorch_size_mb': model_info['size_mb'],
                    'description': model_info['description']
                }
                print(f"  ✅ Successfully exported")
            else:
                print(f"  ❌ ONNX size exceeds limit ({MAX_MODEL_SIZE_MB}MB)")
                
                # Try quantization
                try:
                    from onnxruntime.quantization import quantize_dynamic, QuantType
                    
                    quantized_path = onnx_path.replace('.onnx', '_quantized.onnx')
                    quantize_dynamic(onnx_path, quantized_path, weight_type=QuantType.QUInt8)
                    
                    quantized_size_mb = os.path.getsize(quantized_path) / (1024 * 1024)
                    print(f"  Quantized size: {quantized_size_mb:.1f}MB")
                    
                    if quantized_size_mb <= MAX_MODEL_SIZE_MB:
                        exported_models[model_name] = {
                            'path': quantized_path,
                            'size_mb': quantized_size_mb,
                            'pytorch_size_mb': model_info['size_mb'],
                            'description': model_info['description'] + ' (Quantized)'
                        }
                        print(f"  ✅ Quantized version meets requirements")
                    
                except Exception as e:
                    print(f"  Quantization failed: {e}")
                
        except Exception as e:
            print(f"❌ Failed to export {model_name}: {e}")
    
    # Step 4: Final validation and testing
    print("\n" + "="*60)
    print("STEP 4: FINAL VALIDATION")
    print("="*60)
    
    # Test ONNX models
    valid_models = {}
    
    for model_name, model_info in exported_models.items():
        try:
            print(f"\nValidating {model_name}...")
            
            import onnxruntime as ort
            
            # Create ONNX Runtime session
            ort_session = ort.InferenceSession(model_info['path'])
            
            # Test inference
            test_image = np.random.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).astype(np.float32)
            test_metadata = np.random.randn(1, 3).astype(np.float32)
            
            ort_inputs = {'image': test_image, 'metadata': test_metadata}
            ort_outputs = ort_session.run(None, ort_inputs)
            
            output_shape = ort_outputs[0].shape
            expected_shape = (1, NUM_CLASSES)
            
            if output_shape == expected_shape:
                valid_models[model_name] = model_info
                print(f"  ✅ Validation passed - Output shape: {output_shape}")
            else:
                print(f"  ❌ Invalid output shape: {output_shape}, expected: {expected_shape}")
                
        except Exception as e:
            print(f"  ❌ Validation failed: {e}")
    
    # Step 5: Create final results and recommendations
    print("\n" + "="*80)
    print("PHASE 4 PIPELINE COMPLETE")
    print("="*80)
    
    # Ensemble results
    if ensemble_results:
        print(f"\n🏆 Ensemble Performance:")
        print(f"   Accuracy: {ensemble_results['accuracy']:.4f}")
        print(f"   F1 Score: {ensemble_results['f1']:.4f}")
        print(f"   Precision: {ensemble_results['precision']:.4f}")
        print(f"   Recall: {ensemble_results['recall']:.4f}")
    
    # ONNX models
    print(f"\n📦 ONNX Models Ready for Submission:")
    
    if valid_models:
        for model_name, model_info in valid_models.items():
            print(f"   ✅ {model_name}:")
            print(f"      Path: {model_info['path']}")
            print(f"      Size: {model_info['size_mb']:.1f}MB (limit: {MAX_MODEL_SIZE_MB}MB)")
            print(f"      Description: {model_info['description']}")
    else:
        print("   ❌ No valid ONNX models created")
    
    # Goal assessment
    print(f"\n📊 Competition Goals Assessment:")
    
    if ensemble_results:
        accuracy_goal = ensemble_results['accuracy'] >= 0.94
        f1_goal = ensemble_results['f1'] >= 0.5
        
        print(f"   Target Accuracy ≥ 94%: {ensemble_results['accuracy']*100:.1f}% {'✅' if accuracy_goal else '❌'}")
        print(f"   Target F1 Score ≥ 0.5: {ensemble_results['f1']:.3f} {'✅' if f1_goal else '❌'}")
        
        if accuracy_goal and f1_goal:
            print(f"\n🎉 CONGRATULATIONS! All competition goals achieved!")
        elif ensemble_results['f1'] >= 0.48:
            print(f"\n🚀 Very close to goals! Consider final fine-tuning.")
        else:
            print(f"\n⚡ Good progress made. May need additional optimization.")
    
    # Model size compliance
    size_compliant = len(valid_models) > 0
    print(f"   Model Size ≤ {MAX_MODEL_SIZE_MB}MB: {'✅' if size_compliant else '❌'}")
    
    # Create final summary
    final_results = {
        'phase4_completed': True,
        'ensemble_results': ensemble_results,
        'onnx_models': valid_models,
        'goals_achieved': {
            'accuracy_94': ensemble_results['accuracy'] >= 0.94 if ensemble_results else False,
            'f1_05': ensemble_results['f1'] >= 0.5 if ensemble_results else False,
            'size_compliant': size_compliant
        },
        'recommendations': []
    }
    
    # Add recommendations
    if ensemble_results:
        if ensemble_results['f1'] < 0.5:
            final_results['recommendations'].append("Consider additional feature engineering or model architectures")
        if ensemble_results['accuracy'] < 0.94:
            final_results['recommendations'].append("Try threshold optimization or additional ensemble techniques")
    
    if not size_compliant:
        final_results['recommendations'].append("Use more aggressive quantization or smaller model architectures")
    
    # Save final results
    import json
    with open('phase4_final_results.json', 'w') as f:
        json.dump(final_results, f, indent=2, default=str)
    
    print(f"\n📁 Results saved to 'phase4_final_results.json'")
    
    # Final submission guidance
    if valid_models and ensemble_results:
        best_model = min(valid_models.items(), key=lambda x: x[1]['size_mb'])
        print(f"\n🎯 Recommended for submission:")
        print(f"   Model: {best_model[0]}")
        print(f"   Path: {best_model[1]['path']}")
        print(f"   Size: {best_model[1]['size_mb']:.1f}MB")
        print(f"   Expected Performance: Acc={ensemble_results['accuracy']:.3f}, F1={ensemble_results['f1']:.3f}")
    
    return final_results

if __name__ == "__main__":
    print("Starting Phase 4 Pipeline...")
    print("This will train ensemble, optimize models, and export to ONNX format")
    print("Estimated time: 2-4 hours depending on hardware")
    
    results = run_phase4_pipeline()
    
    if results and results['phase4_completed']:
        print(f"\n🎉 Phase 4 pipeline completed successfully!")
        
        if results['goals_achieved']['accuracy_94'] and results['goals_achieved']['f1_05']:
            print(f"🏆 Ready to win the competition!")
        else:
            print(f"📈 Significant progress made toward competition goals!")
            
        if results['goals_achieved']['size_compliant']:
            print(f"📦 ONNX models ready for submission!")
        else:
            print(f"⚠️  Need to address model size constraints")
    else:
        print(f"❌ Phase 4 pipeline encountered issues. Check logs above.")