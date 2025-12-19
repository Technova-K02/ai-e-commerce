"""
Phase 3 Pipeline: Complete Feature Engineering + ML Training
"""
import os
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from config import *
from utils import set_seed
from feature_extraction import extract_all_features, load_features, combine_features
from ml_training import MLModelTrainer

def run_phase3_pipeline():
    """Run complete Phase 3 pipeline"""
    
    print("="*80)
    print("PHASE 3: FEATURE ENGINEERING + MACHINE LEARNING PIPELINE")
    print("="*80)
    
    set_seed(RANDOM_SEED)
    
    # Step 1: Load data
    print("\n" + "="*60)
    print("STEP 1: LOADING DATA")
    print("="*60)
    
    # Load metadata
    df = pd.read_csv(META_FILE)
    print(f"Total samples: {len(df)}")
    
    # Load data splits
    try:
        train_df = pd.read_csv('train_meta.csv')
        val_df = pd.read_csv('val_meta.csv')
        test_df = pd.read_csv('test_meta.csv')
        print(f"Using existing splits:")
        print(f"  Train: {len(train_df)} samples")
        print(f"  Val: {len(val_df)} samples")
        print(f"  Test: {len(test_df)} samples")
    except FileNotFoundError:
        print("Data splits not found! Please run prepare_data.py first.")
        return
    
    # Step 2: Feature extraction
    print("\n" + "="*60)
    print("STEP 2: FEATURE EXTRACTION")
    print("="*60)
    
    # Check if features already exist
    if os.path.exists('all_features.pkl'):
        print("Loading existing features...")
        features = load_features('all_features.pkl')
    else:
        print("Extracting features...")
        
        # Find best model for deep feature extraction
        model_paths = [
            'best_progressive_model.pth',
            'best_model.pth'
        ]
        
        model_path = None
        for path in model_paths:
            if os.path.exists(path):
                model_path = path
                break
        
        if model_path:
            print(f"Using model: {model_path}")
        else:
            print("No trained model found! Training basic features only.")
        
        # Extract features for each split
        print("Extracting features for training set...")
        train_features = extract_all_features(
            train_df, IMAGES_DIR, model_path, 'train_features.pkl'
        )
        
        print("Extracting features for validation set...")
        val_features = extract_all_features(
            val_df, IMAGES_DIR, model_path, 'val_features.pkl'
        )
        
        print("Extracting features for test set...")
        test_features = extract_all_features(
            test_df, IMAGES_DIR, model_path, 'test_features.pkl'
        )
        
        # Combine all features
        print("Combining all features...")
        features = combine_split_features(train_features, val_features, test_features)
        
        # Save combined features
        import pickle
        with open('all_features.pkl', 'wb') as f:
            pickle.dump(features, f)
        print("Combined features saved to 'all_features.pkl'")
    
    # Step 3: Prepare feature matrices
    print("\n" + "="*60)
    print("STEP 3: PREPARING FEATURE MATRICES")
    print("="*60)
    
    # Combine different feature types
    X, feature_names = combine_features(
        features,
        include_deep=True,
        include_traditional=True,
        include_metadata=True
    )
    y = features['labels']
    
    print(f"Combined feature matrix: {X.shape}")
    print(f"Feature types breakdown:")
    
    # Count feature types
    deep_count = sum(1 for name in feature_names if name.startswith('deep_'))
    color_count = sum(1 for name in feature_names if name.startswith('color_'))
    texture_count = sum(1 for name in feature_names if name.startswith('texture_'))
    shape_count = sum(1 for name in feature_names if name.startswith('shape_'))
    meta_count = sum(1 for name in feature_names if name.startswith('meta_'))
    
    print(f"  Deep learning features: {deep_count}")
    print(f"  Color features: {color_count}")
    print(f"  Texture features: {texture_count}")
    print(f"  Shape features: {shape_count}")
    print(f"  Metadata features: {meta_count}")
    
    # Split features according to data splits
    train_size = len(train_df)
    val_size = len(val_df)
    
    X_train = X[:train_size]
    X_val = X[train_size:train_size + val_size]
    X_test = X[train_size + val_size:]
    
    y_train = y[:train_size]
    y_val = y[train_size:train_size + val_size]
    y_test = y[train_size + val_size:]
    
    print(f"Feature splits:")
    print(f"  Train: {X_train.shape}")
    print(f"  Val: {X_val.shape}")
    print(f"  Test: {X_test.shape}")
    
    # Step 4: Train ML models
    print("\n" + "="*60)
    print("STEP 4: TRAINING ML MODELS")
    print("="*60)
    
    # Initialize trainer
    trainer = MLModelTrainer(random_state=RANDOM_SEED)
    
    # Prepare data (scaling, feature selection, encoding)
    X_train_prep, y_train_prep = trainer.prepare_data(X_train, y_train, feature_names)
    
    # Apply same preprocessing to val and test
    X_val_prep = trainer.scalers['main'].transform(X_val)
    X_test_prep = trainer.scalers['main'].transform(X_test)
    
    if 'main' in trainer.feature_selectors:
        X_val_prep = trainer.feature_selectors['main'].transform(X_val_prep)
        X_test_prep = trainer.feature_selectors['main'].transform(X_test_prep)
    
    y_val_prep = trainer.label_encoder.transform(y_val)
    y_test_prep = trainer.label_encoder.transform(y_test)
    
    print(f"Preprocessed features: {X_train_prep.shape}")
    
    # Train all models
    trained_models = trainer.train_all_models(X_train_prep, y_train_prep, X_val_prep, y_val_prep)
    
    # Step 5: Evaluate models
    print("\n" + "="*60)
    print("STEP 5: MODEL EVALUATION")
    print("="*60)
    
    results = trainer.evaluate_models(X_test_prep, y_test_prep)
    
    # Step 6: Feature importance analysis
    print("\n" + "="*60)
    print("STEP 6: FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    
    trainer.plot_feature_importance(top_k=30)
    
    # Step 7: Save everything
    print("\n" + "="*60)
    print("STEP 7: SAVING RESULTS")
    print("="*60)
    
    trainer.save_models('phase3_models')
    
    # Create comprehensive results
    phase3_results = {
        'feature_extraction': {
            'total_features': X.shape[1],
            'deep_features': deep_count,
            'color_features': color_count,
            'texture_features': texture_count,
            'shape_features': shape_count,
            'metadata_features': meta_count
        },
        'ml_results': {}
    }
    
    # Add ML results
    best_model = None
    best_f1 = 0
    
    for model_name, result in results.items():
        phase3_results['ml_results'][model_name] = {
            'accuracy': float(result['accuracy']),
            'precision': float(result['precision']),
            'recall': float(result['recall']),
            'f1': float(result['f1'])
        }
        
        if result['f1'] > best_f1:
            best_f1 = result['f1']
            best_model = model_name
    
    phase3_results['best_model'] = best_model
    phase3_results['best_f1'] = float(best_f1)
    
    # Save results
    import json
    with open('phase3_results.json', 'w') as f:
        json.dump(phase3_results, f, indent=2)
    
    # Step 8: Summary and next steps
    print("\n" + "="*80)
    print("PHASE 3 COMPLETE - SUMMARY")
    print("="*80)
    
    print(f"✅ Feature extraction completed:")
    print(f"   - Total features: {X.shape[1]:,}")
    print(f"   - Deep learning: {deep_count:,}")
    print(f"   - Traditional CV: {color_count + texture_count + shape_count:,}")
    print(f"   - Metadata: {meta_count:,}")
    
    print(f"\n✅ ML models trained:")
    for model_name in trained_models.keys():
        result = results[model_name]
        print(f"   - {model_name}: Acc={result['accuracy']:.3f}, F1={result['f1']:.3f}")
    
    print(f"\n🏆 Best model: {best_model}")
    print(f"   - Accuracy: {results[best_model]['accuracy']:.4f}")
    print(f"   - F1 Score: {results[best_model]['f1']:.4f}")
    
    # Progress toward goals
    print(f"\n📊 Progress toward competition goals:")
    print(f"   - Target accuracy: 94%")
    print(f"   - Current best: {results[best_model]['accuracy']*100:.1f}%")
    print(f"   - Target F1: 0.5+")
    print(f"   - Current best: {results[best_model]['f1']:.3f}")
    
    if results[best_model]['f1'] >= 0.45:
        print(f"\n🚀 Excellent progress! Ready for Phase 4 ensemble.")
        print(f"   Expected Phase 4 improvement: +0.05-0.07 F1")
        print(f"   Projected final F1: {results[best_model]['f1'] + 0.06:.3f}")
    elif results[best_model]['f1'] >= 0.40:
        print(f"\n⚡ Good progress! Phase 4 should reach goals.")
        print(f"   Expected Phase 4 improvement: +0.07-0.10 F1")
        print(f"   Projected final F1: {results[best_model]['f1'] + 0.08:.3f}")
    else:
        print(f"\n⚠️  Need more improvement. Consider:")
        print(f"   - More feature engineering")
        print(f"   - Better deep learning models")
        print(f"   - Advanced preprocessing")
    
    print(f"\n📁 Files created:")
    print(f"   - all_features.pkl (combined features)")
    print(f"   - phase3_models/ (trained ML models)")
    print(f"   - phase3_results.json (detailed results)")
    print(f"   - ml_feature_importance.png (feature analysis)")
    
    return phase3_results

def combine_split_features(train_features, val_features, test_features):
    """Combine features from different splits into one structure"""
    
    combined = {
        'labels': np.concatenate([
            train_features['labels'],
            val_features['labels'],
            test_features['labels']
        ])
    }
    
    # Combine metadata
    if 'metadata' in train_features:
        combined['metadata'] = pd.concat([
            train_features['metadata'],
            val_features['metadata'],
            test_features['metadata']
        ], ignore_index=True)
    
    # Combine other feature types
    for feature_type in ['color_features', 'texture_features', 'shape_features', 'deep_features']:
        if feature_type in train_features:
            combined[feature_type] = np.vstack([
                train_features[feature_type],
                val_features[feature_type],
                test_features[feature_type]
            ])
    
    return combined

if __name__ == "__main__":
    results = run_phase3_pipeline()
    
    print(f"\n🎯 Phase 3 pipeline completed successfully!")
    print(f"Best F1 score: {results['best_f1']:.4f}")
    print(f"Ready for Phase 4: Ensemble & Optimization")