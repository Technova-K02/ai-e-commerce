"""
Ensemble training for Phase 4: Multiple models + meta-learner
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import lightgbm as lgb
import xgboost as xgb
import pickle
from tqdm import tqdm
import time

from config import *
from utils import set_seed
from dataset import create_data_loaders
from multi_model import create_multi_model, DistillationLoss, get_model_size_mb
from progressive_train import ProgressiveTrainer
from ml_training import MLModelTrainer

class EnsembleTrainer:
    """Train ensemble of multiple models"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.dl_models = {}
        self.ml_models = {}
        self.meta_learner = None
        self.results = {}
        
        set_seed(random_state)
    
    def train_dl_models(self, train_df, val_df, test_df, images_dir):
        """Train multiple deep learning models"""
        print("="*60)
        print("TRAINING DEEP LEARNING MODELS")
        print("="*60)
        
        trained_models = {}
        
        for model_name, config in DL_MODELS.items():
            if not config['enabled']:
                continue
                
            print(f"\nTraining {model_name}...")
            
            # Create model
            model = create_multi_model(
                model_name=config['model_name'],
                num_classes=NUM_CLASSES,
                metadata_dim=3,
                pretrained=config['pretrained'],
                fusion_type=config['fusion_type'],
                device=DEVICE
            )
            
            # Check model size
            model_size = get_model_size_mb(model)
            if model_size > MAX_MODEL_SIZE_MB:
                print(f"Warning: {model_name} size ({model_size:.1f}MB) exceeds limit ({MAX_MODEL_SIZE_MB}MB)")
            
            # Create data loaders
            train_loader, val_loader, test_loader, label_to_idx = create_data_loaders(
                train_df, val_df, test_df, images_dir,
                batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                image_size=IMAGE_SIZE, phase2_advanced=True
            )
            
            # Train model using progressive trainer
            trainer = ProgressiveTrainer(globals())
            
            # Setup training components
            from utils import calculate_class_weights
            from model import FocalLoss
            
            class_weights = calculate_class_weights(train_df)
            class_weights_tensor = torch.tensor([
                class_weights[label] for label in sorted(class_weights.keys())
            ], dtype=torch.float32).to(DEVICE)
            
            criterion = FocalLoss(
                alpha=FOCAL_ALPHA,
                gamma=FOCAL_GAMMA,
                num_classes=NUM_CLASSES,
                class_weights=class_weights_tensor,
                label_smoothing=LABEL_SMOOTHING
            )
            
            optimizer = optim.AdamW(
                model.parameters(),
                lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY
            )
            
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=EPOCHS//2, eta_min=1e-6
            )
            
            scaler = torch.cuda.amp.GradScaler() if DEVICE.type == 'cuda' else None
            
            # Train model
            best_f1 = trainer.train_stage(
                model, train_loader, val_loader, criterion, optimizer,
                scheduler, scaler, f"{model_name}_training", EPOCHS//2, IMAGE_SIZE
            )
            
            # Save model
            model_path = f'ensemble_{model_name}_model.pth'
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_name': model_name,
                'best_f1': best_f1,
                'label_to_idx': label_to_idx
            }, model_path)
            
            trained_models[model_name] = {
                'model': model,
                'path': model_path,
                'f1': best_f1,
                'size_mb': model_size
            }
            
            print(f"{model_name} training completed - F1: {best_f1:.4f}, Size: {model_size:.1f}MB")
        
        self.dl_models = trained_models
        return trained_models
    
    def extract_ensemble_features(self, df, images_dir, model_paths):
        """Extract features from all trained models"""
        print("Extracting ensemble features...")
        
        # Create dataset
        from dataset import DermoscopicDataset, get_transforms
        transform = get_transforms(is_training=False)
        dataset = DermoscopicDataset(df, images_dir, transform, is_training=False)
        
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True
        )
        
        all_predictions = {}
        all_features = {}
        labels = []
        
        # Extract from each model
        for model_name, model_info in model_paths.items():
            print(f"Extracting from {model_name}...")
            
            # Load model
            model = create_multi_model(
                model_name=DL_MODELS[model_name]['model_name'],
                device=DEVICE
            )
            checkpoint = torch.load(model_info['path'], map_location=DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            
            predictions = []
            features = []
            
            with torch.no_grad():
                for batch in tqdm(data_loader, desc=f"Processing {model_name}"):
                    images = batch['image'].to(DEVICE)
                    metadata = batch['metadata'].to(DEVICE)
                    batch_labels = batch['label']
                    
                    # Get predictions and features
                    outputs = model(images, metadata)
                    probabilities = torch.softmax(outputs, dim=1)
                    
                    predictions.append(probabilities.cpu().numpy())
                    
                    # Extract features
                    batch_features = model.get_features(images, metadata)
                    features.append(batch_features)
                    
                    if model_name == list(model_paths.keys())[0]:  # Only collect labels once
                        labels.extend(batch_labels.numpy())
            
            all_predictions[model_name] = np.vstack(predictions)
            all_features[model_name] = np.vstack(features)
        
        return all_predictions, all_features, np.array(labels)
    
    def train_meta_learner(self, train_predictions, train_labels, val_predictions, val_labels):
        """Train meta-learner on model predictions"""
        print("Training meta-learner...")
        
        # Combine predictions from all models
        train_meta_features = []
        val_meta_features = []
        
        for model_name in train_predictions.keys():
            train_meta_features.append(train_predictions[model_name])
            val_meta_features.append(val_predictions[model_name])
        
        X_train_meta = np.hstack(train_meta_features)
        X_val_meta = np.hstack(val_meta_features)
        
        print(f"Meta-learner input shape: {X_train_meta.shape}")
        
        # Train meta-learner
        if META_LEARNER == 'lightgbm':
            train_data = lgb.Dataset(X_train_meta, label=train_labels)
            val_data = lgb.Dataset(X_val_meta, label=val_labels, reference=train_data)
            
            params = {
                'objective': 'multiclass',
                'num_class': NUM_CLASSES,
                'metric': 'multi_logloss',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.9,
                'bagging_freq': 5,
                'verbose': -1
            }
            
            meta_model = lgb.train(
                params,
                train_data,
                valid_sets=[val_data],
                num_boost_round=500,
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )
            
        elif META_LEARNER == 'xgboost':
            meta_model = xgb.XGBClassifier(
                objective='multi:softprob',
                num_class=NUM_CLASSES,
                max_depth=6,
                learning_rate=0.05,
                n_estimators=500,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=self.random_state
            )
            meta_model.fit(
                X_train_meta, train_labels,
                eval_set=[(X_val_meta, val_labels)],
                early_stopping_rounds=50,
                verbose=False
            )
            
        elif META_LEARNER == 'logistic':
            meta_model = LogisticRegression(
                multi_class='multinomial',
                solver='lbfgs',
                max_iter=1000,
                random_state=self.random_state
            )
            meta_model.fit(X_train_meta, train_labels)
        
        self.meta_learner = meta_model
        
        # Evaluate meta-learner
        if META_LEARNER == 'lightgbm':
            val_pred = meta_model.predict(X_val_meta, num_iteration=meta_model.best_iteration)
            val_pred = np.argmax(val_pred, axis=1)
        else:
            val_pred = meta_model.predict(X_val_meta)
        
        val_accuracy = accuracy_score(val_labels, val_pred)
        _, _, val_f1, _ = precision_recall_fscore_support(val_labels, val_pred, average='macro')
        
        print(f"Meta-learner validation - Accuracy: {val_accuracy:.4f}, F1: {val_f1:.4f}")
        
        return meta_model
    
    def optimize_thresholds(self, predictions, labels):
        """Optimize classification thresholds per class"""
        print("Optimizing classification thresholds...")
        
        from sklearn.metrics import f1_score
        
        best_thresholds = np.full(NUM_CLASSES, 0.5)
        best_f1 = 0
        
        # Grid search for optimal thresholds
        threshold_range = np.arange(0.1, 0.9, 0.05)
        
        for i in range(NUM_CLASSES):
            best_class_threshold = 0.5
            best_class_f1 = 0
            
            for threshold in threshold_range:
                temp_thresholds = best_thresholds.copy()
                temp_thresholds[i] = threshold
                
                # Apply thresholds
                pred_classes = self._apply_thresholds(predictions, temp_thresholds)
                f1 = f1_score(labels, pred_classes, average='macro')
                
                if f1 > best_class_f1:
                    best_class_f1 = f1
                    best_class_threshold = threshold
            
            best_thresholds[i] = best_class_threshold
            
            # Update best F1
            pred_classes = self._apply_thresholds(predictions, best_thresholds)
            current_f1 = f1_score(labels, pred_classes, average='macro')
            if current_f1 > best_f1:
                best_f1 = current_f1
        
        print(f"Threshold optimization improved F1 from {f1_score(labels, np.argmax(predictions, axis=1), average='macro'):.4f} to {best_f1:.4f}")
        
        return best_thresholds
    
    def _apply_thresholds(self, predictions, thresholds):
        """Apply per-class thresholds to predictions"""
        pred_classes = []
        
        for pred in predictions:
            # Find classes above threshold
            above_threshold = pred >= thresholds
            
            if np.any(above_threshold):
                # Choose class with highest probability among those above threshold
                masked_pred = np.where(above_threshold, pred, -1)
                pred_class = np.argmax(masked_pred)
            else:
                # If no class above threshold, choose highest probability
                pred_class = np.argmax(pred)
            
            pred_classes.append(pred_class)
        
        return np.array(pred_classes)
    
    def evaluate_ensemble(self, test_predictions, test_labels, thresholds=None):
        """Evaluate ensemble performance"""
        print("Evaluating ensemble...")
        
        # Get meta-learner predictions
        test_meta_features = []
        for model_name in test_predictions.keys():
            test_meta_features.append(test_predictions[model_name])
        
        X_test_meta = np.hstack(test_meta_features)
        
        if META_LEARNER == 'lightgbm':
            ensemble_pred_proba = self.meta_learner.predict(X_test_meta, num_iteration=self.meta_learner.best_iteration)
        else:
            ensemble_pred_proba = self.meta_learner.predict_proba(X_test_meta)
        
        # Apply thresholds if provided
        if thresholds is not None:
            ensemble_pred = self._apply_thresholds(ensemble_pred_proba, thresholds)
        else:
            ensemble_pred = np.argmax(ensemble_pred_proba, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, ensemble_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(test_labels, ensemble_pred, average='macro')
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': ensemble_pred,
            'probabilities': ensemble_pred_proba
        }
        
        print(f"Ensemble Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        
        return results
    
    def save_ensemble(self, save_dir='phase4_ensemble'):
        """Save ensemble models and components"""
        os.makedirs(save_dir, exist_ok=True)
        
        # Save meta-learner
        if META_LEARNER == 'lightgbm':
            self.meta_learner.save_model(os.path.join(save_dir, 'meta_learner.txt'))
        elif META_LEARNER == 'xgboost':
            self.meta_learner.save_model(os.path.join(save_dir, 'meta_learner.json'))
        else:
            with open(os.path.join(save_dir, 'meta_learner.pkl'), 'wb') as f:
                pickle.dump(self.meta_learner, f)
        
        # Save ensemble info
        ensemble_info = {
            'dl_models': {name: {'path': info['path'], 'f1': info['f1'], 'size_mb': info['size_mb']} 
                         for name, info in self.dl_models.items()},
            'meta_learner': META_LEARNER,
            'ensemble_method': ENSEMBLE_METHOD,
            'results': self.results
        }
        
        import json
        with open(os.path.join(save_dir, 'ensemble_info.json'), 'w') as f:
            json.dump(ensemble_info, f, indent=2)
        
        print(f"Ensemble saved to {save_dir}/")

def main():
    """Main ensemble training function"""
    set_seed(RANDOM_SEED)
    
    print("="*80)
    print("PHASE 4: ENSEMBLE TRAINING & OPTIMIZATION")
    print("="*80)
    
    # Load data splits
    try:
        train_df = pd.read_csv('train_meta.csv')
        val_df = pd.read_csv('val_meta.csv')
        test_df = pd.read_csv('test_meta.csv')
    except FileNotFoundError:
        print("Data splits not found! Please run prepare_data.py first.")
        return
    
    # Initialize ensemble trainer
    trainer = EnsembleTrainer(random_state=RANDOM_SEED)
    
    # Step 1: Train multiple DL models
    print("\nStep 1: Training multiple deep learning models...")
    dl_models = trainer.train_dl_models(train_df, val_df, test_df, IMAGES_DIR)
    
    # Step 2: Extract ensemble features
    print("\nStep 2: Extracting ensemble features...")
    
    # Extract for training set
    train_predictions, train_features, train_labels = trainer.extract_ensemble_features(
        train_df, IMAGES_DIR, dl_models
    )
    
    # Extract for validation set
    val_predictions, val_features, val_labels = trainer.extract_ensemble_features(
        val_df, IMAGES_DIR, dl_models
    )
    
    # Extract for test set
    test_predictions, test_features, test_labels = trainer.extract_ensemble_features(
        test_df, IMAGES_DIR, dl_models
    )
    
    # Step 3: Train meta-learner
    print("\nStep 3: Training meta-learner...")
    meta_learner = trainer.train_meta_learner(
        train_predictions, train_labels, val_predictions, val_labels
    )
    
    # Step 4: Optimize thresholds
    thresholds = None
    if THRESHOLD_OPTIMIZATION:
        print("\nStep 4: Optimizing thresholds...")
        
        # Get validation predictions for threshold optimization
        val_meta_features = []
        for model_name in val_predictions.keys():
            val_meta_features.append(val_predictions[model_name])
        X_val_meta = np.hstack(val_meta_features)
        
        if META_LEARNER == 'lightgbm':
            val_pred_proba = meta_learner.predict(X_val_meta, num_iteration=meta_learner.best_iteration)
        else:
            val_pred_proba = meta_learner.predict_proba(X_val_meta)
        
        thresholds = trainer.optimize_thresholds(val_pred_proba, val_labels)
    
    # Step 5: Final evaluation
    print("\nStep 5: Final ensemble evaluation...")
    results = trainer.evaluate_ensemble(test_predictions, test_labels, thresholds)
    trainer.results = results
    
    # Step 6: Save ensemble
    print("\nStep 6: Saving ensemble...")
    trainer.save_ensemble()
    
    # Summary
    print("\n" + "="*80)
    print("PHASE 4 ENSEMBLE TRAINING COMPLETE")
    print("="*80)
    
    print(f"🏆 Final Results:")
    print(f"   Accuracy: {results['accuracy']:.4f}")
    print(f"   F1 Score: {results['f1']:.4f}")
    
    print(f"\n📊 Progress toward goals:")
    print(f"   Target accuracy: 94% - Achieved: {results['accuracy']*100:.1f}% {'✅' if results['accuracy'] >= 0.94 else '❌'}")
    print(f"   Target F1: 0.5+ - Achieved: {results['f1']:.3f} {'✅' if results['f1'] >= 0.5 else '❌'}")
    
    if results['accuracy'] >= 0.94 and results['f1'] >= 0.5:
        print(f"\n🎉 CONGRATULATIONS! Competition goals achieved!")
    elif results['f1'] >= 0.48:
        print(f"\n🚀 Very close! Consider final optimizations.")
    else:
        print(f"\n⚡ Good progress! May need additional techniques.")
    
    return results

if __name__ == "__main__":
    results = main()