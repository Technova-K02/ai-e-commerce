"""
Machine Learning training for Phase 3: Traditional ML models on extracted features
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif, f_classif, chi2
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
import pickle
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from config import *
from feature_extraction import load_features, combine_features
from utils import set_seed

class MLModelTrainer:
    """Train and evaluate traditional ML models"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.feature_selectors = {}
        self.label_encoder = LabelEncoder()
        self.results = {}
        
        set_seed(random_state)
    
    def prepare_data(self, X, y, feature_names=None):
        """Prepare data for ML training"""
        print("Preparing data for ML training...")
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Handle missing values
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['main'] = scaler
        
        # Feature selection
        if FEATURE_SELECTION and X_scaled.shape[1] > MAX_FEATURES:
            print(f"Selecting top {MAX_FEATURES} features from {X_scaled.shape[1]}...")
            
            if FEATURE_SELECTION_METHOD == 'mutual_info':
                selector = SelectKBest(mutual_info_classif, k=MAX_FEATURES)
            elif FEATURE_SELECTION_METHOD == 'f_classif':
                selector = SelectKBest(f_classif, k=MAX_FEATURES)
            elif FEATURE_SELECTION_METHOD == 'chi2':
                # Chi2 requires non-negative features
                X_scaled = X_scaled - X_scaled.min() + 1e-6
                selector = SelectKBest(chi2, k=MAX_FEATURES)
            else:
                selector = SelectKBest(f_classif, k=MAX_FEATURES)
            
            X_selected = selector.fit_transform(X_scaled, y_encoded)
            self.feature_selectors['main'] = selector
            
            if feature_names:
                selected_indices = selector.get_support(indices=True)
                selected_features = [feature_names[i] for i in selected_indices]
                print(f"Selected features: {len(selected_features)}")
            
            return X_selected, y_encoded
        
        return X_scaled, y_encoded
    
    def train_lightgbm(self, X_train, y_train, X_val, y_val):
        """Train LightGBM model"""
        print("Training LightGBM...")
        
        # Prepare datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Get parameters
        params = ML_MODELS['lightgbm']['params'].copy()
        
        # Calculate class weights
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        weight_dict = dict(zip(classes, class_weights))
        
        # Train model
        model = lgb.train(
            params,
            train_data,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'val'],
            callbacks=[
                lgb.early_stopping(params['early_stopping_rounds']),
                lgb.log_evaluation(100)
            ]
        )
        
        self.models['lightgbm'] = model
        return model
    
    def train_xgboost(self, X_train, y_train, X_val, y_val):
        """Train XGBoost model"""
        print("Training XGBoost...")
        
        # Get parameters
        params = ML_MODELS['xgboost']['params'].copy()
        
        # Calculate class weights
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        
        # Create sample weights
        sample_weights = np.array([class_weights[y] for y in y_train])
        
        # Train model
        model = xgb.XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            sample_weight=sample_weights,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            eval_metric='mlogloss',
            verbose=100
        )
        
        self.models['xgboost'] = model
        return model
    
    def train_catboost(self, X_train, y_train, X_val, y_val):
        """Train CatBoost model"""
        print("Training CatBoost...")
        
        # Get parameters
        params = ML_MODELS['catboost']['params'].copy()
        
        # Train model
        model = cb.CatBoostClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            verbose=100
        )
        
        self.models['catboost'] = model
        return model
    
    def cross_validate_model(self, model_name, X, y):
        """Perform cross-validation for a model"""
        print(f"Cross-validating {model_name}...")
        
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=self.random_state)
        
        cv_scores = []
        cv_f1_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            print(f"Fold {fold + 1}/{CV_FOLDS}")
            
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Train model
            if model_name == 'lightgbm':
                model = self.train_lightgbm(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
                y_pred = model.predict(X_val_fold, num_iteration=model.best_iteration)
                y_pred = np.argmax(y_pred, axis=1)
            elif model_name == 'xgboost':
                model = self.train_xgboost(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
                y_pred = model.predict(X_val_fold)
            elif model_name == 'catboost':
                model = self.train_catboost(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
                y_pred = model.predict(X_val_fold)
            
            # Calculate metrics
            accuracy = accuracy_score(y_val_fold, y_pred)
            _, _, f1, _ = precision_recall_fscore_support(y_val_fold, y_pred, average='macro')
            
            cv_scores.append(accuracy)
            cv_f1_scores.append(f1)
            
            print(f"Fold {fold + 1} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
        
        mean_accuracy = np.mean(cv_scores)
        std_accuracy = np.std(cv_scores)
        mean_f1 = np.mean(cv_f1_scores)
        std_f1 = np.std(cv_f1_scores)
        
        print(f"{model_name} CV Results:")
        print(f"  Accuracy: {mean_accuracy:.4f} ± {std_accuracy:.4f}")
        print(f"  F1 Score: {mean_f1:.4f} ± {std_f1:.4f}")
        
        return {
            'accuracy_mean': mean_accuracy,
            'accuracy_std': std_accuracy,
            'f1_mean': mean_f1,
            'f1_std': std_f1,
            'cv_scores': cv_scores,
            'cv_f1_scores': cv_f1_scores
        }
    
    def train_all_models(self, X_train, y_train, X_val, y_val):
        """Train all enabled ML models"""
        print("="*60)
        print("TRAINING ML MODELS")
        print("="*60)
        
        trained_models = {}
        
        # LightGBM
        if ML_MODELS['lightgbm']['enabled']:
            model = self.train_lightgbm(X_train, y_train, X_val, y_val)
            trained_models['lightgbm'] = model
        
        # XGBoost
        if ML_MODELS['xgboost']['enabled']:
            model = self.train_xgboost(X_train, y_train, X_val, y_val)
            trained_models['xgboost'] = model
        
        # CatBoost
        if ML_MODELS['catboost']['enabled']:
            model = self.train_catboost(X_train, y_train, X_val, y_val)
            trained_models['catboost'] = model
        
        return trained_models
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models"""
        print("="*60)
        print("EVALUATING ML MODELS")
        print("="*60)
        
        results = {}
        
        for model_name, model in self.models.items():
            print(f"\nEvaluating {model_name}...")
            
            # Make predictions
            if model_name == 'lightgbm':
                y_pred_proba = model.predict(X_test, num_iteration=model.best_iteration)
                y_pred = np.argmax(y_pred_proba, axis=1)
            else:
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro')
            
            results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"{model_name} Results:")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1 Score: {f1:.4f}")
        
        self.results = results
        return results
    
    def plot_feature_importance(self, top_k=20):
        """Plot feature importance for tree-based models"""
        fig, axes = plt.subplots(1, len(self.models), figsize=(6*len(self.models), 8))
        if len(self.models) == 1:
            axes = [axes]
        
        for idx, (model_name, model) in enumerate(self.models.items()):
            if model_name == 'lightgbm':
                importance = model.feature_importance(importance_type='gain')
            elif model_name == 'xgboost':
                importance = model.feature_importances_
            elif model_name == 'catboost':
                importance = model.feature_importances_
            else:
                continue
            
            # Get top features
            top_indices = np.argsort(importance)[-top_k:]
            top_importance = importance[top_indices]
            
            # Plot
            axes[idx].barh(range(len(top_importance)), top_importance)
            axes[idx].set_yticks(range(len(top_importance)))
            axes[idx].set_yticklabels([f'Feature {i}' for i in top_indices])
            axes[idx].set_xlabel('Importance')
            axes[idx].set_title(f'{model_name} Feature Importance')
        
        plt.tight_layout()
        plt.savefig('ml_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_models(self, save_dir='ml_models'):
        """Save trained models and preprocessors"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # Save models
        for model_name, model in self.models.items():
            if model_name == 'lightgbm':
                model.save_model(os.path.join(save_dir, f'{model_name}_model.txt'))
            elif model_name == 'xgboost':
                model.save_model(os.path.join(save_dir, f'{model_name}_model.json'))
            elif model_name == 'catboost':
                model.save_model(os.path.join(save_dir, f'{model_name}_model.cbm'))
        
        # Save preprocessors
        with open(os.path.join(save_dir, 'scalers.pkl'), 'wb') as f:
            pickle.dump(self.scalers, f)
        
        with open(os.path.join(save_dir, 'feature_selectors.pkl'), 'wb') as f:
            pickle.dump(self.feature_selectors, f)
        
        with open(os.path.join(save_dir, 'label_encoder.pkl'), 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save results
        with open(os.path.join(save_dir, 'ml_results.json'), 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = {}
            for model_name, result in self.results.items():
                json_results[model_name] = {
                    'accuracy': float(result['accuracy']),
                    'precision': float(result['precision']),
                    'recall': float(result['recall']),
                    'f1': float(result['f1'])
                }
            json.dump(json_results, f, indent=2)
        
        print(f"Models and results saved to {save_dir}/")

def main():
    """Main ML training function"""
    set_seed(RANDOM_SEED)
    
    print("="*70)
    print("PHASE 3: MACHINE LEARNING TRAINING")
    print("="*70)
    
    # Load extracted features
    print("Loading extracted features...")
    try:
        features = load_features('all_features.pkl')
    except FileNotFoundError:
        print("Features not found! Please run feature extraction first.")
        print("Run: python feature_extraction.py")
        return
    
    # Combine features
    print("Combining features...")
    X, feature_names = combine_features(
        features, 
        include_deep=True, 
        include_traditional=True, 
        include_metadata=True
    )
    y = features['labels']
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Number of samples: {len(y)}")
    print(f"Number of classes: {len(np.unique(y))}")
    
    # Load data splits
    try:
        train_df = pd.read_csv('train_meta.csv')
        val_df = pd.read_csv('val_meta.csv')
        test_df = pd.read_csv('test_meta.csv')
        
        # Get indices for splits
        all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        
        train_indices = list(range(len(train_df)))
        val_indices = list(range(len(train_df), len(train_df) + len(val_df)))
        test_indices = list(range(len(train_df) + len(val_df), len(all_df)))
        
        X_train, X_val, X_test = X[train_indices], X[val_indices], X[test_indices]
        y_train, y_val, y_test = y[train_indices], y[val_indices], y[test_indices]
        
    except FileNotFoundError:
        print("Data splits not found! Using random split...")
        from sklearn.model_selection import train_test_split
        
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.15, stratify=y, random_state=RANDOM_SEED
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.176, stratify=y_temp, random_state=RANDOM_SEED
        )
    
    print(f"Train set: {X_train.shape}")
    print(f"Val set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Initialize trainer
    trainer = MLModelTrainer(random_state=RANDOM_SEED)
    
    # Prepare data
    X_train_prep, y_train_prep = trainer.prepare_data(X_train, y_train, feature_names)
    
    # Apply same preprocessing to val and test sets
    X_val_prep = trainer.scalers['main'].transform(X_val)
    X_test_prep = trainer.scalers['main'].transform(X_test)
    
    if 'main' in trainer.feature_selectors:
        X_val_prep = trainer.feature_selectors['main'].transform(X_val_prep)
        X_test_prep = trainer.feature_selectors['main'].transform(X_test_prep)
    
    y_val_prep = trainer.label_encoder.transform(y_val)
    y_test_prep = trainer.label_encoder.transform(y_test)
    
    # Train models
    trained_models = trainer.train_all_models(X_train_prep, y_train_prep, X_val_prep, y_val_prep)
    
    # Evaluate models
    results = trainer.evaluate_models(X_test_prep, y_test_prep)
    
    # Plot feature importance
    trainer.plot_feature_importance()
    
    # Cross-validation (optional, time-consuming)
    if CV_FOLDS > 1:
        print("\nPerforming cross-validation...")
        X_full = np.vstack([X_train_prep, X_val_prep])
        y_full = np.concatenate([y_train_prep, y_val_prep])
        
        for model_name in trained_models.keys():
            cv_results = trainer.cross_validate_model(model_name, X_full, y_full)
    
    # Save models and results
    trainer.save_models()
    
    # Print summary
    print("\n" + "="*60)
    print("ML TRAINING SUMMARY")
    print("="*60)
    
    best_model = None
    best_f1 = 0
    
    for model_name, result in results.items():
        print(f"{model_name}:")
        print(f"  Accuracy: {result['accuracy']:.4f}")
        print(f"  F1 Score: {result['f1']:.4f}")
        
        if result['f1'] > best_f1:
            best_f1 = result['f1']
            best_model = model_name
    
    print(f"\nBest model: {best_model} (F1: {best_f1:.4f})")
    
    # Check progress toward goals
    print(f"\n" + "="*50)
    print("PROGRESS TOWARD GOALS")
    print("="*50)
    print(f"Target Accuracy: 94%")
    print(f"Best ML Accuracy: {results[best_model]['accuracy']*100:.1f}%")
    print(f"Target F1 Score: 0.5+")
    print(f"Best ML F1 Score: {best_f1:.3f}")
    
    if best_f1 >= 0.45:
        print("✅ Great progress! Ready for Phase 4 ensemble.")
    else:
        print("⚠️  Consider feature engineering improvements.")

if __name__ == "__main__":
    main()