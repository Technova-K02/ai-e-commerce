"""
Configuration file for dermoscopic image classification
"""
import torch

# Data paths
DATA_DIR = "."
IMAGES_DIR = "images_512"
META_FILE = "meta_preprocessed.csv"

# Model configuration
MODEL_NAME = "efficientnet-b4"
NUM_CLASSES = 11
IMAGE_SIZE = 512
BATCH_SIZE = 16
NUM_WORKERS = 4

# Training configuration
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 15  # Early stopping patience

# Class names and weights (based on your data)
CLASS_NAMES = ['AKIEC', 'BCC', 'BEN_OTH', 'BKL', 'DF', 'INF', 'MAL_OTH', 'MEL', 'NV', 'SCCKA', 'VASC']
CLASS_COUNTS = {
    'BKL': 1668, 'NV': 7737, 'DF': 226, 'MEL': 1570, 'VASC': 243,
    'BCC': 3056, 'AKIEC': 936, 'INF': 121, 'SCCKA': 947, 
    'BEN_OTH': 93, 'MAL_OTH': 18
}

# Calculate class weights (inverse frequency)
total_samples = sum(CLASS_COUNTS.values())
CLASS_WEIGHTS = {cls: total_samples / (len(CLASS_COUNTS) * count) 
                for cls, count in CLASS_COUNTS.items()}

# Focal Loss parameters
FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Random seed for reproducibility
RANDOM_SEED = 42

# Validation split
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Augmentation parameters
AUG_PROB = 0.8
ROTATION_LIMIT = 180
BRIGHTNESS_LIMIT = 0.2
CONTRAST_LIMIT = 0.2

# Phase 2: Advanced training parameters
# Progressive resizing
PROGRESSIVE_RESIZING = True
PROGRESSIVE_SIZES = [224, 384, 512]
PROGRESSIVE_EPOCHS = [20, 20, 60]  # Epochs per size

# Test-time augmentation
TTA_ENABLED = True
TTA_TRANSFORMS = 8  # Number of TTA transforms

# Label smoothing
LABEL_SMOOTHING = 0.1

# Learning rate finder
LR_FINDER_ENABLED = True
LR_MIN = 1e-7
LR_MAX = 1e-1
LR_FINDER_STEPS = 100

# Advanced augmentation
MIXUP_ALPHA = 0.2
CUTMIX_ALPHA = 1.0
MIXUP_PROB = 0.5
CUTMIX_PROB = 0.5

# Elastic deformation
ELASTIC_ALPHA = 120
ELASTIC_SIGMA = 6

# GridMask
GRIDMASK_PROB = 0.3
GRIDMASK_RATIO = 0.6

# Phase 3: Feature Engineering + ML parameters
# Feature extraction
EXTRACT_FEATURES = True
FEATURE_LAYERS = ['backbone']  # Which layers to extract features from
DEEP_FEATURES_DIM = 1792  # EfficientNet-B4 features

# Traditional image features
EXTRACT_COLOR_FEATURES = True
EXTRACT_TEXTURE_FEATURES = True
EXTRACT_SHAPE_FEATURES = True

# Color features
COLOR_HIST_BINS = 64  # Bins per channel for color histograms
COLOR_MOMENTS = True  # Mean, std, skew, kurtosis

# Texture features (GLCM)
GLCM_DISTANCES = [1, 2, 3]
GLCM_ANGLES = [0, 45, 90, 135]
GLCM_PROPERTIES = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']

# Shape features
SHAPE_FEATURES = ['area', 'perimeter', 'circularity', 'aspect_ratio', 'solidity']

# ML Models configuration
ML_MODELS = {
    'lightgbm': {
        'enabled': True,
        'params': {
            'objective': 'multiclass',
            'num_class': 11,
            'metric': 'multi_logloss',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'max_depth': -1,
            'min_child_samples': 20,
            'class_weight': 'balanced',
            'verbose': -1,
            'n_estimators': 1000,
            'early_stopping_rounds': 100
        }
    },
    'xgboost': {
        'enabled': True,
        'params': {
            'objective': 'multi:softprob',
            'num_class': 11,
            'eval_metric': 'mlogloss',
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'n_estimators': 1000,
            'early_stopping_rounds': 100,
            'random_state': 42
        }
    },
    'catboost': {
        'enabled': True,
        'params': {
            'loss_function': 'MultiClass',
            'classes_count': 11,
            'learning_rate': 0.05,
            'depth': 6,
            'l2_leaf_reg': 3,
            'auto_class_weights': 'Balanced',
            'verbose': False,
            'iterations': 1000,
            'early_stopping_rounds': 100,
            'random_seed': 42
        }
    }
}

# Feature selection
FEATURE_SELECTION = True
FEATURE_SELECTION_METHOD = 'mutual_info'  # 'mutual_info', 'f_classif', 'chi2'
MAX_FEATURES = 1000  # Maximum number of features to select

# Cross-validation
CV_FOLDS = 5
CV_STRATIFIED = True

# Phase 4: Ensemble & Optimization parameters
# Multiple DL models for ensemble
DL_MODELS = {
    'efficientnet_b4': {
        'enabled': True,
        'model_name': 'efficientnet_b4',
        'pretrained': True,
        'fusion_type': 'concat'
    },
    'efficientnet_b3': {
        'enabled': True,
        'model_name': 'efficientnet_b3', 
        'pretrained': True,
        'fusion_type': 'concat'
    },
    'resnet50': {
        'enabled': True,
        'model_name': 'resnet50',
        'pretrained': True,
        'fusion_type': 'concat'
    },
    'convnext_tiny': {
        'enabled': True,
        'model_name': 'convnext_tiny',
        'pretrained': True,
        'fusion_type': 'concat'
    }
}

# Ensemble configuration
ENSEMBLE_METHOD = 'stacking'  # 'voting', 'stacking', 'blending'
META_LEARNER = 'lightgbm'  # 'lightgbm', 'xgboost', 'logistic'

# Model compression and optimization
ONNX_EXPORT = True
ONNX_OPSET_VERSION = 11
MAX_MODEL_SIZE_MB = 50  # Target model size
QUANTIZATION = True  # Enable quantization for smaller models
PRUNING = False  # Enable pruning (experimental)

# Threshold optimization
THRESHOLD_OPTIMIZATION = True
THRESHOLD_METHOD = 'f1'  # 'f1', 'precision', 'recall'

# Pseudo-labeling (if test data available)
PSEUDO_LABELING = False
PSEUDO_CONFIDENCE_THRESHOLD = 0.95

# Final ensemble weights (if using weighted voting)
ENSEMBLE_WEIGHTS = {
    'dl_models': 0.6,  # Weight for DL ensemble
    'ml_models': 0.4   # Weight for ML ensemble
}

# Model distillation (for compression)
KNOWLEDGE_DISTILLATION = True
TEACHER_TEMPERATURE = 4.0
STUDENT_TEMPERATURE = 4.0
DISTILLATION_ALPHA = 0.7