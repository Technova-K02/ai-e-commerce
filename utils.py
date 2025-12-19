"""
Utility functions for dermoscopic image classification
"""
import os
import random
import numpy as np
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def create_stratified_splits(df, val_size=0.15, test_size=0.15, random_state=42):
    """Create stratified train/val/test splits"""
    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df['label'], 
        random_state=random_state
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_val_df, test_size=val_size_adjusted, stratify=train_val_df['label'],
        random_state=random_state
    )
    
    return train_df, val_df, test_df

def save_splits(train_df, val_df, test_df):
    """Save data splits to CSV files"""
    train_df.to_csv('train_meta.csv', index=False)
    val_df.to_csv('val_meta.csv', index=False)
    test_df.to_csv('test_meta.csv', index=False)
    
    print("Data splits saved:")
    print(f"Train: {len(train_df)} samples")
    print(f"Val: {len(val_df)} samples") 
    print(f"Test: {len(test_df)} samples")

def log_class_distributions(train_df, val_df, test_df):
    """Log class distributions for each split"""
    print("\n" + "="*50)
    print("CLASS DISTRIBUTIONS")
    print("="*50)
    
    for split_name, df in [("TRAIN", train_df), ("VAL", val_df), ("TEST", test_df)]:
        print(f"\n{split_name} SET:")
        dist = df['label'].value_counts().sort_index()
        for label, count in dist.items():
            percentage = (count / len(df)) * 100
            print(f"  {label}: {count:4d} ({percentage:5.1f}%)")

def calculate_class_weights(train_df):
    """Calculate class weights for imbalanced dataset"""
    class_counts = train_df['label'].value_counts()
    total_samples = len(train_df)
    num_classes = len(class_counts)
    
    class_weights = {}
    for label, count in class_counts.items():
        weight = total_samples / (num_classes * count)
        class_weights[label] = weight
    
    return class_weights

def plot_class_distribution(df, title="Class Distribution"):
    """Plot class distribution"""
    plt.figure(figsize=(12, 6))
    
    # Count plot
    plt.subplot(1, 2, 1)
    counts = df['label'].value_counts().sort_index()
    plt.bar(counts.index, counts.values)
    plt.title(f'{title} - Counts')
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    
    # Percentage plot
    plt.subplot(1, 2, 2)
    percentages = (counts / len(df)) * 100
    plt.bar(percentages.index, percentages.values)
    plt.title(f'{title} - Percentages')
    plt.xlabel('Class')
    plt.ylabel('Percentage (%)')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(f'{title.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()

def create_weighted_sampler(train_df, class_weights):
    """Create weighted random sampler for imbalanced dataset"""
    # Map class names to weights
    sample_weights = [class_weights[label] for label in train_df['label']]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler

def print_metrics(y_true, y_pred, class_names):
    """Print detailed classification metrics"""
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()