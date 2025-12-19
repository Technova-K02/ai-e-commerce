"""
Model evaluation script
"""
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from config import *
from dataset import DermoscopicDataset, get_transforms
from model import create_model
from utils import set_seed
from tta import evaluate_with_tta, compare_tta_vs_normal

def load_model(model_path, device):
    """Load trained model"""
    checkpoint = torch.load(model_path, map_location=device)
    
    model = create_model(
        num_classes=NUM_CLASSES,
        metadata_dim=3,
        pretrained=False,  # We're loading trained weights
        fusion_type='concat',
        device=device
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, checkpoint

def evaluate_model(model, data_loader, device, class_names):
    """Evaluate model on dataset"""
    model.eval()
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            images = batch['image'].to(device)
            metadata = batch['metadata'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images, metadata)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    return np.array(all_labels), np.array(all_predictions), np.array(all_probabilities)

def calculate_metrics(y_true, y_pred, class_names):
    """Calculate comprehensive metrics"""
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='micro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    metrics = {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_micro': precision_micro,
        'recall_micro': recall_micro,
        'f1_micro': f1_micro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'per_class_metrics': {
            'precision': precision_per_class,
            'recall': recall_per_class,
            'f1': f1_per_class,
            'support': support_per_class
        }
    }
    
    return metrics

def plot_confusion_matrix(y_true, y_pred, class_names, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Actual', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_per_class_metrics(metrics, class_names, save_path='per_class_metrics.png'):
    """Plot per-class metrics"""
    per_class = metrics['per_class_metrics']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Precision
    axes[0].bar(class_names, per_class['precision'], color='skyblue')
    axes[0].set_title('Precision per Class', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Precision')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].set_ylim(0, 1)
    
    # Recall
    axes[1].bar(class_names, per_class['recall'], color='lightcoral')
    axes[1].set_title('Recall per Class', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Recall')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].set_ylim(0, 1)
    
    # F1 Score
    axes[2].bar(class_names, per_class['f1'], color='lightgreen')
    axes[2].set_title('F1 Score per Class', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('F1 Score')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def analyze_errors(y_true, y_pred, probabilities, class_names, top_k=5):
    """Analyze prediction errors"""
    print("\n" + "="*50)
    print("ERROR ANALYSIS")
    print("="*50)
    
    # Find misclassified samples
    misclassified = y_true != y_pred
    num_errors = misclassified.sum()
    
    print(f"Total misclassified samples: {num_errors} ({num_errors/len(y_true)*100:.1f}%)")
    
    if num_errors == 0:
        print("Perfect classification! No errors to analyze.")
        return
    
    # Most common misclassifications
    error_pairs = []
    for true_idx, pred_idx in zip(y_true[misclassified], y_pred[misclassified]):
        error_pairs.append((class_names[true_idx], class_names[pred_idx]))
    
    from collections import Counter
    most_common_errors = Counter(error_pairs).most_common(top_k)
    
    print(f"\nTop {top_k} most common misclassifications:")
    for (true_class, pred_class), count in most_common_errors:
        percentage = (count / num_errors) * 100
        print(f"  {true_class} → {pred_class}: {count} ({percentage:.1f}%)")
    
    # Confidence analysis for errors
    error_confidences = []
    for i, is_error in enumerate(misclassified):
        if is_error:
            max_prob = np.max(probabilities[i])
            error_confidences.append(max_prob)
    
    if error_confidences:
        print(f"\nError confidence statistics:")
        print(f"  Mean confidence: {np.mean(error_confidences):.3f}")
        print(f"  Std confidence: {np.std(error_confidences):.3f}")
        print(f"  Min confidence: {np.min(error_confidences):.3f}")
        print(f"  Max confidence: {np.max(error_confidences):.3f}")

def print_detailed_report(metrics, class_names):
    """Print detailed classification report"""
    print("\n" + "="*60)
    print("DETAILED EVALUATION REPORT")
    print("="*60)
    
    print(f"Overall Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision (Macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (Macro): {metrics['recall_macro']:.4f}")
    print(f"  F1 Score (Macro): {metrics['f1_macro']:.4f}")
    print(f"  F1 Score (Micro): {metrics['f1_micro']:.4f}")
    print(f"  F1 Score (Weighted): {metrics['f1_weighted']:.4f}")
    
    print(f"\nPer-Class Metrics:")
    per_class = metrics['per_class_metrics']
    print(f"{'Class':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    print("-" * 60)
    
    for i, class_name in enumerate(class_names):
        print(f"{class_name:<10} {per_class['precision'][i]:<10.4f} "
              f"{per_class['recall'][i]:<10.4f} {per_class['f1'][i]:<10.4f} "
              f"{per_class['support'][i]:<10.0f}")

def main():
    """Main evaluation function"""
    set_seed(RANDOM_SEED)
    
    print("="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Check if model exists
    model_path = 'best_model.pth'
    if not os.path.exists(model_path):
        print(f"Error: Model file '{model_path}' not found!")
        print("Please train the model first using train.py")
        return
    
    # Load model
    print("Loading trained model...")
    model, checkpoint = load_model(model_path, DEVICE)
    
    print(f"Model loaded from epoch {checkpoint['epoch']}")
    print(f"Best validation F1: {checkpoint['best_f1']:.4f}")
    
    # Load test data
    print("Loading test data...")
    try:
        test_df = pd.read_csv('test_meta.csv')
        print(f"Test set: {len(test_df)} samples")
    except FileNotFoundError:
        print("Error: test_meta.csv not found!")
        print("Please run prepare_data.py first to create data splits")
        return
    
    # Create test dataset and loader
    test_transform = get_transforms(is_training=False)
    test_dataset = DermoscopicDataset(test_df, IMAGES_DIR, test_transform, is_training=False)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False, 
        num_workers=NUM_WORKERS, pin_memory=True
    )
    
    # Get class names
    class_names = sorted(test_df['label'].unique())
    print(f"Classes: {class_names}")
    
    # Evaluate model
    print("Evaluating model on test set...")
    y_true, y_pred, probabilities = evaluate_model(model, test_loader, DEVICE, class_names)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, class_names)
    
    # Print detailed report
    print_detailed_report(metrics, class_names)
    
    # Create visualizations
    print("\nCreating visualizations...")
    plot_confusion_matrix(y_true, y_pred, class_names, 'test_confusion_matrix.png')
    plot_per_class_metrics(metrics, class_names, 'test_per_class_metrics.png')
    
    # Error analysis
    analyze_errors(y_true, y_pred, probabilities, class_names)
    
    # Save results
    results = {
        'test_metrics': {k: float(v) if isinstance(v, (np.float32, np.float64)) else v 
                        for k, v in metrics.items() if k != 'per_class_metrics'},
        'per_class_results': {
            class_names[i]: {
                'precision': float(metrics['per_class_metrics']['precision'][i]),
                'recall': float(metrics['per_class_metrics']['recall'][i]),
                'f1': float(metrics['per_class_metrics']['f1'][i]),
                'support': int(metrics['per_class_metrics']['support'][i])
            }
            for i in range(len(class_names))
        }
    }
    
    import json
    with open('test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nEvaluation completed!")
    print(f"Files created:")
    print(f"  - test_results.json")
    print(f"  - test_confusion_matrix.png")
    print(f"  - test_per_class_metrics.png")
    
    # Check if goals are met
    accuracy = metrics['accuracy']
    f1_macro = metrics['f1_macro']
    
    print(f"\n" + "="*50)
    print("GOAL ASSESSMENT")
    print("="*50)
    print(f"Target Accuracy: 94%")
    print(f"Achieved Accuracy: {accuracy*100:.1f}% {'✓' if accuracy >= 0.94 else '✗'}")
    print(f"Target F1 Score: 0.5+")
    print(f"Achieved F1 Score: {f1_macro:.3f} {'✓' if f1_macro >= 0.5 else '✗'}")
    
    # Test TTA if enabled
    if TTA_ENABLED:
        print(f"\n" + "="*50)
        print("TEST-TIME AUGMENTATION EVALUATION")
        print("="*50)
        
        try:
            tta_comparison = compare_tta_vs_normal(model, test_df, IMAGES_DIR, DEVICE)
            
            print(f"TTA Improvement:")
            print(f"  Accuracy: +{tta_comparison['improvement']['accuracy']:.4f}")
            print(f"  F1 Score: +{tta_comparison['improvement']['f1']:.4f}")
            
            # Update results with TTA
            results['tta_results'] = tta_comparison
            
        except Exception as e:
            print(f"TTA evaluation failed: {e}")
    
    # Save updated results
    with open('test_results.json', 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()