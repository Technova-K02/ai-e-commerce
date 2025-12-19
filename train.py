"""
Training script for dermoscopic image classification
"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import matplotlib.pyplot as plt

from config import *
from utils import set_seed, create_stratified_splits, save_splits, log_class_distributions
from dataset import create_data_loaders
from model import create_model, FocalLoss

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience=15, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
                return True
        else:
            self.best_score = score
            self.counter = 0
            self.save_checkpoint(model)
        return False
    
    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()

class MetricsTracker:
    """Track training metrics"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.losses = []
        self.accuracies = []
        self.precisions = []
        self.recalls = []
        self.f1_scores = []
    
    def update(self, loss, y_true, y_pred):
        self.losses.append(loss)
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )
        
        self.accuracies.append(accuracy)
        self.precisions.append(precision)
        self.recalls.append(recall)
        self.f1_scores.append(f1)
    
    def get_averages(self):
        return {
            'loss': np.mean(self.losses),
            'accuracy': np.mean(self.accuracies),
            'precision': np.mean(self.precisions),
            'recall': np.mean(self.recalls),
            'f1': np.mean(self.f1_scores)
        }

def train_epoch(model, train_loader, criterion, optimizer, device, scaler=None):
    """Train for one epoch"""
    model.train()
    metrics = MetricsTracker()
    
    pbar = tqdm(train_loader, desc='Training')
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        metadata = batch['metadata'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        if scaler is not None:  # Mixed precision training
            with torch.cuda.amp.autocast():
                outputs = model(images, metadata)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images, metadata)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        # Calculate predictions
        _, predicted = torch.max(outputs.data, 1)
        
        # Update metrics
        metrics.update(
            loss.item(),
            labels.cpu().numpy(),
            predicted.cpu().numpy()
        )
        
        # Update progress bar
        if batch_idx % 10 == 0:
            current_metrics = metrics.get_averages()
            pbar.set_postfix({
                'Loss': f"{current_metrics['loss']:.4f}",
                'Acc': f"{current_metrics['accuracy']:.3f}",
                'F1': f"{current_metrics['f1']:.3f}"
            })
    
    return metrics.get_averages()

def validate_epoch(model, val_loader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    metrics = MetricsTracker()
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for batch in pbar:
            images = batch['image'].to(device)
            metadata = batch['metadata'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images, metadata)
            loss = criterion(outputs, labels)
            
            _, predicted = torch.max(outputs.data, 1)
            
            metrics.update(
                loss.item(),
                labels.cpu().numpy(),
                predicted.cpu().numpy()
            )
    
    return metrics.get_averages()

def plot_training_history(train_history, val_history, save_path='training_history.png'):
    """Plot training history"""
    epochs = range(1, len(train_history['loss']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(epochs, train_history['loss'], 'b-', label='Train')
    axes[0, 0].plot(epochs, val_history['loss'], 'r-', label='Val')
    axes[0, 0].set_title('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy
    axes[0, 1].plot(epochs, train_history['accuracy'], 'b-', label='Train')
    axes[0, 1].plot(epochs, val_history['accuracy'], 'r-', label='Val')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # F1 Score
    axes[1, 0].plot(epochs, train_history['f1'], 'b-', label='Train')
    axes[1, 0].plot(epochs, val_history['f1'], 'r-', label='Val')
    axes[1, 0].set_title('F1 Score (Macro)')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Precision & Recall
    axes[1, 1].plot(epochs, train_history['precision'], 'b-', label='Train Precision')
    axes[1, 1].plot(epochs, val_history['precision'], 'r-', label='Val Precision')
    axes[1, 1].plot(epochs, train_history['recall'], 'b--', label='Train Recall')
    axes[1, 1].plot(epochs, val_history['recall'], 'r--', label='Val Recall')
    axes[1, 1].set_title('Precision & Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    # Set seed for reproducibility
    set_seed(RANDOM_SEED)
    
    print("="*60)
    print("DERMOSCOPIC IMAGE CLASSIFICATION - PHASE 1 TRAINING")
    print("="*60)
    
    # Load data
    print("Loading metadata...")
    df = pd.read_csv(META_FILE)
    print(f"Total samples: {len(df)}")
    
    # Create stratified splits
    print("Creating stratified splits...")
    train_df, val_df, test_df = create_stratified_splits(
        df, val_size=VAL_SIZE, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    
    # Save splits
    save_splits(train_df, val_df, test_df)
    log_class_distributions(train_df, val_df, test_df)
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader, test_loader, label_to_idx = create_data_loaders(
        train_df, val_df, test_df, IMAGES_DIR, 
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, weighted_sampling=True
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Create model
    print(f"\nCreating model on device: {DEVICE}")
    model = create_model(
        num_classes=NUM_CLASSES,
        metadata_dim=3,
        pretrained=True,
        fusion_type='concat',  # Start with simple concatenation
        device=DEVICE
    )
    
    # Calculate class weights for loss function
    from utils import calculate_class_weights
    class_weights = calculate_class_weights(train_df)
    class_weights_tensor = torch.tensor([
        class_weights[label] for label in sorted(class_weights.keys())
    ], dtype=torch.float32).to(DEVICE)
    
    # Create loss function
    criterion = FocalLoss(
        alpha=FOCAL_ALPHA,
        gamma=FOCAL_GAMMA,
        num_classes=NUM_CLASSES,
        class_weights=class_weights_tensor
    )
    
    # Create optimizer and scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == 'cuda' else None
    
    # Early stopping
    early_stopping = EarlyStopping(patience=PATIENCE, min_delta=0.001)
    
    # Training history
    train_history = {'loss': [], 'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    val_history = {'loss': [], 'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    
    print(f"\nStarting training for {EPOCHS} epochs...")
    print(f"Early stopping patience: {PATIENCE}")
    print(f"Using mixed precision: {scaler is not None}")
    
    best_f1 = 0.0
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print("-" * 40)
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, DEVICE, scaler)
        
        # Validate
        val_metrics = validate_epoch(model, val_loader, criterion, DEVICE)
        
        # Update scheduler
        scheduler.step()
        
        # Store history
        for key in train_history.keys():
            train_history[key].append(train_metrics[key])
            val_history[key].append(val_metrics[key])
        
        # Print epoch results
        print(f"Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"F1: {train_metrics['f1']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.4f}, "
              f"F1: {val_metrics['f1']:.4f}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Save best model
        if val_metrics['f1'] > best_f1:
            best_f1 = val_metrics['f1']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_f1': best_f1,
                'label_to_idx': label_to_idx,
                'train_history': train_history,
                'val_history': val_history
            }, 'best_model.pth')
            print(f"New best F1: {best_f1:.4f} - Model saved!")
        
        # Early stopping
        if early_stopping(val_metrics['f1'], model):
            print(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time/3600:.2f} hours")
    print(f"Best validation F1: {best_f1:.4f}")
    
    # Plot training history
    plot_training_history(train_history, val_history)
    
    # Save final results
    results = {
        'best_f1': best_f1,
        'training_time': training_time,
        'epochs_trained': len(train_history['loss']),
        'final_train_metrics': train_metrics,
        'final_val_metrics': val_metrics
    }
    
    import json
    with open('training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nTraining results saved to 'training_results.json'")
    print("Best model saved to 'best_model.pth'")
    print("Training history plot saved to 'training_history.png'")

if __name__ == "__main__":
    main()