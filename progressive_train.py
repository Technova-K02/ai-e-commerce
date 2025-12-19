"""
Progressive Resizing Training Script - Phase 2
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
from dataset import create_data_loaders, mixup_data, cutmix_data, mixup_criterion
from model import create_model, FocalLoss, LabelSmoothingCrossEntropy
from lr_finder import find_optimal_lr
from tta import evaluate_with_tta

class ProgressiveTrainer:
    """Progressive resizing trainer with Phase 2 enhancements"""
    
    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE
        self.best_f1 = 0.0
        self.training_history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [],
            'val_loss': [], 'val_acc': [], 'val_f1': [],
            'learning_rates': [], 'image_sizes': []
        }
    
    def train_stage(self, model, train_loader, val_loader, criterion, optimizer, 
                   scheduler, scaler, stage_name, epochs, image_size):
        """Train one stage of progressive resizing"""
        
        print(f"\n{'='*60}")
        print(f"TRAINING STAGE: {stage_name} (Image Size: {image_size}x{image_size})")
        print(f"{'='*60}")
        
        stage_best_f1 = 0.0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs} - {stage_name}")
            print("-" * 50)
            
            # Train epoch
            train_metrics = self.train_epoch(
                model, train_loader, criterion, optimizer, scaler, image_size
            )
            
            # Validate epoch
            val_metrics = self.validate_epoch(model, val_loader, criterion)
            
            # Update scheduler
            scheduler.step()
            
            # Store metrics
            self.training_history['train_loss'].append(train_metrics['loss'])
            self.training_history['train_acc'].append(train_metrics['accuracy'])
            self.training_history['train_f1'].append(train_metrics['f1'])
            self.training_history['val_loss'].append(val_metrics['loss'])
            self.training_history['val_acc'].append(val_metrics['accuracy'])
            self.training_history['val_f1'].append(val_metrics['f1'])
            self.training_history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            self.training_history['image_sizes'].append(image_size)
            
            # Print metrics
            print(f"Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.4f}, "
                  f"F1: {train_metrics['f1']:.4f}")
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.4f}, "
                  f"F1: {val_metrics['f1']:.4f}")
            print(f"LR: {optimizer.param_groups[0]['lr']:.2e}")
            
            # Save best model
            if val_metrics['f1'] > self.best_f1:
                self.best_f1 = val_metrics['f1']
                stage_best_f1 = val_metrics['f1']
                self.save_checkpoint(model, optimizer, scheduler, epoch, stage_name)
                print(f"New best F1: {self.best_f1:.4f} - Model saved!")
        
        print(f"\n{stage_name} completed. Best F1: {stage_best_f1:.4f}")
        return stage_best_f1
    
    def train_epoch(self, model, train_loader, criterion, optimizer, scaler, image_size):
        """Train one epoch with Phase 2 enhancements"""
        model.train()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        pbar = tqdm(train_loader, desc=f'Training (Size: {image_size})')
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            metadata = batch['metadata'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Apply Mixup or CutMix randomly
            use_mixup = np.random.rand() < MIXUP_PROB
            use_cutmix = np.random.rand() < CUTMIX_PROB
            
            if use_mixup and not use_cutmix:
                # Apply Mixup
                images, labels_a, labels_b, lam = mixup_data(images, labels, MIXUP_ALPHA)
                mixed_loss = True
            elif use_cutmix and not use_mixup:
                # Apply CutMix
                images, labels_a, labels_b, lam = cutmix_data(images, labels, CUTMIX_ALPHA)
                mixed_loss = True
            else:
                mixed_loss = False
            
            optimizer.zero_grad()
            
            if scaler is not None:  # Mixed precision
                with torch.cuda.amp.autocast():
                    outputs = model(images, metadata)
                    
                    if mixed_loss:
                        loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                    else:
                        loss = criterion(outputs, labels)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images, metadata)
                
                if mixed_loss:
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:
                    loss = criterion(outputs, labels)
                
                loss.backward()
                optimizer.step()
            
            # Calculate metrics (only for non-mixed samples for simplicity)
            if not mixed_loss:
                _, predicted = torch.max(outputs.data, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            
            total_loss += loss.item()
            
            # Update progress bar
            if batch_idx % 10 == 0:
                current_loss = total_loss / (batch_idx + 1)
                pbar.set_postfix({'Loss': f'{current_loss:.4f}'})
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(train_loader)
        
        if all_predictions:  # Only if we have non-mixed predictions
            accuracy = accuracy_score(all_labels, all_predictions)
            _, _, f1, _ = precision_recall_fscore_support(
                all_labels, all_predictions, average='macro', zero_division=0
            )
        else:
            accuracy = 0.0
            f1 = 0.0
        
        return {'loss': avg_loss, 'accuracy': accuracy, 'f1': f1}
    
    def validate_epoch(self, model, val_loader, criterion):
        """Validate one epoch"""
        model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validation')
            for batch in pbar:
                images = batch['image'].to(self.device)
                metadata = batch['metadata'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = model(images, metadata)
                loss = criterion(outputs, labels)
                
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                total_loss += loss.item()
        
        # Calculate metrics
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_labels, all_predictions)
        _, _, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='macro', zero_division=0
        )
        
        return {'loss': avg_loss, 'accuracy': accuracy, 'f1': f1}
    
    def save_checkpoint(self, model, optimizer, scheduler, epoch, stage_name):
        """Save model checkpoint"""
        torch.save({
            'epoch': epoch,
            'stage': stage_name,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_f1': self.best_f1,
            'training_history': self.training_history
        }, 'best_progressive_model.pth')
    
    def plot_training_history(self):
        """Plot progressive training history"""
        epochs = range(1, len(self.training_history['train_loss']) + 1)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Loss
        axes[0, 0].plot(epochs, self.training_history['train_loss'], 'b-', label='Train')
        axes[0, 0].plot(epochs, self.training_history['val_loss'], 'r-', label='Val')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy
        axes[0, 1].plot(epochs, self.training_history['train_acc'], 'b-', label='Train')
        axes[0, 1].plot(epochs, self.training_history['val_acc'], 'r-', label='Val')
        axes[0, 1].set_title('Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # F1 Score
        axes[0, 2].plot(epochs, self.training_history['train_f1'], 'b-', label='Train')
        axes[0, 2].plot(epochs, self.training_history['val_f1'], 'r-', label='Val')
        axes[0, 2].set_title('F1 Score (Macro)')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('F1 Score')
        axes[0, 2].legend()
        axes[0, 2].grid(True)
        
        # Learning Rate
        axes[1, 0].plot(epochs, self.training_history['learning_rates'], 'g-')
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True)
        
        # Image Size
        axes[1, 1].plot(epochs, self.training_history['image_sizes'], 'purple', linewidth=2)
        axes[1, 1].set_title('Image Size Progression')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Image Size')
        axes[1, 1].grid(True)
        
        # Combined F1 with size changes
        ax2 = axes[1, 2]
        ax3 = ax2.twinx()
        
        line1 = ax2.plot(epochs, self.training_history['val_f1'], 'r-', label='Val F1')
        line2 = ax3.plot(epochs, self.training_history['image_sizes'], 'purple', 
                        linewidth=2, alpha=0.7, label='Image Size')
        
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('F1 Score', color='r')
        ax3.set_ylabel('Image Size', color='purple')
        ax2.set_title('F1 Score vs Image Size')
        
        # Combine legends
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax2.legend(lines, labels, loc='upper left')
        
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('progressive_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """Main progressive training function"""
    set_seed(RANDOM_SEED)
    
    print("="*70)
    print("PHASE 2: PROGRESSIVE RESIZING TRAINING WITH ADVANCED TECHNIQUES")
    print("="*70)
    
    # Load and prepare data
    print("Loading and preparing data...")
    df = pd.read_csv(META_FILE)
    
    # Create or load splits
    if not all(os.path.exists(f) for f in ['train_meta.csv', 'val_meta.csv', 'test_meta.csv']):
        train_df, val_df, test_df = create_stratified_splits(df)
        save_splits(train_df, val_df, test_df)
    else:
        train_df = pd.read_csv('train_meta.csv')
        val_df = pd.read_csv('val_meta.csv')
        test_df = pd.read_csv('test_meta.csv')
    
    log_class_distributions(train_df, val_df, test_df)
    
    # Create model
    print(f"\nCreating model on device: {DEVICE}")
    model = create_model(
        num_classes=NUM_CLASSES,
        metadata_dim=3,
        pretrained=True,
        fusion_type='concat',
        device=DEVICE
    )
    
    # Learning Rate Finder (optional)
    if LR_FINDER_ENABLED:
        print("\nRunning Learning Rate Finder...")
        # Create temporary data loader for LR finder
        temp_train_loader, _, _, _ = create_data_loaders(
            train_df.sample(1000), val_df, test_df, IMAGES_DIR,
            batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
            image_size=224, phase2_advanced=False
        )
        
        lr_suggestions = find_optimal_lr(model, temp_train_loader, DEVICE)
        suggested_lr = lr_suggestions['recommended']
        print(f"Suggested learning rate: {suggested_lr:.2e}")
        
        # Update learning rate
        LEARNING_RATE = suggested_lr
    
    # Setup loss function with label smoothing
    from utils import calculate_class_weights
    class_weights = calculate_class_weights(train_df)
    class_weights_tensor = torch.tensor([
        class_weights[label] for label in sorted(class_weights.keys())
    ], dtype=torch.float32).to(DEVICE)
    
    if LABEL_SMOOTHING > 0:
        criterion = LabelSmoothingCrossEntropy(
            smoothing=LABEL_SMOOTHING,
            num_classes=NUM_CLASSES,
            class_weights=class_weights_tensor
        )
        print(f"Using Label Smoothing Cross Entropy (smoothing={LABEL_SMOOTHING})")
    else:
        criterion = FocalLoss(
            alpha=FOCAL_ALPHA,
            gamma=FOCAL_GAMMA,
            num_classes=NUM_CLASSES,
            class_weights=class_weights_tensor
        )
        print("Using Focal Loss")
    
    # Create trainer
    trainer = ProgressiveTrainer(globals())
    
    # Progressive training stages
    if PROGRESSIVE_RESIZING:
        sizes = PROGRESSIVE_SIZES
        epochs_per_stage = PROGRESSIVE_EPOCHS
    else:
        sizes = [IMAGE_SIZE]
        epochs_per_stage = [EPOCHS]
    
    print(f"\nProgressive training plan:")
    for i, (size, epochs) in enumerate(zip(sizes, epochs_per_stage)):
        print(f"  Stage {i+1}: {size}x{size} for {epochs} epochs")
    
    # Training loop
    start_time = time.time()
    
    for stage_idx, (image_size, stage_epochs) in enumerate(zip(sizes, epochs_per_stage)):
        stage_name = f"Stage_{stage_idx+1}_{image_size}x{image_size}"
        
        # Create data loaders for this stage
        train_loader, val_loader, test_loader, label_to_idx = create_data_loaders(
            train_df, val_df, test_df, IMAGES_DIR,
            batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
            image_size=image_size, phase2_advanced=True
        )
        
        # Create optimizer and scheduler for this stage
        optimizer = optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )
        
        scheduler = CosineAnnealingLR(optimizer, T_max=stage_epochs, eta_min=1e-6)
        
        # Mixed precision scaler
        scaler = torch.cuda.amp.GradScaler() if DEVICE.type == 'cuda' else None
        
        # Train this stage
        stage_best_f1 = trainer.train_stage(
            model, train_loader, val_loader, criterion, optimizer,
            scheduler, scaler, stage_name, stage_epochs, image_size
        )
        
        print(f"\n{stage_name} completed with best F1: {stage_best_f1:.4f}")
    
    training_time = time.time() - start_time
    print(f"\nProgressive training completed in {training_time/3600:.2f} hours")
    print(f"Overall best F1: {trainer.best_f1:.4f}")
    
    # Plot training history
    trainer.plot_training_history()
    
    # Evaluate with TTA
    if TTA_ENABLED:
        print("\nEvaluating with Test-Time Augmentation...")
        tta_labels, tta_predictions, _ = evaluate_with_tta(
            model, test_df, IMAGES_DIR, DEVICE, image_size=sizes[-1]
        )
        
        tta_accuracy = accuracy_score(tta_labels, tta_predictions)
        _, _, tta_f1, _ = precision_recall_fscore_support(
            tta_labels, tta_predictions, average='macro', zero_division=0
        )
        
        print(f"TTA Results - Accuracy: {tta_accuracy:.4f}, F1: {tta_f1:.4f}")
    
    # Save final results
    results = {
        'progressive_training': True,
        'stages': list(zip(sizes, epochs_per_stage)),
        'best_f1': trainer.best_f1,
        'training_time_hours': training_time / 3600,
        'total_epochs': sum(epochs_per_stage),
        'label_smoothing': LABEL_SMOOTHING,
        'mixup_cutmix': True,
        'advanced_augmentation': True
    }
    
    if TTA_ENABLED:
        results['tta_accuracy'] = tta_accuracy
        results['tta_f1'] = tta_f1
    
    import json
    with open('progressive_training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nPhase 2 training completed!")
    print(f"Best model saved to 'best_progressive_model.pth'")
    print(f"Results saved to 'progressive_training_results.json'")
    print(f"Training history plot saved to 'progressive_training_history.png'")

if __name__ == "__main__":
    main()