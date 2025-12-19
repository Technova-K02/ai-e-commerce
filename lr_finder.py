"""
Learning Rate Finder for optimal learning rate discovery
"""
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import copy

class LRFinder:
    """Learning Rate Range Test"""
    
    def __init__(self, model, optimizer, criterion, device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        
        # Store initial state
        self.model_state = copy.deepcopy(model.state_dict())
        self.optimizer_state = copy.deepcopy(optimizer.state_dict())
        
    def find_lr(self, train_loader, start_lr=1e-7, end_lr=1e-1, num_iter=100, 
                smooth_f=0.05, diverge_th=5):
        """
        Find optimal learning rate using learning rate range test
        
        Args:
            train_loader: Training data loader
            start_lr: Starting learning rate
            end_lr: Ending learning rate
            num_iter: Number of iterations
            smooth_f: Smoothing factor for loss
            diverge_th: Threshold for stopping if loss diverges
        """
        
        # Reset model and optimizer to initial state
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
        
        # Calculate learning rate multiplier
        lr_mult = (end_lr / start_lr) ** (1 / num_iter)
        
        # Set initial learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = start_lr
        
        self.model.train()
        
        # Storage for results
        lrs = []
        losses = []
        best_loss = float('inf')
        
        # Progress bar
        pbar = tqdm(range(num_iter), desc='LR Finder')
        
        # Get iterator
        train_iter = iter(train_loader)
        
        for iteration in pbar:
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            lrs.append(current_lr)
            
            try:
                # Get next batch
                batch = next(train_iter)
            except StopIteration:
                # Restart iterator if we run out of data
                train_iter = iter(train_loader)
                batch = next(train_iter)
            
            # Move to device
            images = batch['image'].to(self.device)
            metadata = batch['metadata'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images, metadata)
            loss = self.criterion(outputs, labels)
            
            # Smooth loss
            if iteration == 0:
                smooth_loss = loss.item()
            else:
                smooth_loss = smooth_f * loss.item() + (1 - smooth_f) * smooth_loss
            
            losses.append(smooth_loss)
            
            # Check for divergence
            if smooth_loss > diverge_th * best_loss:
                print(f"\nStopping early at iteration {iteration} due to loss divergence")
                break
            
            # Update best loss
            if smooth_loss < best_loss:
                best_loss = smooth_loss
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update learning rate
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= lr_mult
            
            # Update progress bar
            pbar.set_postfix({
                'LR': f'{current_lr:.2e}',
                'Loss': f'{smooth_loss:.4f}'
            })
        
        # Reset model and optimizer
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
        
        return lrs, losses
    
    def plot_lr_find(self, lrs, losses, skip_start=10, skip_end=5, log_lr=True, 
                     save_path='lr_finder.png'):
        """Plot learning rate finder results"""
        
        # Skip some points at the beginning and end
        if skip_start > 0:
            lrs = lrs[skip_start:]
            losses = losses[skip_start:]
        
        if skip_end > 0:
            lrs = lrs[:-skip_end]
            losses = losses[:-skip_end]
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        if log_lr:
            plt.subplot(1, 2, 1)
            plt.plot(lrs, losses)
            plt.xscale('log')
            plt.xlabel('Learning Rate (log scale)')
            plt.ylabel('Loss')
            plt.title('Learning Rate Finder (Log Scale)')
            plt.grid(True)
            
            plt.subplot(1, 2, 2)
            plt.plot(np.log10(lrs), losses)
            plt.xlabel('Learning Rate (log10)')
            plt.ylabel('Loss')
            plt.title('Learning Rate Finder (Linear Log)')
            plt.grid(True)
        else:
            plt.plot(lrs, losses)
            plt.xlabel('Learning Rate')
            plt.ylabel('Loss')
            plt.title('Learning Rate Finder')
            plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        return self.suggest_lr(lrs, losses)
    
    def suggest_lr(self, lrs, losses):
        """Suggest optimal learning rate"""
        
        # Find the learning rate with steepest gradient (fastest decrease)
        gradients = np.gradient(losses)
        min_gradient_idx = np.argmin(gradients)
        suggested_lr = lrs[min_gradient_idx]
        
        # Alternative: Find LR at minimum loss
        min_loss_idx = np.argmin(losses)
        min_loss_lr = lrs[min_loss_idx]
        
        # Conservative suggestion: 1/10 of the LR at minimum loss
        conservative_lr = min_loss_lr / 10
        
        print(f"\nLearning Rate Suggestions:")
        print(f"  Steepest gradient: {suggested_lr:.2e}")
        print(f"  Minimum loss: {min_loss_lr:.2e}")
        print(f"  Conservative (1/10 min): {conservative_lr:.2e}")
        print(f"  Recommended: {conservative_lr:.2e}")
        
        return {
            'steepest': suggested_lr,
            'min_loss': min_loss_lr,
            'conservative': conservative_lr,
            'recommended': conservative_lr
        }

def find_optimal_lr(model, train_loader, device, start_lr=1e-7, end_lr=1e-1, 
                   num_iter=100):
    """
    Convenience function to find optimal learning rate
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        device: Device to run on
        start_lr: Starting learning rate
        end_lr: Ending learning rate
        num_iter: Number of iterations
    
    Returns:
        dict: Dictionary with suggested learning rates
    """
    
    # Create temporary optimizer and criterion
    optimizer = torch.optim.AdamW(model.parameters(), lr=start_lr)
    criterion = nn.CrossEntropyLoss()
    
    # Create LR finder
    lr_finder = LRFinder(model, optimizer, criterion, device)
    
    # Find learning rates
    print("Running Learning Rate Finder...")
    lrs, losses = lr_finder.find_lr(
        train_loader, start_lr=start_lr, end_lr=end_lr, num_iter=num_iter
    )
    
    # Plot and get suggestions
    suggestions = lr_finder.plot_lr_find(lrs, losses)
    
    return suggestions

if __name__ == "__main__":
    # Example usage
    from config import *
    from dataset import create_data_loaders
    from model import create_model
    from utils import create_stratified_splits
    import pandas as pd
    
    # Load data
    df = pd.read_csv(META_FILE)
    train_df, val_df, test_df = create_stratified_splits(df)
    
    # Create data loaders
    train_loader, _, _, _ = create_data_loaders(
        train_df, val_df, test_df, IMAGES_DIR, 
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS
    )
    
    # Create model
    model = create_model(device=DEVICE)
    
    # Find optimal learning rate
    lr_suggestions = find_optimal_lr(model, train_loader, DEVICE)
    
    print(f"\nRecommended learning rate: {lr_suggestions['recommended']:.2e}")
    print("Update your config.py with this learning rate!")