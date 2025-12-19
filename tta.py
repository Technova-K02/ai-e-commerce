"""
Test-Time Augmentation (TTA) for improved inference
"""
import torch
import numpy as np
from tqdm import tqdm
from dataset import get_tta_transforms, DermoscopicDataset

class TTAWrapper:
    """Test-Time Augmentation wrapper for models"""
    
    def __init__(self, model, tta_transforms, device):
        self.model = model
        self.tta_transforms = tta_transforms
        self.device = device
        self.model.eval()
    
    def predict(self, images, metadata):
        """Predict with TTA"""
        batch_size = images.size(0)
        num_classes = 11  # Assuming 11 classes
        
        # Storage for all predictions
        all_predictions = []
        
        # Apply each TTA transform
        for transform_idx, transform in enumerate(self.tta_transforms):
            # Apply transform to each image in batch
            transformed_images = []
            
            for i in range(batch_size):
                # Convert tensor back to numpy for albumentations
                img_np = images[i].permute(1, 2, 0).cpu().numpy()
                
                # Denormalize
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img_np = img_np * std + mean
                img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
                
                # Apply transform
                transformed = transform(image=img_np)
                transformed_img = transformed['image']
                
                transformed_images.append(transformed_img)
            
            # Stack transformed images
            transformed_batch = torch.stack(transformed_images).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(transformed_batch, metadata)
                probabilities = torch.softmax(outputs, dim=1)
                all_predictions.append(probabilities.cpu().numpy())
        
        # Average all predictions
        avg_predictions = np.mean(all_predictions, axis=0)
        
        return torch.tensor(avg_predictions).to(self.device)
    
    def predict_dataset(self, dataset, batch_size=16):
        """Predict entire dataset with TTA"""
        data_loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False, 
            num_workers=4, pin_memory=True
        )
        
        all_predictions = []
        all_labels = []
        
        for batch in tqdm(data_loader, desc="TTA Inference"):
            images = batch['image'].to(self.device)
            metadata = batch['metadata'].to(self.device)
            labels = batch['label']
            
            # Get TTA predictions
            predictions = self.predict(images, metadata)
            
            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(labels.numpy())
        
        return np.vstack(all_predictions), np.concatenate(all_labels)

def evaluate_with_tta(model, test_df, images_dir, device, image_size=512, 
                     batch_size=16, num_workers=4):
    """Evaluate model with Test-Time Augmentation"""
    
    # Get TTA transforms
    tta_transforms = get_tta_transforms(image_size)
    
    # Create TTA wrapper
    tta_model = TTAWrapper(model, tta_transforms, device)
    
    # Create test dataset (without augmentation)
    from dataset import get_transforms
    test_transform = get_transforms(image_size=image_size, is_training=False)
    test_dataset = DermoscopicDataset(test_df, images_dir, test_transform, is_training=False)
    
    print(f"Evaluating with {len(tta_transforms)} TTA transforms...")
    
    # Get predictions with TTA
    predictions, labels = tta_model.predict_dataset(test_dataset, batch_size)
    
    # Convert to class predictions
    predicted_classes = np.argmax(predictions, axis=1)
    
    return labels, predicted_classes, predictions

def compare_tta_vs_normal(model, test_df, images_dir, device, image_size=512):
    """Compare TTA vs normal inference"""
    
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from dataset import get_transforms
    
    # Normal inference
    print("Running normal inference...")
    test_transform = get_transforms(image_size=image_size, is_training=False)
    test_dataset = DermoscopicDataset(test_df, images_dir, test_transform, is_training=False)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=16, shuffle=False, num_workers=4
    )
    
    model.eval()
    normal_predictions = []
    labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Normal Inference"):
            images = batch['image'].to(device)
            metadata = batch['metadata'].to(device)
            batch_labels = batch['label']
            
            outputs = model(images, metadata)
            _, predicted = torch.max(outputs, 1)
            
            normal_predictions.extend(predicted.cpu().numpy())
            labels.extend(batch_labels.numpy())
    
    # TTA inference
    print("Running TTA inference...")
    tta_labels, tta_predictions, _ = evaluate_with_tta(
        model, test_df, images_dir, device, image_size
    )
    
    # Calculate metrics
    normal_acc = accuracy_score(labels, normal_predictions)
    tta_acc = accuracy_score(tta_labels, tta_predictions)
    
    normal_f1 = precision_recall_fscore_support(labels, normal_predictions, average='macro')[2]
    tta_f1 = precision_recall_fscore_support(tta_labels, tta_predictions, average='macro')[2]
    
    print(f"\nComparison Results:")
    print(f"Normal Inference - Accuracy: {normal_acc:.4f}, F1: {normal_f1:.4f}")
    print(f"TTA Inference    - Accuracy: {tta_acc:.4f}, F1: {tta_f1:.4f}")
    print(f"TTA Improvement  - Accuracy: +{tta_acc - normal_acc:.4f}, F1: +{tta_f1 - normal_f1:.4f}")
    
    return {
        'normal': {'accuracy': normal_acc, 'f1': normal_f1},
        'tta': {'accuracy': tta_acc, 'f1': tta_f1},
        'improvement': {'accuracy': tta_acc - normal_acc, 'f1': tta_f1 - normal_f1}
    }

class TTADataset(torch.utils.data.Dataset):
    """Dataset wrapper for TTA that applies multiple transforms"""
    
    def __init__(self, base_dataset, tta_transforms):
        self.base_dataset = base_dataset
        self.tta_transforms = tta_transforms
        self.num_tta = len(tta_transforms)
    
    def __len__(self):
        return len(self.base_dataset) * self.num_tta
    
    def __getitem__(self, idx):
        # Get base sample index and TTA transform index
        base_idx = idx // self.num_tta
        tta_idx = idx % self.num_tta
        
        # Get base sample
        sample = self.base_dataset[base_idx]
        
        # Apply TTA transform
        # Note: This is a simplified version - in practice, you'd need to
        # handle the transform application more carefully
        sample['tta_idx'] = tta_idx
        
        return sample

if __name__ == "__main__":
    # Example usage
    from config import *
    from model import create_model
    import pandas as pd
    
    # Load model
    model = create_model(device=DEVICE)
    checkpoint = torch.load('best_model.pth', map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Load test data
    test_df = pd.read_csv('test_meta.csv')
    
    # Compare TTA vs normal
    results = compare_tta_vs_normal(model, test_df, IMAGES_DIR, DEVICE)
    
    print(f"\nTTA provides {results['improvement']['f1']:.4f} F1 improvement!")