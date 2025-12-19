"""
Custom PyTorch Dataset for dermoscopic images with metadata
"""
import os
import torch
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

class DermoscopicDataset(Dataset):
    def __init__(self, df, images_dir, transform=None, is_training=True):
        """
        Args:
            df: DataFrame with image metadata
            images_dir: Directory containing images
            transform: Albumentations transform pipeline
            is_training: Whether this is training data (affects augmentation)
        """
        self.df = df.reset_index(drop=True)
        self.images_dir = images_dir
        self.transform = transform
        self.is_training = is_training
        
        # Create label to index mapping
        self.label_to_idx = {label: idx for idx, label in enumerate(sorted(df['label'].unique()))}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        
        print(f"Dataset created with {len(self.df)} samples")
        print(f"Label mapping: {self.label_to_idx}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_path = os.path.join(self.images_dir, f"{row['imgFName']}.jpg")
        if not os.path.exists(img_path):
            # Try .png extension
            img_path = os.path.join(self.images_dir, f"{row['imgFName']}.png")
        
        try:
            image = Image.open(img_path).convert('RGB')
            image = np.array(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image as fallback
            image = np.zeros((512, 512, 3), dtype=np.uint8)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            # Default transform if none provided
            transform = A.Compose([
                A.Resize(512, 512),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
            transformed = transform(image=image)
            image = transformed['image']
        
        # Prepare metadata
        metadata = torch.tensor([
            row['age_norm'],
            row['gender_enc'],
            row['location_enc']
        ], dtype=torch.float32)
        
        # Get label
        label = self.label_to_idx[row['label']]
        label = torch.tensor(label, dtype=torch.long)
        
        return {
            'image': image,
            'metadata': metadata,
            'label': label,
            'img_name': row['imgFName']
        }

class GridMask(A.DualTransform):
    """GridMask augmentation for medical images"""
    def __init__(self, num_grid=3, fill_value=0, rotate=0, mode=0, always_apply=False, p=0.5):
        super(GridMask, self).__init__(always_apply, p)
        self.num_grid = num_grid
        self.fill_value = fill_value
        self.rotate = rotate
        self.mode = mode

    def apply(self, image, mask=None, **params):
        if mask is None:
            mask = self.generate_mask(image.shape[:2])
        return image * mask

    def generate_mask(self, img_shape):
        h, w = img_shape
        d1, d2 = np.random.randint(2, h//3), np.random.randint(2, w//3)
        hh, ww = h // d1, w // d2
        mask = np.ones((hh, ww), np.float32)
        mask[::2, ::2] = self.fill_value
        mask = cv2.resize(mask, (w, h))
        return mask

def get_transforms(image_size=512, is_training=True, phase2_advanced=False):
    """Get augmentation transforms with Phase 2 enhancements"""
    
    if is_training:
        if phase2_advanced:
            # Phase 2: Advanced augmentations
            transform = A.Compose([
                A.Resize(image_size, image_size),
                
                # Geometric augmentations
                A.RandomRotate90(p=0.5),
                A.Rotate(limit=180, p=0.8),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.5
                ),
                
                # Phase 2: Elastic deformation (medical-specific)
                A.ElasticTransform(
                    alpha=120,
                    sigma=6,
                    alpha_affine=0,
                    p=0.3
                ),
                
                # Color augmentations
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=0.5
                ),
                A.CLAHE(clip_limit=2.0, p=0.3),
                
                # Phase 2: Advanced color augmentations
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                A.ChannelShuffle(p=0.2),
                
                # Noise and blur
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0)),
                    A.GaussianBlur(blur_limit=3),
                    A.MotionBlur(blur_limit=3),
                    A.MedianBlur(blur_limit=3),
                ], p=0.4),
                
                # Phase 2: GridMask (structured occlusion)
                GridMask(num_grid=3, fill_value=0, p=0.3),
                
                # Cutout/Coarse dropout
                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    min_holes=1,
                    min_height=8,
                    min_width=8,
                    fill_value=0,
                    p=0.3
                ),
                
                # Phase 2: Additional occlusion
                A.Cutout(
                    num_holes=8,
                    max_h_size=16,
                    max_w_size=16,
                    fill_value=0,
                    p=0.3
                ),
                
                # Normalization
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            # Phase 1: Original augmentations
            transform = A.Compose([
                A.Resize(image_size, image_size),
                
                # Geometric augmentations
                A.RandomRotate90(p=0.5),
                A.Rotate(limit=180, p=0.8),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.5
                ),
                
                # Color augmentations
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=0.5
                ),
                A.CLAHE(clip_limit=2.0, p=0.3),
                
                # Noise and blur
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0)),
                    A.GaussianBlur(blur_limit=3),
                    A.MotionBlur(blur_limit=3),
                ], p=0.3),
                
                # Cutout/Coarse dropout
                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    min_holes=1,
                    min_height=8,
                    min_width=8,
                    fill_value=0,
                    p=0.3
                ),
                
                # Normalization
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
    else:
        # Validation/test transforms - no augmentation
        transform = A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    return transform

def get_tta_transforms(image_size=512):
    """Get Test-Time Augmentation transforms"""
    tta_transforms = []
    
    # Original
    tta_transforms.append(A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]))
    
    # Horizontal flip
    tta_transforms.append(A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]))
    
    # Vertical flip
    tta_transforms.append(A.Compose([
        A.Resize(image_size, image_size),
        A.VerticalFlip(p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]))
    
    # Both flips
    tta_transforms.append(A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=1.0),
        A.VerticalFlip(p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]))
    
    # Rotations
    for angle in [90, 180, 270]:
        tta_transforms.append(A.Compose([
            A.Resize(image_size, image_size),
            A.Rotate(limit=[angle-1, angle+1], p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]))
    
    # Slight brightness variations
    tta_transforms.append(A.Compose([
        A.Resize(image_size, image_size),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ]))
    
    return tta_transforms

def create_data_loaders(train_df, val_df, test_df, images_dir, batch_size=16, 
                       num_workers=4, weighted_sampling=True, image_size=512, phase2_advanced=False):
    """Create data loaders for train/val/test sets"""
    
    # Get transforms
    train_transform = get_transforms(image_size=image_size, is_training=True, phase2_advanced=phase2_advanced)
    val_transform = get_transforms(image_size=image_size, is_training=False)
    
    # Create datasets
    train_dataset = DermoscopicDataset(train_df, images_dir, train_transform, is_training=True)
    val_dataset = DermoscopicDataset(val_df, images_dir, val_transform, is_training=False)
    test_dataset = DermoscopicDataset(test_df, images_dir, val_transform, is_training=False)
    
    # Create weighted sampler for training if requested
    sampler = None
    if weighted_sampling:
        from utils import calculate_class_weights, create_weighted_sampler
        class_weights = calculate_class_weights(train_df)
        sampler = create_weighted_sampler(train_df, class_weights)
        print("Using weighted sampling for training")
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),  # Don't shuffle if using sampler
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset.label_to_idx

def mixup_data(x, y, alpha=1.0):
    """Apply mixup augmentation"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def cutmix_data(x, y, alpha=1.0):
    """Apply CutMix augmentation"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size)

    y_a, y_b = y, y[index]
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
    
    # Adjust lambda to exactly match pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    return x, y_a, y_b, lam

def rand_bbox(size, lam):
    """Generate random bounding box for CutMix"""
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = np.int32(W * cut_rat)
    cut_h = np.int32(H * cut_rat)

    # Uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss calculation"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)