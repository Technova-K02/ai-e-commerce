"""
Multi-model architecture for Phase 4: Multiple DL models + ensemble
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
from collections import OrderedDict

from config import *
from model import MetadataEncoder, AttentionFusion

class MultiModelClassifier(nn.Module):
    """Multiple model classifier with different architectures"""
    
    def __init__(self, model_name='efficientnet_b4', num_classes=11, metadata_dim=3, 
                 pretrained=True, fusion_type='concat'):
        super(MultiModelClassifier, self).__init__()
        
        self.model_name = model_name
        self.fusion_type = fusion_type
        
        # Create backbone based on model name
        if 'efficientnet' in model_name:
            self.backbone = timm.create_model(model_name, pretrained=pretrained)
            backbone_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        elif 'resnet' in model_name:
            self.backbone = timm.create_model(model_name, pretrained=pretrained)
            backbone_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif 'convnext' in model_name:
            self.backbone = timm.create_model(model_name, pretrained=pretrained)
            backbone_features = self.backbone.head.fc.in_features
            self.backbone.head.fc = nn.Identity()
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        
        # Metadata encoder
        self.metadata_encoder = MetadataEncoder(
            input_dim=metadata_dim,
            hidden_dim=64,
            output_dim=128
        )
        
        # Feature fusion
        if fusion_type == 'attention':
            self.fusion = AttentionFusion(backbone_features, 128, hidden_dim=256)
            fused_dim = 256
        else:  # concat
            fused_dim = backbone_features + 128
        
        # Classifier with model-specific architecture
        if 'efficientnet_b4' in model_name:
            # Larger classifier for B4
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(fused_dim, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, num_classes)
            )
        elif 'efficientnet_b3' in model_name:
            # Medium classifier for B3
            self.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(fused_dim, 384),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(384, 192),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(192, num_classes)
            )
        else:
            # Standard classifier for other models
            self.classifier = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(fused_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes)
            )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize classifier weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, image, metadata):
        # Extract image features
        image_features = self.backbone(image)
        
        # Encode metadata
        metadata_features = self.metadata_encoder(metadata)
        
        # Fuse features
        if self.fusion_type == 'attention':
            fused_features = self.fusion(image_features, metadata_features)
        else:
            fused_features = torch.cat([image_features, metadata_features], dim=1)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return logits
    
    def get_features(self, image, metadata):
        """Extract fused features for ensemble"""
        with torch.no_grad():
            image_features = self.backbone(image)
            metadata_features = self.metadata_encoder(metadata)
            
            if self.fusion_type == 'attention':
                fused_features = self.fusion(image_features, metadata_features)
            else:
                fused_features = torch.cat([image_features, metadata_features], dim=1)
            
            return fused_features.cpu().numpy()

class CompactModel(nn.Module):
    """Compact model for ONNX export with size constraints"""
    
    def __init__(self, num_classes=11, metadata_dim=3):
        super(CompactModel, self).__init__()
        
        # Use smaller EfficientNet for size constraints
        self.backbone = timm.create_model('efficientnet_b0', pretrained=True)
        backbone_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()
        
        # Compact metadata encoder
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 64),
            nn.ReLU()
        )
        
        # Compact classifier
        fused_dim = backbone_features + 64
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(fused_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, image, metadata):
        # Extract features
        image_features = self.backbone(image)
        metadata_features = self.metadata_encoder(metadata)
        
        # Fuse and classify
        fused_features = torch.cat([image_features, metadata_features], dim=1)
        logits = self.classifier(fused_features)
        
        return logits

class StudentModel(nn.Module):
    """Student model for knowledge distillation"""
    
    def __init__(self, num_classes=11, metadata_dim=3):
        super(StudentModel, self).__init__()
        
        # Very compact backbone
        self.backbone = timm.create_model('mobilenetv3_small_100', pretrained=True)
        backbone_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()
        
        # Simple metadata encoder
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU()
        )
        
        # Compact classifier
        fused_dim = backbone_features + 32
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, image, metadata):
        image_features = self.backbone(image)
        metadata_features = self.metadata_encoder(metadata)
        fused_features = torch.cat([image_features, metadata_features], dim=1)
        logits = self.classifier(fused_features)
        return logits

def create_multi_model(model_name, num_classes=11, metadata_dim=3, pretrained=True, 
                      fusion_type='concat', device='cuda'):
    """Create multi-model classifier"""
    
    if model_name == 'compact':
        model = CompactModel(num_classes, metadata_dim)
    elif model_name == 'student':
        model = StudentModel(num_classes, metadata_dim)
    else:
        model = MultiModelClassifier(
            model_name=model_name,
            num_classes=num_classes,
            metadata_dim=metadata_dim,
            pretrained=pretrained,
            fusion_type=fusion_type
        )
    
    model = model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"{model_name} model created:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Estimated size: {total_params * 4 / 1024 / 1024:.1f} MB")
    
    return model

def get_model_size_mb(model):
    """Calculate model size in MB"""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb

def compress_model(model, target_size_mb=50):
    """Compress model to target size"""
    current_size = get_model_size_mb(model)
    
    if current_size <= target_size_mb:
        print(f"Model size {current_size:.1f}MB is already under target {target_size_mb}MB")
        return model
    
    print(f"Compressing model from {current_size:.1f}MB to target {target_size_mb}MB")
    
    # Apply quantization
    if QUANTIZATION:
        model = torch.quantization.quantize_dynamic(
            model, {nn.Linear}, dtype=torch.qint8
        )
        new_size = get_model_size_mb(model)
        print(f"After quantization: {new_size:.1f}MB")
    
    return model

class DistillationLoss(nn.Module):
    """Knowledge distillation loss"""
    
    def __init__(self, alpha=0.7, temperature=4.0):
        super(DistillationLoss, self).__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits, teacher_logits, labels):
        # Standard cross-entropy loss
        ce_loss = self.ce_loss(student_logits, labels)
        
        # Knowledge distillation loss
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        kd_loss = self.kl_loss(student_soft, teacher_soft) * (self.temperature ** 2)
        
        # Combined loss
        total_loss = self.alpha * kd_loss + (1 - self.alpha) * ce_loss
        
        return total_loss, ce_loss, kd_loss

if __name__ == "__main__":
    # Test model creation and size estimation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("Testing model sizes:")
    
    for model_name in ['efficientnet_b4', 'efficientnet_b3', 'resnet50', 'convnext_tiny', 'compact', 'student']:
        try:
            model = create_multi_model(model_name, device=device)
            size_mb = get_model_size_mb(model)
            
            print(f"{model_name}: {size_mb:.1f}MB {'✓' if size_mb <= MAX_MODEL_SIZE_MB else '✗'}")
            
            # Test forward pass
            dummy_image = torch.randn(1, 3, 512, 512).to(device)
            dummy_metadata = torch.randn(1, 3).to(device)
            
            with torch.no_grad():
                output = model(dummy_image, dummy_metadata)
                print(f"  Output shape: {output.shape}")
            
            del model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"{model_name}: Error - {e}")
    
    print(f"\nTarget size: {MAX_MODEL_SIZE_MB}MB")