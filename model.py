"""
EfficientNet-B4 model with metadata fusion for dermoscopic image classification
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class MetadataEncoder(nn.Module):
    """MLP encoder for metadata features"""
    def __init__(self, input_dim=3, hidden_dim=64, output_dim=128):
        super(MetadataEncoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x):
        return self.encoder(x)

class AttentionFusion(nn.Module):
    """Attention-based fusion of image and metadata features"""
    def __init__(self, image_dim, metadata_dim, hidden_dim=256):
        super(AttentionFusion, self).__init__()
        self.image_proj = nn.Linear(image_dim, hidden_dim)
        self.metadata_proj = nn.Linear(metadata_dim, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, image_features, metadata_features):
        # Project features to same dimension
        img_proj = self.image_proj(image_features).unsqueeze(1)  # [B, 1, hidden_dim]
        meta_proj = self.metadata_proj(metadata_features).unsqueeze(1)  # [B, 1, hidden_dim]
        
        # Concatenate for attention
        combined = torch.cat([img_proj, meta_proj], dim=1)  # [B, 2, hidden_dim]
        
        # Self-attention
        attended, _ = self.attention(combined, combined, combined)
        attended = self.norm(attended)
        
        # Global average pooling
        fused = attended.mean(dim=1)  # [B, hidden_dim]
        
        return fused

class DermoscopicClassifier(nn.Module):
    """EfficientNet-B4 with metadata fusion for dermoscopic image classification"""
    
    def __init__(self, num_classes=11, metadata_dim=3, pretrained=True, 
                 fusion_type='concat'):  # 'concat' or 'attention'
        super(DermoscopicClassifier, self).__init__()
        
        self.fusion_type = fusion_type
        
        # Image backbone - EfficientNet-B4
        self.backbone = timm.create_model('efficientnet_b4', pretrained=pretrained)
        
        # Get the number of features from the backbone
        backbone_features = self.backbone.classifier.in_features
        
        # Remove the original classifier
        self.backbone.classifier = nn.Identity()
        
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
        
        # Final classifier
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
        
        # Initialize weights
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
        image_features = self.backbone(image)  # [B, backbone_features]
        
        # Encode metadata
        metadata_features = self.metadata_encoder(metadata)  # [B, 128]
        
        # Fuse features
        if self.fusion_type == 'attention':
            fused_features = self.fusion(image_features, metadata_features)
        else:  # concat
            fused_features = torch.cat([image_features, metadata_features], dim=1)
        
        # Final classification
        logits = self.classifier(fused_features)
        
        return logits
    
    def get_features(self, image, metadata):
        """Extract fused features (useful for ML ensemble)"""
        with torch.no_grad():
            image_features = self.backbone(image)
            metadata_features = self.metadata_encoder(metadata)
            
            if self.fusion_type == 'attention':
                fused_features = self.fusion(image_features, metadata_features)
            else:
                fused_features = torch.cat([image_features, metadata_features], dim=1)
            
            return fused_features.cpu().numpy()

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    
    def __init__(self, alpha=0.25, gamma=2.0, num_classes=11, class_weights=None, label_smoothing=0.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            self.class_weights = None
    
    def forward(self, inputs, targets):
        # Apply label smoothing
        if self.label_smoothing > 0:
            targets_smooth = self._smooth_labels(targets, self.num_classes, self.label_smoothing)
            ce_loss = self._cross_entropy_with_soft_targets(inputs, targets_smooth)
        else:
            ce_loss = F.cross_entropy(inputs, targets, weight=self.class_weights, reduction='none')
        
        # Compute probabilities
        pt = torch.exp(-ce_loss)
        
        # Compute focal loss
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()
    
    def _smooth_labels(self, targets, num_classes, smoothing):
        """Apply label smoothing"""
        confidence = 1.0 - smoothing
        smooth_targets = torch.zeros_like(targets, dtype=torch.float).scatter_(
            1, targets.unsqueeze(1), confidence
        )
        smooth_targets += smoothing / num_classes
        return smooth_targets
    
    def _cross_entropy_with_soft_targets(self, inputs, targets):
        """Cross entropy with soft targets"""
        log_probs = F.log_softmax(inputs, dim=1)
        return -(targets * log_probs).sum(dim=1)

class LabelSmoothingCrossEntropy(nn.Module):
    """Label smoothing cross entropy loss"""
    
    def __init__(self, smoothing=0.1, num_classes=11, class_weights=None):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.confidence = 1.0 - smoothing
        
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            self.class_weights = None
    
    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=1)
        
        # Create smooth targets
        smooth_targets = torch.zeros_like(log_probs).scatter_(
            1, targets.unsqueeze(1), self.confidence
        )
        smooth_targets += self.smoothing / self.num_classes
        
        # Apply class weights if provided
        if self.class_weights is not None:
            weights = self.class_weights[targets]
            loss = -(smooth_targets * log_probs).sum(dim=1) * weights
        else:
            loss = -(smooth_targets * log_probs).sum(dim=1)
        
        return loss.mean()

def create_model(num_classes=11, metadata_dim=3, pretrained=True, 
                fusion_type='concat', device='cuda'):
    """Create and initialize the model"""
    model = DermoscopicClassifier(
        num_classes=num_classes,
        metadata_dim=metadata_dim,
        pretrained=pretrained,
        fusion_type=fusion_type
    )
    
    model = model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model created with {total_params:,} total parameters")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return model