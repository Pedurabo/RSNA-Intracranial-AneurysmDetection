"""
Model architectures for RSNA Intracranial Aneurysm Detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Any
import timm
from transformers import ViTModel, ViTConfig


class AttentionModule(nn.Module):
    """
    Attention module for focusing on relevant regions in 3D medical images.
    """
    
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _, _ = x.size()
        
        # Channel attention
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = avg_out + max_out
        
        return x * self.sigmoid(out).view(b, c, 1, 1, 1)


class ResNet3D(nn.Module):
    """
    3D ResNet architecture adapted for medical imaging.
    """
    
    def __init__(self, 
                 block_type: str = "resnet50",
                 num_classes: int = 14,
                 in_channels: int = 1,
                 dropout: float = 0.3,
                 attention: bool = True):
        super().__init__()
        
        self.attention = attention
        
        # Base ResNet architecture
        if block_type == "resnet50":
            self.backbone = self._create_resnet50_3d(in_channels)
        elif block_type == "resnet101":
            self.backbone = self._create_resnet101_3d(in_channels)
        else:
            raise ValueError(f"Unsupported block type: {block_type}")
        
        # Attention module
        if attention:
            self.attention_module = AttentionModule(2048)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _create_resnet50_3d(self, in_channels: int) -> nn.Module:
        """Create 3D ResNet-50 backbone."""
        # This is a simplified version - in practice, you'd use a proper 3D ResNet implementation
        # from libraries like torchvision or MONAI
        
        # Placeholder implementation
        backbone = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
            
            # Layer 1
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            
            # Layer 2
            nn.Conv3d(256, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 512, kernel_size=3, padding=1),
            nn.BatchNorm3d(512),
            
            # Layer 3
            nn.Conv3d(512, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 1024, kernel_size=3, padding=1),
            nn.BatchNorm3d(1024),
            
            # Layer 4
            nn.Conv3d(1024, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(512),
            nn.ReLU(inplace=True),
            nn.Conv3d(512, 2048, kernel_size=3, padding=1),
            nn.BatchNorm3d(2048),
        )
        
        return backbone
    
    def _create_resnet101_3d(self, in_channels: int) -> nn.Module:
        """Create 3D ResNet-101 backbone."""
        # Similar to ResNet-50 but with more layers
        return self._create_resnet50_3d(in_channels)  # Simplified for now
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Backbone features
        features = self.backbone(x)
        
        # Apply attention if enabled
        if self.attention:
            features = self.attention_module(features)
        
        # Classification
        output = self.classifier(features)
        
        return output
    
    def _initialize_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


class VisionTransformer3D(nn.Module):
    """
    3D Vision Transformer for medical image classification.
    """
    
    def __init__(self,
                 image_size: Tuple[int, int, int] = (128, 128, 128),
                 patch_size: int = 16,
                 num_classes: int = 14,
                 dim: int = 768,
                 depth: int = 12,
                 heads: int = 12,
                 mlp_dim: int = 3072,
                 dropout: float = 0.3):
        super().__init__()
        
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size[0] // patch_size) * (image_size[1] // patch_size) * (image_size[2] // patch_size)
        
        # Patch embedding
        self.patch_embedding = nn.Conv3d(1, dim, kernel_size=patch_size, stride=patch_size)
        
        # Position embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        
        # Patch embedding
        patches = self.patch_embedding(x)  # (B, dim, D', H', W')
        patches = patches.flatten(2).transpose(1, 2)  # (B, num_patches, dim)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(b, -1, -1)
        patches = torch.cat([cls_tokens, patches], dim=1)
        
        # Add position embedding
        patches = patches + self.pos_embedding
        
        # Transformer encoding
        encoded = self.transformer(patches)
        
        # Classification using CLS token
        cls_output = encoded[:, 0]
        output = self.classifier(cls_output)
        
        return output
    
    def _initialize_weights(self):
        """Initialize model weights."""
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)


class EfficientNet3D(nn.Module):
    """
    3D EfficientNet architecture for medical imaging.
    """
    
    def __init__(self,
                 model_name: str = "efficientnet_b0",
                 num_classes: int = 14,
                 in_channels: int = 1,
                 dropout: float = 0.3):
        super().__init__()
        
        # Load 2D EfficientNet and convert to 3D
        self.backbone_2d = timm.create_model(model_name, pretrained=True, num_classes=0)
        
        # Convert 2D layers to 3D
        self.backbone_3d = self._convert_to_3d(self.backbone_2d, in_channels)
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, in_channels, 128, 128, 128)
            features = self.backbone_3d(dummy_input)
            feature_dim = features.shape[1]
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
    
    def _convert_to_3d(self, model_2d: nn.Module, in_channels: int) -> nn.Module:
        """Convert 2D EfficientNet to 3D."""
        model_3d = nn.ModuleList()
        
        for name, module in model_2d.named_modules():
            if isinstance(module, nn.Conv2d):
                # Convert Conv2d to Conv3d
                conv3d = nn.Conv3d(
                    in_channels if name == 'conv_stem' else module.in_channels,
                    module.out_channels,
                    kernel_size=(1, module.kernel_size[0], module.kernel_size[1]),
                    stride=(1, module.stride[0], module.stride[1]),
                    padding=(0, module.padding[0], module.padding[1]),
                    bias=module.bias is not None
                )
                model_3d.append(conv3d)
            elif isinstance(module, nn.BatchNorm2d):
                # Convert BatchNorm2d to BatchNorm3d
                bn3d = nn.BatchNorm3d(module.num_features)
                model_3d.append(bn3d)
            elif isinstance(module, nn.AdaptiveAvgPool2d):
                # Convert AdaptiveAvgPool2d to AdaptiveAvgPool3d
                pool3d = nn.AdaptiveAvgPool3d(1)
                model_3d.append(pool3d)
        
        return nn.Sequential(*model_3d)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone_3d(x)
        output = self.classifier(features)
        return output


class MultiScaleModel(nn.Module):
    """
    Multi-scale model that processes images at different resolutions.
    """
    
    def __init__(self,
                 base_model: nn.Module,
                 scales: List[float] = [0.5, 1.0, 1.5],
                 num_classes: int = 14):
        super().__init__()
        
        self.base_model = base_model
        self.scales = scales
        
        # Feature fusion
        self.feature_fusion = nn.Sequential(
            nn.Linear(len(scales) * num_classes, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        
        for scale in self.scales:
            # Resize input
            if scale != 1.0:
                scaled_size = [int(s * scale) for s in x.shape[2:]]
                scaled_x = F.interpolate(x, size=scaled_size, mode='trilinear', align_corners=False)
            else:
                scaled_x = x
            
            # Get prediction
            output = self.base_model(scaled_x)
            outputs.append(output)
        
        # Concatenate outputs
        combined = torch.cat(outputs, dim=1)
        
        # Fusion
        final_output = self.feature_fusion(combined)
        
        return final_output


class EnsembleModel(nn.Module):
    """
    Ensemble of multiple models for improved performance.
    """
    
    def __init__(self,
                 models: List[nn.Module],
                 ensemble_method: str = "mean",
                 num_classes: int = 14):
        super().__init__()
        
        self.models = nn.ModuleList(models)
        self.ensemble_method = ensemble_method
        
        if ensemble_method == "learned":
            # Learnable weights for ensemble
            self.ensemble_weights = nn.Parameter(torch.ones(len(models)))
            self.softmax = nn.Softmax(dim=0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        
        for model in self.models:
            output = model(x)
            outputs.append(output)
        
        # Stack outputs
        stacked = torch.stack(outputs, dim=0)  # (num_models, batch_size, num_classes)
        
        if self.ensemble_method == "mean":
            # Simple averaging
            ensemble_output = torch.mean(stacked, dim=0)
        elif self.ensemble_method == "learned":
            # Weighted averaging with learnable weights
            weights = self.softmax(self.ensemble_weights)
            ensemble_output = torch.sum(stacked * weights.unsqueeze(1).unsqueeze(2), dim=0)
        else:
            raise ValueError(f"Unknown ensemble method: {self.ensemble_method}")
        
        return ensemble_output


def create_model(model_config: Dict[str, Any]) -> nn.Module:
    """
    Factory function to create models based on configuration.
    
    Args:
        model_config: Model configuration dictionary
        
    Returns:
        Initialized model
    """
    model_name = model_config.get('name', 'resnet3d_50')
    num_classes = model_config.get('num_classes', 14)
    in_channels = model_config.get('in_channels', 1)
    dropout = model_config.get('dropout', 0.3)
    attention = model_config.get('attention', True)
    multi_scale = model_config.get('multi_scale', False)
    
    if model_name == "resnet3d_50":
        model = ResNet3D(
            block_type="resnet50",
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
            attention=attention
        )
    elif model_name == "resnet3d_101":
        model = ResNet3D(
            block_type="resnet101",
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout,
            attention=attention
        )
    elif model_name == "vit3d":
        model = VisionTransformer3D(
            num_classes=num_classes,
            dropout=dropout
        )
    elif model_name == "efficientnet3d":
        model = EfficientNet3D(
            num_classes=num_classes,
            in_channels=in_channels,
            dropout=dropout
        )
    else:
        raise ValueError(f"Unknown model name: {model_name}")
    
    # Wrap with multi-scale if requested
    if multi_scale:
        model = MultiScaleModel(model)
    
    return model
