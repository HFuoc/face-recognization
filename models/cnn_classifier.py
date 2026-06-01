"""
Face Recognition Models
Supports multiple CNN architectures for face embedding and classification
"""

import torch
import torch.nn as nn
import torchvision.models as models
import logging

logger = logging.getLogger(__name__)


class FaceEmbeddingModel(nn.Module):
    """
    Face Embedding Model using pre-trained backbone + embedding head
    Generates face embeddings for recognition tasks
    """
    
    def __init__(self, architecture='resnet50', embedding_dim=128, pretrained=True):
        """
        Args:
            architecture: Backbone architecture (resnet50, mobilenet_v2, etc.)
            embedding_dim: Dimension of face embedding
            pretrained: Whether to use pretrained weights
        """
        super(FaceEmbeddingModel, self).__init__()
        
        self.embedding_dim = embedding_dim
        
        # Load backbone
        if architecture == 'resnet50':
            backbone = models.resnet50(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(backbone.children())[:-1])
            in_features = 2048
        
        elif architecture == 'mobilenet_v2':
            backbone = models.mobilenet_v2(pretrained=pretrained)
            self.backbone = backbone.features
            in_features = 1280
        
        elif architecture == 'efficientnet_b0':
            from torchvision.models import efficientnet_b0
            backbone = efficientnet_b0(pretrained=pretrained)
            self.backbone = backbone.features
            in_features = 1280
        
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Embedding layer
        self.embedding = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, embedding_dim)
        )
        
        logger.info(f"Face embedding model created with {architecture} backbone")
    
    def forward(self, x):
        """Forward pass"""
        x = self.backbone(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        embeddings = self.embedding(x)
        return embeddings
        
    def get_embeddings(self, x):
        """Get embeddings only (for inference)"""
        with torch.no_grad():
            return self.forward(x)


class FaceClassificationModel(nn.Module):
    """
    Face Classification Model for recognition with known classes
    Uses ArcFace or CosFace loss for better class separability
    """
    
    def __init__(self, architecture='resnet50', num_classes=None, 
                 embedding_dim=128, pretrained=True):
        """
        Args:
            architecture: Backbone architecture
            num_classes: Number of identity classes
            embedding_dim: Dimension of face embedding
            pretrained: Whether to use pretrained weights
        """
        super(FaceClassificationModel, self).__init__()
        
        if num_classes is None:
            raise ValueError("num_classes must be specified")
        
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        
        # Load backbone
        if architecture == 'resnet50':
            backbone = models.resnet50(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(backbone.children())[:-1])
            in_features = 2048
        
        elif architecture == 'mobilenet_v2':
            backbone = models.mobilenet_v2(pretrained=pretrained)
            self.backbone = backbone.features
            in_features = 1280
        
        elif architecture == 'efficientnet_b0':
            from torchvision.models import efficientnet_b0
            backbone = efficientnet_b0(pretrained=pretrained)
            self.backbone = backbone.features
            in_features = 1280
        
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Embedding layer
        self.embedding = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, embedding_dim),
            nn.BatchNorm1d(embedding_dim)
        )
        
        # Classification head
        self.classifier = nn.Linear(embedding_dim, num_classes)
        
        logger.info(f"Face classification model created with {num_classes} classes")
    
    def forward(self, x):
        """Forward pass"""
        x = self.backbone(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        embeddings = self.embedding(x)
        logits = self.classifier(embeddings)
        return embeddings, logits
    
    def get_embeddings(self, x):
        """Get embeddings only (for inference)"""
        with torch.no_grad():
            x = self.backbone(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            embeddings = self.embedding(x)
        return embeddings


class ArcFaceLoss(nn.Module):
    """
    ArcFace Loss: Angular Margin Loss
    Commonly used for face recognition tasks
    """
    
    def __init__(self, embedding_dim, num_classes, margin=0.5, scale=64):
        """
        Args:
            embedding_dim: Dimension of embeddings
            num_classes: Number of classes
            margin: Angular margin
            scale: Scale parameter
        """
        super(ArcFaceLoss, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale
        
        self.weight = nn.Parameter(torch.randn(embedding_dim, num_classes))
        nn.init.kaiming_uniform_(self.weight)
    
    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: (batch_size, embedding_dim)
            labels: (batch_size,)
        
        Returns:
            loss value
        """
        # Normalize embeddings and weights
        embeddings = nn.functional.normalize(embeddings, dim=1)
        weight = nn.functional.normalize(self.weight, dim=0)
        
        # Cosine similarity
        cos_sim = torch.mm(embeddings, weight)
        
        # Get angles
        theta = torch.acos(torch.clamp(cos_sim, -1.0, 1.0))
        
        # Add margin
        one_hot = torch.zeros_like(cos_sim)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        
        theta_margin = torch.where(one_hot.bool(), theta + self.margin, theta)
        
        # Scale and cross entropy
        logits = torch.cos(theta_margin) * self.scale
        loss = nn.functional.cross_entropy(logits, labels)
        
        return loss


def create_model(config, num_classes=None):
    """
    Create model based on configuration
    
    Args:
        config: Configuration dictionary
        num_classes: Number of classes (if doing classification)
        
    Returns:
        PyTorch model
    """
    model_config = config.get('model', {})
    
    if num_classes is None:
        # Embedding model
        model = FaceEmbeddingModel(
            architecture=model_config.get('architecture', 'resnet50'),
            embedding_dim=model_config.get('embedding_dim', 128),
            pretrained=model_config.get('pretrained', True)
        )
    else:
        # Classification model
        model = FaceClassificationModel(
            architecture=model_config.get('architecture', 'resnet50'),
            num_classes=num_classes,
            embedding_dim=model_config.get('embedding_dim', 128),
            pretrained=model_config.get('pretrained', True)
        )
    
    return model
