"""
Model factory for creating and loading different architectures.
Supports: ResNet-50, EfficientNet-B0, Vision Transformer (ViT)
"""

import torch
import torch.nn as nn
import torchvision.models as models
import timm
from transformers import ViTForImageClassification
from pathlib import Path

from src.config import NUM_CLASSES, DEVICE, CHECKPOINTS_DIR


class ViTLogitsWrapper(nn.Module):
    """Wrapper to extract logits from HuggingFace ViT."""
    
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, x):
        out = self.model(x)
        return out.logits if hasattr(out, 'logits') else out


def get_model(model_name, num_classes=NUM_CLASSES, pretrained=True, device=DEVICE):
    """
    Factory function to get different model architectures.

    Args:
        model_name (str): Model name ('resnet50', 'efficientnet_b0', 'vit')
        num_classes (int): Number of output classes
        pretrained (bool): Whether to use pretrained weights
        device (str): Device to load model on

    Returns:
        torch.nn.Module: Model loaded on specified device
    """
    model_name = model_name.lower()

    if model_name == 'resnet50':
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == 'efficientnet_b0':
        model = timm.create_model(
            'efficientnet_b0',
            pretrained=pretrained,
            num_classes=num_classes
        )

    elif model_name == 'vit':
        model = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224-in21k',
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )

    else:
        raise ValueError(f"Unknown model: {model_name}. "
                        f"Choose from: resnet50, efficientnet_b0, vit")

    return model.to(device)


def load_trained_model(model_name, checkpoint_path=None, device=DEVICE, wrap_vit=True):
    """
    Load a trained model from checkpoint.
    
    Args:
        model_name: Model architecture name
        checkpoint_path: Path to checkpoint file (optional)
        device: Device to load on
        wrap_vit: Whether to wrap ViT with logits extractor
        
    Returns:
        Loaded model in eval mode
    """
    if checkpoint_path is None:
        checkpoint_path = CHECKPOINTS_DIR / f'{model_name}_best.pth'
    
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Create model without pretrained weights
    model = get_model(model_name, pretrained=False, device=device)
    
    # Load weights
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    
    # Wrap ViT for easier logits access
    if model_name == 'vit' and wrap_vit:
        model = ViTLogitsWrapper(model)
    
    model.eval()
    return model


def load_all_models(device=DEVICE):
    """
    Load all trained models.
    
    Args:
        device: Device to load on
        
    Returns:
        dict: Dictionary of model_name -> model
    """
    from src.config import MODELS_TO_TRAIN
    
    models = {}
    for name in MODELS_TO_TRAIN:
        try:
            models[name] = load_trained_model(name, device=device)
            print(f"✅ Loaded {name}")
        except FileNotFoundError as e:
            print(f"⚠️ Could not load {name}: {e}")
    
    return models


if __name__ == "__main__":
    # Test model creation
    for name in ['resnet50', 'efficientnet_b0', 'vit']:
        model = get_model(name, pretrained=True)
        print(f"{name}: {sum(p.numel() for p in model.parameters()):,} parameters")
