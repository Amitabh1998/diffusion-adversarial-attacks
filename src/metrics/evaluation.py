"""
Evaluation metrics: LPIPS, SSIM, ASR.
"""

import torch
import numpy as np
import lpips
from skimage.metrics import structural_similarity as ssim

from src.config import DEVICE, MEAN, STD


class MetricsCalculator:
    """Calculate perceptual similarity metrics."""
    
    def __init__(self, device=DEVICE):
        """Initialize metrics calculator with LPIPS model."""
        self.device = device
        self.lpips_model = lpips.LPIPS(net='alex').to(device)
        self.lpips_model.eval()
        
        self.mean = torch.tensor(MEAN).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor(STD).view(1, 3, 1, 1).to(device)
    
    def denormalize(self, tensor):
        """Denormalize tensor to [0, 1] range."""
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        return (tensor * self.std + self.mean).clamp(0, 1)
    
    def compute_lpips(self, original, adversarial):
        """
        Compute LPIPS distance between original and adversarial images.
        
        Args:
            original: Original image tensor (normalized or [0,1])
            adversarial: Adversarial image tensor (normalized or [0,1])
            
        Returns:
            float: LPIPS distance (lower = more similar)
        """
        # Ensure 4D
        if original.dim() == 3:
            original = original.unsqueeze(0)
        if adversarial.dim() == 3:
            adversarial = adversarial.unsqueeze(0)
        
        # Denormalize if needed
        if original.min() < -0.5:  # Likely normalized
            original = self.denormalize(original)
        if adversarial.min() < -0.5:
            adversarial = self.denormalize(adversarial)
        
        # LPIPS expects [-1, 1] range
        original_lpips = original * 2 - 1
        adversarial_lpips = adversarial * 2 - 1
        
        with torch.no_grad():
            distance = self.lpips_model(
                original_lpips.to(self.device),
                adversarial_lpips.to(self.device)
            )
        
        return distance.item()
    
    def compute_ssim(self, original, adversarial):
        """
        Compute SSIM between original and adversarial images.
        
        Args:
            original: Original image tensor
            adversarial: Adversarial image tensor
            
        Returns:
            float: SSIM score (higher = more similar)
        """
        # Ensure 4D and denormalize
        if original.dim() == 3:
            original = original.unsqueeze(0)
        if adversarial.dim() == 3:
            adversarial = adversarial.unsqueeze(0)
        
        if original.min() < -0.5:
            original = self.denormalize(original)
        if adversarial.min() < -0.5:
            adversarial = self.denormalize(adversarial)
        
        # Convert to numpy
        orig_np = original.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        adv_np = adversarial.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        
        # Compute SSIM
        ssim_score = ssim(
            orig_np, adv_np,
            data_range=1.0,
            channel_axis=2
        )
        
        return ssim_score
    
    def compute_metrics(self, original, adversarial):
        """
        Compute both LPIPS and SSIM.
        
        Args:
            original: Original image tensor
            adversarial: Adversarial image tensor
            
        Returns:
            dict: {'lpips': float, 'ssim': float}
        """
        return {
            'lpips': self.compute_lpips(original, adversarial),
            'ssim': self.compute_ssim(original, adversarial)
        }


def compute_lpips(original, adversarial, device=DEVICE):
    """Convenience function for LPIPS computation."""
    calculator = MetricsCalculator(device)
    return calculator.compute_lpips(original, adversarial)


def compute_ssim(original, adversarial, device=DEVICE):
    """Convenience function for SSIM computation."""
    calculator = MetricsCalculator(device)
    return calculator.compute_ssim(original, adversarial)


def evaluate_attack(model, original, adversarial, label, device=DEVICE):
    """
    Evaluate a single attack instance.
    
    Args:
        model: Target model
        original: Original image tensor
        adversarial: Adversarial image tensor
        label: True label
        device: Device to use
        
    Returns:
        dict: Evaluation results
    """
    model.eval()
    
    if original.dim() == 3:
        original = original.unsqueeze(0)
    if adversarial.dim() == 3:
        adversarial = adversarial.unsqueeze(0)
    
    original = original.to(device)
    adversarial = adversarial.to(device)
    
    with torch.no_grad():
        # Clean prediction
        clean_out = model(original)
        if hasattr(clean_out, 'logits'):
            clean_out = clean_out.logits
        clean_pred = clean_out.argmax(1).item()
        
        # Adversarial prediction
        adv_out = model(adversarial)
        if hasattr(adv_out, 'logits'):
            adv_out = adv_out.logits
        adv_pred = adv_out.argmax(1).item()
    
    # Compute metrics
    calculator = MetricsCalculator(device)
    metrics = calculator.compute_metrics(original, adversarial)
    
    return {
        'clean_prediction': clean_pred,
        'adversarial_prediction': adv_pred,
        'true_label': label,
        'clean_correct': clean_pred == label,
        'attack_successful': clean_pred == label and adv_pred != label,
        'lpips': metrics['lpips'],
        'ssim': metrics['ssim']
    }
