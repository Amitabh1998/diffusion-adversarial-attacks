"""
Classical adversarial attacks: FGSM, PGD, C&W.
"""

import torch
import torch.nn as nn
import torchattacks
from tqdm import tqdm
import numpy as np

from src.config import (
    DEVICE, EPSILON_VALUES, PGD_ALPHA, PGD_STEPS,
    CW_C_VALUES, CW_KAPPA, CW_STEPS, CW_LR, MEAN, STD
)


class ClassicalAttacker:
    """Classical adversarial attack wrapper using torchattacks."""
    
    def __init__(self, model, device=DEVICE):
        """
        Initialize attacker.
        
        Args:
            model: Target model to attack
            device: Device to run attacks on
        """
        self.model = model
        self.device = device
        self.model.eval()
        
    def fgsm_attack(self, images, labels, epsilon=0.01):
        """
        Fast Gradient Sign Method attack.
        
        Args:
            images: Input images (normalized)
            labels: True labels
            epsilon: Perturbation budget
            
        Returns:
            Adversarial images
        """
        attack = torchattacks.FGSM(self.model, eps=epsilon)
        attack.set_normalization_used(mean=MEAN, std=STD)
        
        adv_images = attack(images.to(self.device), labels.to(self.device))
        return adv_images
    
    def pgd_attack(self, images, labels, epsilon=0.01, alpha=PGD_ALPHA, steps=PGD_STEPS):
        """
        Projected Gradient Descent attack.
        
        Args:
            images: Input images (normalized)
            labels: True labels
            epsilon: Perturbation budget
            alpha: Step size
            steps: Number of iterations
            
        Returns:
            Adversarial images
        """
        attack = torchattacks.PGD(
            self.model, 
            eps=epsilon, 
            alpha=alpha, 
            steps=steps,
            random_start=True
        )
        attack.set_normalization_used(mean=MEAN, std=STD)
        
        adv_images = attack(images.to(self.device), labels.to(self.device))
        return adv_images
    
    def cw_attack(self, images, labels, c=0.01, kappa=CW_KAPPA, steps=CW_STEPS, lr=CW_LR):
        """
        Carlini & Wagner L2 attack.
        
        Args:
            images: Input images (normalized)
            labels: True labels
            c: Confidence parameter
            kappa: Margin parameter
            steps: Number of optimization steps
            lr: Learning rate
            
        Returns:
            Adversarial images
        """
        attack = torchattacks.CW(
            self.model,
            c=c,
            kappa=kappa,
            steps=steps,
            lr=lr
        )
        attack.set_normalization_used(mean=MEAN, std=STD)
        
        adv_images = attack(images.to(self.device), labels.to(self.device))
        return adv_images
    
    def evaluate_attack(self, data_loader, attack_type='fgsm', **kwargs):
        """
        Evaluate attack on a dataset.
        
        Args:
            data_loader: DataLoader with test samples
            attack_type: Type of attack ('fgsm', 'pgd', 'cw')
            **kwargs: Attack-specific parameters
            
        Returns:
            dict: Results including clean_acc, adv_acc, asr
        """
        clean_correct = 0
        adv_correct = 0
        total = 0
        
        attack_fn = {
            'fgsm': self.fgsm_attack,
            'pgd': self.pgd_attack,
            'cw': self.cw_attack
        }[attack_type]
        
        self.model.eval()
        
        for images, labels in tqdm(data_loader, desc=f"{attack_type.upper()} Attack"):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Clean accuracy
            with torch.no_grad():
                outputs = self.model(images)
                if hasattr(outputs, 'logits'):
                    outputs = outputs.logits
                _, predicted = outputs.max(1)
                clean_correct += (predicted == labels).sum().item()
            
            # Generate adversarial examples
            adv_images = attack_fn(images, labels, **kwargs)
            
            # Adversarial accuracy
            with torch.no_grad():
                adv_outputs = self.model(adv_images)
                if hasattr(adv_outputs, 'logits'):
                    adv_outputs = adv_outputs.logits
                _, adv_predicted = adv_outputs.max(1)
                adv_correct += (adv_predicted == labels).sum().item()
            
            total += labels.size(0)
        
        clean_acc = 100.0 * clean_correct / total
        adv_acc = 100.0 * adv_correct / total
        asr = 100.0 - adv_acc  # Attack Success Rate
        
        return {
            'clean_accuracy': clean_acc,
            'adversarial_accuracy': adv_acc,
            'attack_success_rate': asr,
            'total_samples': total
        }


def run_all_classical_attacks(model, test_loader, device=DEVICE):
    """
    Run all classical attacks with multiple parameters.
    
    Args:
        model: Target model
        test_loader: Test data loader
        device: Device to use
        
    Returns:
        dict: All attack results
    """
    attacker = ClassicalAttacker(model, device)
    results = {}
    
    # FGSM attacks
    for eps in EPSILON_VALUES:
        key = f"fgsm_eps{eps}"
        results[key] = attacker.evaluate_attack(test_loader, 'fgsm', epsilon=eps)
        print(f"FGSM (ε={eps}): ASR = {results[key]['attack_success_rate']:.2f}%")
    
    # PGD attacks
    for eps in EPSILON_VALUES:
        key = f"pgd_eps{eps}"
        results[key] = attacker.evaluate_attack(test_loader, 'pgd', epsilon=eps)
        print(f"PGD (ε={eps}): ASR = {results[key]['attack_success_rate']:.2f}%")
    
    # C&W attacks
    for c in CW_C_VALUES:
        key = f"cw_c{c}"
        results[key] = attacker.evaluate_attack(test_loader, 'cw', c=c)
        print(f"C&W (c={c}): ASR = {results[key]['attack_success_rate']:.2f}%")
    
    return results
