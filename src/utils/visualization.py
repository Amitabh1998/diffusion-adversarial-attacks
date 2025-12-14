"""
Visualization utilities for adversarial attack results.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from pathlib import Path

from src.config import MEAN, STD, FIGURES_DIR


def denormalize(tensor, mean=MEAN, std=STD):
    """Denormalize tensor for visualization."""
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    
    if tensor.dim() == 4:
        mean = mean.unsqueeze(0)
        std = std.unsqueeze(0)
    
    return torch.clamp(tensor.cpu() * std + mean, 0, 1)


def tensor_to_numpy(tensor):
    """Convert tensor to numpy for plotting."""
    tensor = denormalize(tensor)
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    return tensor.numpy().transpose(1, 2, 0)


def plot_adversarial_examples(original, adversarial, attack_name,
                              original_pred, adversarial_pred, true_label,
                              save_path=None):
    """
    Plot original and adversarial image side by side.
    
    Args:
        original: Original image tensor
        adversarial: Adversarial image tensor
        attack_name: Name of the attack
        original_pred: Model prediction on original
        adversarial_pred: Model prediction on adversarial
        true_label: True class label
        save_path: Path to save figure (optional)
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # Original
    axes[0].imshow(tensor_to_numpy(original))
    axes[0].set_title(f"Original\nPred: {original_pred}, True: {true_label}")
    axes[0].axis('off')
    
    # Adversarial
    axes[1].imshow(tensor_to_numpy(adversarial))
    color = 'red' if adversarial_pred != true_label else 'green'
    axes[1].set_title(f"Adversarial ({attack_name})\nPred: {adversarial_pred}", color=color)
    axes[1].axis('off')
    
    # Difference (amplified)
    diff = np.abs(tensor_to_numpy(adversarial) - tensor_to_numpy(original))
    diff_amplified = np.clip(diff * 10, 0, 1)
    axes[2].imshow(diff_amplified)
    axes[2].set_title("Perturbation (10x)")
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()
    plt.close()


def plot_attack_comparison(results_dict, metric='asr', save_path=None):
    """
    Plot comparison of different attacks.
    
    Args:
        results_dict: Dictionary with attack results
        metric: Metric to plot ('asr', 'lpips', 'ssim')
        save_path: Path to save figure
    """
    attacks = list(results_dict.keys())
    values = [results_dict[a].get(metric, 0) for a in attacks]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(attacks)))
    bars = ax.bar(attacks, values, color=colors)
    
    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.annotate(f'{val:.1f}%' if metric == 'asr' else f'{val:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('Attack Method')
    ax.set_ylabel(metric.upper())
    ax.set_title(f'Attack Comparison - {metric.upper()}')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()
    plt.close()


def plot_transferability_matrix(transfer_results, save_path=None):
    """
    Plot transferability matrix heatmap.
    
    Args:
        transfer_results: 2D array of ASR values [source_model x target_model]
        save_path: Path to save figure
    """
    models = ['ResNet-50', 'EfficientNet-B0', 'ViT']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    im = ax.imshow(transfer_results, cmap='YlOrRd', vmin=0, vmax=100)
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('ASR (%)', rotation=-90, va="bottom")
    
    # Labels
    ax.set_xticks(np.arange(len(models)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels(models)
    ax.set_yticklabels(models)
    
    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    for i in range(len(models)):
        for j in range(len(models)):
            text = ax.text(j, i, f'{transfer_results[i, j]:.1f}%',
                          ha="center", va="center", color="black" if transfer_results[i, j] < 50 else "white")
    
    ax.set_title("Cross-Model Transferability (ASR %)")
    ax.set_xlabel("Target Model")
    ax.set_ylabel("Source Model")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()
    plt.close()


def plot_metrics_comparison(classical_results, diffusion_results, p2p_results, save_path=None):
    """
    Plot comprehensive comparison of all attack methods.
    
    Args:
        classical_results: Results from classical attacks
        diffusion_results: Results from diffusion attacks
        p2p_results: Results from P2P attacks
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    methods = ['FGSM', 'PGD', 'C&W', 'Diffusion', 'P2P (Fog)', 'P2P (Snow)']
    
    # Example data structure - adjust based on actual results format
    asr_values = [57.5, 58.6, 56.9, 67.5, 79.7, 65.6]
    lpips_values = [0.472, 0.472, 0.275, 0.595, 0.420, 0.449]
    ssim_values = [0.565, 0.565, 0.721, 0.479, 0.695, 0.649]
    
    colors = ['#2ecc71', '#27ae60', '#1abc9c', '#e74c3c', '#9b59b6', '#8e44ad']
    
    # ASR
    axes[0].bar(methods, asr_values, color=colors)
    axes[0].set_ylabel('Attack Success Rate (%)')
    axes[0].set_title('ASR Comparison')
    axes[0].tick_params(axis='x', rotation=45)
    
    # LPIPS
    axes[1].bar(methods, lpips_values, color=colors)
    axes[1].set_ylabel('LPIPS (lower = better)')
    axes[1].set_title('Perceptual Similarity')
    axes[1].tick_params(axis='x', rotation=45)
    
    # SSIM
    axes[2].bar(methods, ssim_values, color=colors)
    axes[2].set_ylabel('SSIM (higher = better)')
    axes[2].set_title('Structural Similarity')
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()
    plt.close()
