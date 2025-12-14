#!/usr/bin/env python3
"""
Evaluate cross-model transferability of adversarial attacks.

Usage:
    python scripts/evaluate_transferability.py --attack classical
    python scripts/evaluate_transferability.py --attack p2p --weather fog
"""

import argparse
import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from models.factory import load_all_models
from src.data_loader import get_dataloaders
from src.attacks.classical import ClassicalAttacker
from src.config import DEVICE, RESULTS_DIR, FIGURES_DIR


def evaluate_classical_transferability(models, test_loader, attack_type='fgsm', 
                                       epsilon=0.01, num_samples=500):
    """
    Evaluate transferability of classical attacks across models.
    
    For each source model, generate adversarial examples and evaluate on all target models.
    """
    print(f"\nEvaluating {attack_type.upper()} transferability (ε={epsilon})")
    
    model_names = list(models.keys())
    n_models = len(model_names)
    
    # Transfer matrix: [source][target] = ASR
    transfer_matrix = np.zeros((n_models, n_models))
    
    for src_idx, src_name in enumerate(model_names):
        print(f"\n  Source: {src_name}")
        src_model = models[src_name]
        attacker = ClassicalAttacker(src_model, DEVICE)
        
        # Track results for each target
        target_results = {name: {'correct': 0, 'fooled': 0} for name in model_names}
        sample_count = 0
        
        for images, labels in tqdm(test_loader, desc=f"    Attacking", leave=False):
            if sample_count >= num_samples:
                break
                
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            # Generate adversarial examples using source model
            if attack_type == 'fgsm':
                adv_images = attacker.fgsm_attack(images, labels, epsilon)
            elif attack_type == 'pgd':
                adv_images = attacker.pgd_attack(images, labels, epsilon)
            else:
                adv_images = attacker.cw_attack(images, labels, c=epsilon)
            
            # Evaluate on all target models
            for tgt_name, tgt_model in models.items():
                tgt_model.eval()
                with torch.no_grad():
                    # Clean predictions
                    clean_out = tgt_model(images)
                    if hasattr(clean_out, 'logits'):
                        clean_out = clean_out.logits
                    clean_preds = clean_out.argmax(1)
                    
                    # Adversarial predictions
                    adv_out = tgt_model(adv_images)
                    if hasattr(adv_out, 'logits'):
                        adv_out = adv_out.logits
                    adv_preds = adv_out.argmax(1)
                    
                    # Count only samples correctly classified on clean images
                    correct_mask = clean_preds == labels
                    fooled_mask = adv_preds != labels
                    
                    target_results[tgt_name]['correct'] += correct_mask.sum().item()
                    target_results[tgt_name]['fooled'] += (correct_mask & fooled_mask).sum().item()
            
            sample_count += images.size(0)
        
        # Calculate ASR for each target
        for tgt_idx, tgt_name in enumerate(model_names):
            correct = target_results[tgt_name]['correct']
            fooled = target_results[tgt_name]['fooled']
            asr = 100.0 * fooled / correct if correct > 0 else 0
            transfer_matrix[src_idx, tgt_idx] = asr
            print(f"    → {tgt_name}: ASR = {asr:.2f}%")
    
    return transfer_matrix, model_names


def main():
    parser = argparse.ArgumentParser(description='Evaluate attack transferability')
    parser.add_argument('--attack', type=str, default='classical',
                       choices=['classical', 'p2p'],
                       help='Attack type to evaluate')
    parser.add_argument('--weather', type=str, default='fog',
                       help='Weather type for P2P attacks')
    parser.add_argument('--epsilon', type=float, default=0.01,
                       help='Epsilon for classical attacks')
    parser.add_argument('--samples', type=int, default=500,
                       help='Number of samples')
    args = parser.parse_args()

    print("=" * 60)
    print("TRANSFERABILITY ANALYSIS")
    print("=" * 60)

    # Load models
    print("\nLoading models...")
    models = load_all_models(DEVICE)
    print(f"✅ Loaded {len(models)} models")

    # Load data
    print("\nLoading test data...")
    _, _, test_loader = get_dataloaders()

    if args.attack == 'classical':
        # Evaluate FGSM, PGD transferability
        results = {}
        
        for attack_type in ['fgsm', 'pgd']:
            matrix, names = evaluate_classical_transferability(
                models, test_loader, attack_type, args.epsilon, args.samples
            )
            results[attack_type] = {
                'matrix': matrix.tolist(),
                'model_names': names
            }
            
            # Print matrix
            print(f"\n{attack_type.upper()} Transfer Matrix (Source → Target):")
            df = pd.DataFrame(matrix, index=names, columns=names)
            print(df.round(2).to_string())
            
            # Calculate average cross-model transfer
            mask = ~np.eye(len(names), dtype=bool)
            avg_transfer = matrix[mask].mean()
            print(f"\nAverage Cross-Model ASR: {avg_transfer:.2f}%")
        
        # Save results
        output_path = RESULTS_DIR / 'classical_transferability.json'
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✅ Results saved to: {output_path}")
    
    else:
        print("\nP2P transferability analysis...")
        print("Note: P2P attacks are model-agnostic by design.")
        print("See p2p_attacks_results.json for per-model ASR.")


if __name__ == "__main__":
    main()
