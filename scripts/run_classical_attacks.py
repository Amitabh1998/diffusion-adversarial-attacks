#!/usr/bin/env python3
"""
Run classical adversarial attacks (FGSM, PGD, C&W).

Usage:
    python scripts/run_classical_attacks.py --attack fgsm --epsilon 0.01
    python scripts/run_classical_attacks.py --attack pgd --epsilon 0.01
    python scripts/run_classical_attacks.py --attack cw --c 0.01
    python scripts/run_classical_attacks.py --attack all
"""

import argparse
import sys
import json
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pandas as pd

from models.factory import load_all_models
from src.data_loader import get_dataloaders
from src.attacks.classical import ClassicalAttacker, run_all_classical_attacks
from src.metrics.evaluation import MetricsCalculator
from src.config import (
    DEVICE, RESULTS_DIR, EPSILON_VALUES, CW_C_VALUES
)


def run_attack(attack_type, models, test_loader, **kwargs):
    """Run a specific attack on all models."""
    results = {}
    metrics_calc = MetricsCalculator(DEVICE)
    
    for model_name, model in models.items():
        print(f"\n  Attacking {model_name}...")
        attacker = ClassicalAttacker(model, DEVICE)
        
        result = attacker.evaluate_attack(test_loader, attack_type, **kwargs)
        result['model'] = model_name
        results[model_name] = result
        
        print(f"    Clean Acc: {result['clean_accuracy']:.2f}%")
        print(f"    Adv Acc: {result['adversarial_accuracy']:.2f}%")
        print(f"    ASR: {result['attack_success_rate']:.2f}%")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Run classical adversarial attacks')
    parser.add_argument('--attack', type=str, default='all',
                       choices=['all', 'fgsm', 'pgd', 'cw'],
                       help='Attack type (default: all)')
    parser.add_argument('--epsilon', type=float, default=0.01,
                       help='Perturbation budget for FGSM/PGD (default: 0.01)')
    parser.add_argument('--c', type=float, default=0.01,
                       help='Confidence for C&W attack (default: 0.01)')
    parser.add_argument('--samples', type=int, default=1280,
                       help='Number of samples to attack (default: 1280)')
    args = parser.parse_args()

    print("=" * 60)
    print("CLASSICAL ADVERSARIAL ATTACKS")
    print("=" * 60)

    # Load models
    print("\nLoading trained models...")
    models = load_all_models(DEVICE)
    
    if not models:
        print("❌ No trained models found!")
        print("Please run: python scripts/train_classifiers.py --model all")
        return

    print(f"✅ Loaded {len(models)} models: {list(models.keys())}")

    # Load test data
    print("\nLoading test data...")
    _, _, test_loader = get_dataloaders()
    print(f"✅ {len(test_loader.dataset)} test samples")

    all_results = {}

    if args.attack == 'all':
        # Run all attacks with all parameters
        print("\n" + "=" * 60)
        print("Running all classical attacks...")
        print("=" * 60)
        
        # FGSM
        for eps in EPSILON_VALUES:
            print(f"\n[FGSM] ε = {eps}")
            results = run_attack('fgsm', models, test_loader, epsilon=eps)
            all_results[f'fgsm_eps{eps}'] = results
        
        # PGD
        for eps in EPSILON_VALUES:
            print(f"\n[PGD] ε = {eps}")
            results = run_attack('pgd', models, test_loader, epsilon=eps)
            all_results[f'pgd_eps{eps}'] = results
        
        # C&W
        for c in CW_C_VALUES:
            print(f"\n[C&W] c = {c}")
            results = run_attack('cw', models, test_loader, c=c)
            all_results[f'cw_c{c}'] = results
    
    else:
        # Run specific attack
        if args.attack == 'fgsm':
            print(f"\n[FGSM] ε = {args.epsilon}")
            results = run_attack('fgsm', models, test_loader, epsilon=args.epsilon)
            all_results[f'fgsm_eps{args.epsilon}'] = results
        
        elif args.attack == 'pgd':
            print(f"\n[PGD] ε = {args.epsilon}")
            results = run_attack('pgd', models, test_loader, epsilon=args.epsilon)
            all_results[f'pgd_eps{args.epsilon}'] = results
        
        elif args.attack == 'cw':
            print(f"\n[C&W] c = {args.c}")
            results = run_attack('cw', models, test_loader, c=args.c)
            all_results[f'cw_c{args.c}'] = results

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save as JSON
    json_path = RESULTS_DIR / 'classical_attacks_results.json'
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✅ Results saved to: {json_path}")

    # Create summary table
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    rows = []
    for attack_key, attack_results in all_results.items():
        for model_name, result in attack_results.items():
            rows.append({
                'Attack': attack_key,
                'Model': model_name,
                'Clean Acc': f"{result['clean_accuracy']:.2f}%",
                'Adv Acc': f"{result['adversarial_accuracy']:.2f}%",
                'ASR': f"{result['attack_success_rate']:.2f}%"
            })
    
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    
    csv_path = RESULTS_DIR / 'classical_attacks_summary.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Summary saved to: {csv_path}")


if __name__ == "__main__":
    main()
