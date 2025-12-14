#!/usr/bin/env python3
"""
Run Prompt-to-Prompt (P2P) adversarial attacks.

Usage:
    python scripts/run_p2p_attacks.py --weather fog --iterations 100
    python scripts/run_p2p_attacks.py --weather snow --iterations 50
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
from src.attacks.p2p import P2PAttacker, run_p2p_attacks
from src.config import (
    DEVICE, RESULTS_DIR, FIGURES_DIR,
    P2P_ITERATIONS
)


def main():
    parser = argparse.ArgumentParser(description='Run P2P adversarial attacks')
    parser.add_argument('--weather', type=str, default='fog',
                       choices=['fog', 'snow', 'rain', 'all'],
                       help='Weather type (default: fog)')
    parser.add_argument('--iterations', type=int, default=P2P_ITERATIONS,
                       help=f'Optimization iterations (default: {P2P_ITERATIONS})')
    parser.add_argument('--samples', type=int, default=64,
                       help='Number of samples to attack (default: 64)')
    parser.add_argument('--lr', type=float, default=0.10,
                       help='Learning rate (default: 0.10)')
    args = parser.parse_args()

    print("=" * 60)
    print("P2P (PROMPT-TO-PROMPT) ADVERSARIAL ATTACKS")
    print("=" * 60)
    print(f"Weather: {args.weather}")
    print(f"Iterations: {args.iterations}")
    print(f"Samples: {args.samples}")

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

    # Initialize P2P attacker
    print("\nInitializing P2P attacker...")
    attacker = P2PAttacker(device=DEVICE)

    all_results = {}

    if args.weather == 'all':
        weather_types = ['fog', 'snow']
        
        for weather in weather_types:
            print(f"\n{'='*50}")
            print(f"P2P {weather.upper()} Attack")
            print('='*50)
            
            results = attacker.evaluate(
                test_loader, models, weather, args.samples
            )
            
            all_results[weather] = results
            
            print(f"\nResults ({weather}):")
            for name, res in results.items():
                print(f"  {name}: ASR = {res['asr']:.2f}% ({res['fooled']}/{res['correct']})")
    else:
        print(f"\n{'='*50}")
        print(f"P2P {args.weather.upper()} Attack")
        print('='*50)
        
        results = attacker.evaluate(
            test_loader, models, args.weather, args.samples
        )
        
        all_results[args.weather] = results
        
        print(f"\nResults ({args.weather}):")
        for name, res in results.items():
            print(f"  {name}: ASR = {res['asr']:.2f}% ({res['fooled']}/{res['correct']})")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    json_path = RESULTS_DIR / 'p2p_attacks_results.json'
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✅ Results saved to: {json_path}")

    # Summary
    print("\n" + "=" * 60)
    print("P2P ATTACK SUMMARY")
    print("=" * 60)
    
    rows = []
    for weather, weather_results in all_results.items():
        for model_name, result in weather_results.items():
            rows.append({
                'Weather': weather,
                'Model': model_name,
                'Correct': result['correct'],
                'Fooled': result['fooled'],
                'ASR': f"{result['asr']:.2f}%"
            })
    
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    
    # Overall stats
    print("\n" + "-" * 40)
    for weather in all_results.keys():
        total_correct = sum(all_results[weather][m]['correct'] for m in all_results[weather])
        total_fooled = sum(all_results[weather][m]['fooled'] for m in all_results[weather])
        avg_asr = 100.0 * total_fooled / total_correct if total_correct > 0 else 0
        print(f"P2P {weather.upper()} Overall ASR: {avg_asr:.2f}%")
    
    csv_path = RESULTS_DIR / 'p2p_attacks_summary.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Summary saved to: {csv_path}")


if __name__ == "__main__":
    main()
