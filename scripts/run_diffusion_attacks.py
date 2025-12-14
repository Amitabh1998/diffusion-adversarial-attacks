#!/usr/bin/env python3
"""
Run diffusion-based weather adversarial attacks.

Usage:
    python scripts/run_diffusion_attacks.py --weather fog --strength 0.65
    python scripts/run_diffusion_attacks.py --weather all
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
from src.attacks.diffusion import DiffusionAttacker, run_diffusion_attacks
from src.config import (
    DEVICE, RESULTS_DIR, FIGURES_DIR,
    DIFFUSION_STRENGTH_VALUES
)


def main():
    parser = argparse.ArgumentParser(description='Run diffusion weather attacks')
    parser.add_argument('--weather', type=str, default='fog',
                       choices=['fog', 'rain', 'snow', 'haze', 'all'],
                       help='Weather type (default: fog)')
    parser.add_argument('--strength', type=float, default=0.65,
                       help='Diffusion strength (default: 0.65)')
    parser.add_argument('--samples', type=int, default=64,
                       help='Number of samples to attack (default: 64)')
    parser.add_argument('--guidance', type=float, default=40.0,
                       help='Guidance scale (default: 40.0)')
    args = parser.parse_args()

    print("=" * 60)
    print("DIFFUSION-BASED WEATHER ATTACKS")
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

    # Initialize attacker
    print("\nInitializing diffusion attacker...")
    attacker = DiffusionAttacker(device=DEVICE)

    all_results = {}

    if args.weather == 'all':
        # Run all weather types with multiple strengths
        weather_types = ['fog', 'rain', 'snow']
        strength_values = DIFFUSION_STRENGTH_VALUES
        
        for weather in weather_types:
            for strength in strength_values:
                print(f"\n{'='*50}")
                print(f"Weather: {weather.upper()}, Strength: {strength}")
                print('='*50)
                
                results = attacker.evaluate_attack(
                    test_loader, models, weather, strength, args.samples
                )
                
                key = f"{weather}_s{strength}"
                all_results[key] = results
                
                for name, res in results.items():
                    print(f"  {name}: ASR = {res['asr']:.2f}%")
    else:
        # Run specific weather type
        print(f"\n{'='*50}")
        print(f"Weather: {args.weather.upper()}, Strength: {args.strength}")
        print('='*50)
        
        results = attacker.evaluate_attack(
            test_loader, models, args.weather, args.strength, args.samples
        )
        
        all_results[f"{args.weather}_s{args.strength}"] = results
        
        for name, res in results.items():
            print(f"  {name}: ASR = {res['asr']:.2f}%")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    json_path = RESULTS_DIR / 'diffusion_attacks_results.json'
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n✅ Results saved to: {json_path}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    rows = []
    for attack_key, attack_results in all_results.items():
        for model_name, result in attack_results.items():
            rows.append({
                'Attack': attack_key,
                'Model': model_name,
                'ASR': f"{result['asr']:.2f}%",
                'Total': result['total']
            })
    
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    
    csv_path = RESULTS_DIR / 'diffusion_attacks_summary.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Summary saved to: {csv_path}")


if __name__ == "__main__":
    main()
