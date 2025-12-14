#!/usr/bin/env python3
"""
Run all adversarial attack experiments.

Usage:
    python scripts/run_experiments.py --all
    python scripts/run_experiments.py --attack classical
    python scripts/run_experiments.py --attack diffusion
    python scripts/run_experiments.py --attack p2p
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.config import DEVICE, RESULTS_DIR, FIGURES_DIR


def run_classical_attacks():
    """Run classical adversarial attacks."""
    print("\n" + "=" * 70)
    print("CLASSICAL ADVERSARIAL ATTACKS (FGSM, PGD, C&W)")
    print("=" * 70)
    
    import subprocess
    subprocess.run([sys.executable, "scripts/run_classical_attacks.py", "--attack", "all"])


def run_diffusion_attacks():
    """Run diffusion-based weather attacks."""
    print("\n" + "=" * 70)
    print("DIFFUSION-BASED WEATHER ATTACKS")
    print("=" * 70)
    
    import subprocess
    subprocess.run([sys.executable, "scripts/run_diffusion_attacks.py", "--weather", "all"])


def run_p2p_attacks():
    """Run P2P adversarial attacks."""
    print("\n" + "=" * 70)
    print("P2P (PROMPT-TO-PROMPT) ATTACKS")
    print("=" * 70)
    
    import subprocess
    subprocess.run([sys.executable, "scripts/run_p2p_attacks.py", "--weather", "all"])


def generate_comparison_report():
    """Generate comparison report from all results."""
    print("\n" + "=" * 70)
    print("GENERATING COMPARISON REPORT")
    print("=" * 70)
    
    results_files = [
        RESULTS_DIR / 'classical_attacks_results.json',
        RESULTS_DIR / 'diffusion_attacks_results.json',
        RESULTS_DIR / 'p2p_attacks_results.json'
    ]
    
    all_results = {}
    
    for filepath in results_files:
        if filepath.exists():
            with open(filepath, 'r') as f:
                data = json.load(f)
                all_results[filepath.stem] = data
                print(f"  ✅ Loaded: {filepath.name}")
        else:
            print(f"  ⚠️ Not found: {filepath.name}")
    
    # Generate summary
    report = {
        'timestamp': datetime.now().isoformat(),
        'device': str(DEVICE),
        'results': all_results
    }
    
    report_path = RESULTS_DIR / 'full_experiment_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n✅ Full report saved to: {report_path}")
    
    return report


def main():
    parser = argparse.ArgumentParser(description='Run adversarial attack experiments')
    parser.add_argument('--all', action='store_true',
                       help='Run all experiments')
    parser.add_argument('--attack', type=str, default=None,
                       choices=['classical', 'diffusion', 'p2p'],
                       help='Specific attack type to run')
    parser.add_argument('--skip-train', action='store_true',
                       help='Skip training (use existing checkpoints)')
    args = parser.parse_args()

    print("=" * 70)
    print("ADVERSARIAL ATTACK EXPERIMENTS")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Check for trained models
    from src.config import CHECKPOINTS_DIR, MODELS_TO_TRAIN
    
    missing_models = []
    for model_name in MODELS_TO_TRAIN:
        checkpoint = CHECKPOINTS_DIR / f'{model_name}_best.pth'
        if not checkpoint.exists():
            missing_models.append(model_name)
    
    if missing_models and not args.skip_train:
        print(f"\n⚠️ Missing model checkpoints: {missing_models}")
        print("Training models first...")
        
        import subprocess
        subprocess.run([sys.executable, "scripts/train_classifiers.py", "--model", "all"])
    elif missing_models:
        print(f"\n❌ Missing checkpoints: {missing_models}")
        print("Please train models first or download from:")
        print("  https://drive.google.com/drive/folders/1Bcw_-Qk-suZIP2FD2NAZ3-0vzXdVUY-K")
        return

    # Run experiments
    if args.all or args.attack is None:
        run_classical_attacks()
        run_diffusion_attacks()
        run_p2p_attacks()
        generate_comparison_report()
    
    elif args.attack == 'classical':
        run_classical_attacks()
    
    elif args.attack == 'diffusion':
        run_diffusion_attacks()
    
    elif args.attack == 'p2p':
        run_p2p_attacks()

    print("\n" + "=" * 70)
    print("EXPERIMENTS COMPLETE!")
    print("=" * 70)
    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
