# Results Directory

This directory contains experiment results and figures.

## Structure

```
results/
├── figures/           # Visualization outputs
│   ├── attack_comparison.png
│   ├── adversarial_examples.png
│   └── transferability_matrix.png
├── logs/              # Training and experiment logs
├── classical_attacks_results.json
├── diffusion_attacks_results.json
├── p2p_attacks_results.json
└── full_experiment_report.json
```

## Generating Results

Run the experiments to generate results:

```bash
python scripts/run_experiments.py --all
```
