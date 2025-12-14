# Diffusion-Based Adversarial Attacks on Traffic Sign Recognition

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1tnBSgXKnIvEhn2OLRsffC6BBGa3cxHcz?usp=sharing)

A comprehensive framework for evaluating adversarial attacks on traffic sign recognition systems, comparing classical gradient-based attacks (FGSM, PGD, C&W) with novel diffusion-based weather perturbation attacks using Stable Diffusion.

![Attack Comparison](results/figures/attack_comparison.png)

## 📓 Notebook

**Full implementation notebook with all experiments:**

[![Download Notebook](https://img.shields.io/badge/Download-Notebook-blue?style=for-the-badge&logo=google-drive)](https://drive.google.com/file/d/1tnBSgXKnIvEhn2OLRsffC6BBGa3cxHcz/view?usp=drive_link)

> The notebook contains the complete implementation including training, classical attacks, diffusion-based weather attacks, and P2P attacks with all experimental results.

## 🎯 Key Results

| Method | Best ASR | Avg ASR | LPIPS | SSIM |
|--------|----------|---------|-------|------|
| FGSM | 57.50% | 52.59% | 0.472 | 0.565 |
| PGD | 58.59% | 53.26% | 0.472 | 0.565 |
| C&W | 56.88% | 50.32% | 0.275 | 0.721 |
| Diffusion | 67.48% | 52.49% | 0.595 | 0.479 |
| **P2P (Fog)** | **84.4%** | **79.69%** | 0.420 | 0.695 |
| P2P (Snow) | 68.8% | 65.62% | 0.449 | 0.649 |

**P2P attacks achieve 79.7% attack success rate while maintaining good perceptual quality!**

## 📋 Table of Contents

- [Notebook](#-notebook)
- [Features](#-features)
- [Installation](#-installation)
- [Dataset Setup](#-dataset-setup)
- [Pre-trained Models](#-pre-trained-models)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Results](#-results)
- [Citation](#-citation)
- [License](#-license)

## ✨ Features

- **Classical Attacks**: FGSM, PGD, C&W implementations using torchattacks
- **Diffusion-Based Attacks**: Weather perturbations (fog, rain, snow) using Stable Diffusion
- **P2P Attacks**: Prompt-to-Prompt adversarial attacks with latent space optimization
- **Multiple Architectures**: ResNet-50, EfficientNet-B0, Vision Transformer (ViT)
- **Comprehensive Metrics**: ASR, LPIPS, SSIM, cross-model transferability
- **Reproducible**: Seeded experiments with configurable parameters

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended: 16GB+ VRAM)
- Git

### Clone Repository

```bash
git clone https://github.com/Amitabh1998/diffusion-adversarial-attacks.git
cd diffusion-adversarial-attacks
```

### Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

## 📁 Dataset Setup

This project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset.

### Option 1: Automatic Download

```bash
python scripts/download_dataset.py
```

### Option 2: Manual Download

1. Download from [Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) or [INI Benchmark](https://benchmark.ini.rub.de/gtsrb_dataset.html)
2. Extract to `data/GTSRB_dataset/`

Expected structure:
```
data/
└── GTSRB_dataset/
    ├── GTSRB_final_training_images/
    │   ├── 00000/
    │   ├── 00001/
    │   └── ...
    ├── GTSRB_final_test_images/
    │   └── GTSRB/
    └── GTSRB_Final_Test_GT/
        └── GT-final_test.csv
```

## 🏋️ Pre-trained Models

### Option 1: Download Pre-trained Checkpoints

Download trained model checkpoints from Google Drive:

**[📥 Download Model Checkpoints](https://drive.google.com/drive/folders/1Bcw_-Qk-suZIP2FD2NAZ3-0vzXdVUY-K?usp=drive_link)**

Place the downloaded files in `models/checkpoints/`:
```
models/
└── checkpoints/
    ├── resnet50_best.pth
    ├── efficientnet_b0_best.pth
    └── vit_best.pth
```

### Option 2: Train From Scratch

```bash
python scripts/train_classifiers.py --model all
```

Or train individual models:
```bash
python scripts/train_classifiers.py --model resnet50
python scripts/train_classifiers.py --model efficientnet_b0
python scripts/train_classifiers.py --model vit
```

## 💻 Usage

### Quick Start

```bash
# Run all experiments
python scripts/run_experiments.py --all

# Or run specific attacks
python scripts/run_experiments.py --attack classical
python scripts/run_experiments.py --attack diffusion
python scripts/run_experiments.py --attack p2p
```

### Classical Attacks

```bash
# FGSM attack
python scripts/run_classical_attacks.py --attack fgsm --epsilon 0.01

# PGD attack
python scripts/run_classical_attacks.py --attack pgd --epsilon 0.01 --steps 10

# C&W attack
python scripts/run_classical_attacks.py --attack cw --c 0.01
```

### Diffusion-Based Attacks

```bash
# Weather attacks with different conditions
python scripts/run_diffusion_attacks.py --weather fog --strength 0.65
python scripts/run_diffusion_attacks.py --weather rain --strength 0.65
python scripts/run_diffusion_attacks.py --weather snow --strength 0.65
```

### P2P Attacks

```bash
# P2P fog attack (best performing)
python scripts/run_p2p_attacks.py --weather fog --iterations 100

# P2P snow attack
python scripts/run_p2p_attacks.py --weather snow --iterations 50
```

### Evaluate Transferability

```bash
python scripts/evaluate_transferability.py --attack p2p --weather fog
```

### Configuration

Edit `configs/config.yaml` to customize:
- Model architectures
- Attack parameters
- Training hyperparameters
- Evaluation settings

## 📂 Project Structure

```
diffusion-adversarial-attacks/
├── configs/
│   └── config.yaml              # Configuration file
├── data/
│   └── GTSRB_dataset/           # Dataset (download separately)
├── models/
│   ├── __init__.py
│   ├── factory.py               # Model factory
│   └── checkpoints/             # Trained model weights
├── notebooks/
│   └── experiments.ipynb        # Jupyter notebook for experiments
├── results/
│   ├── figures/                 # Generated visualizations
│   └── logs/                    # Experiment logs
├── scripts/
│   ├── download_dataset.py      # Dataset download script
│   ├── train_classifiers.py     # Model training script
│   ├── run_classical_attacks.py # Classical attacks
│   ├── run_diffusion_attacks.py # Diffusion attacks
│   ├── run_p2p_attacks.py       # P2P attacks
│   ├── run_experiments.py       # Run all experiments
│   └── evaluate_transferability.py
├── src/
│   ├── __init__.py
│   ├── config.py                # Configuration management
│   ├── data_loader.py           # GTSRB data loading
│   ├── attacks/
│   │   ├── __init__.py
│   │   ├── classical.py         # FGSM, PGD, C&W
│   │   ├── diffusion.py         # Diffusion-based attacks
│   │   └── p2p.py               # Prompt-to-Prompt attacks
│   ├── metrics/
│   │   ├── __init__.py
│   │   └── evaluation.py        # ASR, LPIPS, SSIM
│   └── utils/
│       ├── __init__.py
│       └── visualization.py     # Plotting utilities
├── requirements.txt
├── setup.py
├── LICENSE
└── README.md
```

## 📊 Results

### Attack Success Rate by Model

| Attack | ResNet-50 | EfficientNet-B0 | ViT |
|--------|-----------|-----------------|-----|
| FGSM (ε=0.01) | 57.50% | 52.50% | 48.28% |
| PGD (ε=0.01) | 58.59% | 52.73% | 48.20% |
| C&W (c=0.01) | 56.72% | 49.06% | 45.16% |
| P2P Fog | **79.7%** | **84.4%** | **75.0%** |
| P2P Snow | 68.8% | 67.2% | 60.9% |

### Perceptual Quality Metrics

| Method | LPIPS ↓ | SSIM ↑ |
|--------|---------|--------|
| FGSM | 0.472 | 0.565 |
| PGD | 0.472 | 0.565 |
| C&W | **0.275** | **0.721** |
| P2P Fog | 0.420 | 0.695 |
| P2P Snow | 0.449 | 0.649 |

### Key Findings

1. **P2P Fog** achieves the highest ASR (79.69%) while maintaining good perceptual quality
2. **C&W** produces the most imperceptible perturbations but with lower ASR
3. **ViT** shows higher vulnerability to weather-based attacks compared to CNNs
4. Diffusion-based attacks demonstrate better **cross-model transferability**

## 🔧 Configuration

Key parameters in `configs/config.yaml`:

```yaml
# Training
training:
  epochs: 30
  batch_size: 64
  learning_rate: 0.001
  
# Classical Attacks
classical_attacks:
  epsilon_values: [0.005, 0.01]
  pgd_steps: 10
  cw_confidence: [0.01, 0.05]

# Diffusion Attacks
diffusion_attacks:
  model_id: "runwayml/stable-diffusion-v1-5"
  strength_values: [0.55, 0.65, 0.75]
  guidance_scale: 40.0
  
# P2P Attacks
p2p_attacks:
  iterations: 100
  learning_rate: 0.10
  attack_weight: 5.5
```

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@misc{das2024diffusion,
  author = {Das, Amitabh},
  title = {Diffusion-Based Adversarial Attacks on Traffic Sign Recognition},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/Amitabh1998/diffusion-adversarial-attacks}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [GTSRB Dataset](https://benchmark.ini.rub.de/gtsrb_dataset.html)
- [Stable Diffusion](https://github.com/CompVis/stable-diffusion)
- [torchattacks](https://github.com/Harry24k/adversarial-attacks-pytorch)
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity)

## 📧 Contact

Amitabh Das - [GitHub](https://github.com/Amitabh1998)

---

⭐ Star this repo if you find it useful!
