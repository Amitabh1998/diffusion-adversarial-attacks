"""
Configuration management for adversarial traffic sign recognition project.
"""

import random
import numpy as np
import torch
import os
from pathlib import Path
import yaml


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Load default configuration
CONFIG = load_config()

# Set seed
RANDOM_SEED = CONFIG.get("seed", 42)
set_seed(RANDOM_SEED)

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / CONFIG["paths"]["data_dir"]
CHECKPOINTS_DIR = PROJECT_ROOT / CONFIG["paths"]["checkpoints_dir"]
RESULTS_DIR = PROJECT_ROOT / CONFIG["paths"]["results_dir"]
FIGURES_DIR = PROJECT_ROOT / CONFIG["paths"]["figures_dir"]
LOGS_DIR = PROJECT_ROOT / CONFIG["paths"]["logs_dir"]

# Create directories
for directory in [DATA_DIR, CHECKPOINTS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset paths
GTSRB_TRAIN_DIR = DATA_DIR / "GTSRB_final_training_images"
GTSRB_TEST_DIR = DATA_DIR / "GTSRB_final_test_images"
GTSRB_TEST_CSV = DATA_DIR / "GTSRB_Final_Test_GT" / "GT-final_test.csv"

# Device settings
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = min(8, max(0, os.cpu_count() - 1)) if os.cpu_count() else 0
PIN_MEMORY = torch.cuda.is_available()

# Dataset settings
dataset_config = CONFIG["dataset"]
NUM_CLASSES = dataset_config["num_classes"]
IMAGE_SIZE = dataset_config["image_size"]
VAL_SPLIT = dataset_config["val_split"]
MEAN = dataset_config["mean"]
STD = dataset_config["std"]

# Training settings
training_config = CONFIG["training"]
BATCH_SIZE = training_config["batch_size"]
LEARNING_RATE = training_config["learning_rate"]
WEIGHT_DECAY = training_config["weight_decay"]
NUM_EPOCHS = training_config["epochs"]
EARLY_STOPPING = training_config["early_stopping"]
EARLY_STOPPING_PATIENCE = training_config["early_stopping_patience"]

# Models
MODELS_TO_TRAIN = CONFIG["models"]

# Classical attack settings
classical_config = CONFIG["classical_attacks"]
EPSILON_VALUES = classical_config["fgsm"]["epsilon_values"]
PGD_ALPHA = classical_config["pgd"]["alpha"]
PGD_STEPS = classical_config["pgd"]["steps"]
CW_C_VALUES = classical_config["cw"]["c_values"]
CW_KAPPA = classical_config["cw"]["kappa"]
CW_STEPS = classical_config["cw"]["steps"]
CW_LR = classical_config["cw"]["learning_rate"]

# Diffusion attack settings
diffusion_config = CONFIG["diffusion_attacks"]
DIFFUSION_MODEL_ID = diffusion_config["model_id"]
DIFFUSION_INFERENCE_STEPS = diffusion_config["inference_steps"]
DIFFUSION_STRENGTH_VALUES = diffusion_config["strength_values"]
DIFFUSION_GUIDANCE_SCALE = diffusion_config["guidance_scale_constant"]

# P2P attack settings
p2p_config = CONFIG["p2p_attacks"]
P2P_ITERATIONS = p2p_config["iterations"]
P2P_LEARNING_RATE = p2p_config["learning_rate"]
P2P_MSE_WEIGHT = p2p_config["mse_weight"]
P2P_ATTACK_WEIGHT = p2p_config["attack_weight"]
