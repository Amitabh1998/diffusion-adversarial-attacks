"""
Custom data loader for GTSRB dataset.
Handles the specific folder structure of GTSRB with training and test splits.
"""

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image
import pandas as pd
import os
import glob
import logging

from src.config import (
    NUM_CLASSES, IMAGE_SIZE, MEAN, STD, VAL_SPLIT,
    BATCH_SIZE, NUM_WORKERS, PIN_MEMORY, RANDOM_SEED,
    DATA_DIR
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GTSRBDataset(Dataset):
    """Custom PyTorch Dataset for GTSRB with official folder structure."""

    def __init__(self, root_dir, split='train', transform=None):
        """
        Initialize GTSRBDataset.

        Args:
            root_dir (str): Path to dataset directory
            split (str): 'train' or 'test'
            transform (callable, optional): Transform to apply to images
        """
        if split not in ['train', 'test']:
            raise ValueError(f"split must be 'train' or 'test', got {split}")

        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.images = []
        self.labels = []

        if split == 'train':
            self._load_train_data()
        else:
            self._load_test_data()

    def _load_train_data(self):
        """Load training data from GTSRB_final_training_images/"""
        train_dir = os.path.join(self.root_dir, 'GTSRB_final_training_images')

        if not os.path.exists(train_dir):
            raise FileNotFoundError(f"Training directory not found: {train_dir}")

        for class_id in range(NUM_CLASSES):
            class_folder = os.path.join(train_dir, f'{class_id:05d}')

            if not os.path.exists(class_folder):
                continue

            image_files = glob.glob(os.path.join(class_folder, '*.ppm'))

            for img_path in image_files:
                self.images.append(img_path)
                self.labels.append(class_id)

        logger.info(f"Loaded {len(self.images)} training images from {NUM_CLASSES} classes")

    def _load_test_data(self):
        """Load test data using GT-final_test.csv"""
        test_dir = os.path.join(self.root_dir, 'GTSRB_final_test_images', 'GTSRB')
        csv_path = os.path.join(self.root_dir, 'GTSRB_Final_Test_GT', 'GT-final_test.csv')

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Test CSV not found: {csv_path}")

        # Read CSV with semicolon delimiter
        df = pd.read_csv(csv_path, sep=';')

        for _, row in df.iterrows():
            img_path = os.path.join(test_dir, row['Filename'])
            if os.path.exists(img_path):
                self.images.append(img_path)
                self.labels.append(row['ClassId'])

        logger.info(f"Loaded {len(self.images)} test images")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # Load and convert image
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms(split='train'):
    """Get transforms for training or evaluation."""
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD)
        ])


def get_dataloaders(root_dir=None, batch_size=BATCH_SIZE):
    """
    Create train, validation, and test dataloaders.

    Args:
        root_dir (str): Path to dataset directory
        batch_size (int): Batch size for dataloaders

    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    if root_dir is None:
        root_dir = str(DATA_DIR)

    # Create datasets
    train_dataset = GTSRBDataset(root_dir, split='train', transform=get_transforms('train'))
    test_dataset = GTSRBDataset(root_dir, split='test', transform=get_transforms('test'))

    # Split training into train and validation
    train_size = int((1 - VAL_SPLIT) * len(train_dataset))
    val_size = len(train_dataset) - train_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_subset, val_subset = random_split(
        train_dataset, [train_size, val_size], generator=generator
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test data loading
    train_loader, val_loader, test_loader = get_dataloaders()
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Test batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
