#!/usr/bin/env python3
"""
Train baseline classifiers on GTSRB dataset.

Usage:
    python scripts/train_classifiers.py --model all
    python scripts/train_classifiers.py --model resnet50
    python scripts/train_classifiers.py --model efficientnet_b0
    python scripts/train_classifiers.py --model vit
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

from models.factory import get_model
from src.data_loader import get_dataloaders
from src.config import (
    DEVICE, LEARNING_RATE, WEIGHT_DECAY, NUM_EPOCHS,
    CHECKPOINTS_DIR, EARLY_STOPPING, EARLY_STOPPING_PATIENCE,
    MODELS_TO_TRAIN
)


class ModelTrainer:
    """Trainer class with logging and checkpointing."""

    def __init__(self, model, model_name, device=DEVICE):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=NUM_EPOCHS,
            eta_min=1e-6
        )
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }

    def train_epoch(self, train_loader):
        """Train for one epoch."""
        self.model.train()
        running_loss, correct, total = 0.0, 0, 0

        pbar = tqdm(train_loader, desc='Training', leave=False)
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Handle ViT output
            if hasattr(outputs, 'logits'):
                outputs = outputs.logits
            
            loss = self.criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': f'{running_loss / (pbar.n + 1):.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

        return running_loss / len(train_loader), 100. * correct / total

    @torch.no_grad()
    def evaluate(self, data_loader):
        """Evaluate on validation/test set."""
        self.model.eval()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in data_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            outputs = self.model(images)
            if hasattr(outputs, 'logits'):
                outputs = outputs.logits
            
            loss = self.criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        return running_loss / len(data_loader), 100. * correct / total

    def train(self, train_loader, val_loader, num_epochs=NUM_EPOCHS):
        """Full training loop."""
        print(f"\n{'='*60}")
        print(f"Training {self.model_name}")
        print(f"{'='*60}")
        print(f"Device: {self.device}")
        print(f"Epochs: {num_epochs}")
        print(f"Learning rate: {LEARNING_RATE}")
        print(f"Early stopping: {EARLY_STOPPING} (patience: {EARLY_STOPPING_PATIENCE})")

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)

            # Validate
            val_loss, val_acc = self.evaluate(val_loader)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # Update scheduler
            self.scheduler.step()

            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch + 1
                self.patience_counter = 0
                self.save_checkpoint()
                print(f"  ✅ New best model saved! (Val Acc: {val_acc:.2f}%)")
            else:
                self.patience_counter += 1

            # Early stopping
            if EARLY_STOPPING and self.patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\n⚠️ Early stopping at epoch {epoch + 1}")
                break

        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Best Val Acc: {self.best_val_acc:.2f}% (Epoch {self.best_epoch})")
        print(f"{'='*60}")

        return self.history

    def save_checkpoint(self):
        """Save model checkpoint."""
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        path = CHECKPOINTS_DIR / f'{self.model_name}_best.pth'
        torch.save(self.model.state_dict(), path)


def train_model(model_name, train_loader, val_loader, test_loader):
    """Train a single model."""
    print(f"\n{'#'*60}")
    print(f"# Training: {model_name}")
    print(f"{'#'*60}")

    # Create model
    model = get_model(model_name, pretrained=True, device=DEVICE)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {num_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Train
    trainer = ModelTrainer(model, model_name, DEVICE)
    history = trainer.train(train_loader, val_loader)

    # Test evaluation
    print("\nEvaluating on test set...")
    model.load_state_dict(torch.load(CHECKPOINTS_DIR / f'{model_name}_best.pth'))
    test_loss, test_acc = trainer.evaluate(test_loader)
    print(f"Test Accuracy: {test_acc:.2f}%")

    return {
        'model_name': model_name,
        'best_val_acc': trainer.best_val_acc,
        'test_acc': test_acc,
        'history': history
    }


def main():
    parser = argparse.ArgumentParser(description='Train classifiers on GTSRB')
    parser.add_argument('--model', type=str, default='all',
                       choices=['all', 'resnet50', 'efficientnet_b0', 'vit'],
                       help='Model to train (default: all)')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS,
                       help=f'Number of epochs (default: {NUM_EPOCHS})')
    args = parser.parse_args()

    # Load data
    print("Loading GTSRB dataset...")
    train_loader, val_loader, test_loader = get_dataloaders()
    print(f"Train: {len(train_loader.dataset)} samples")
    print(f"Val: {len(val_loader.dataset)} samples")
    print(f"Test: {len(test_loader.dataset)} samples")

    # Determine which models to train
    if args.model == 'all':
        models_to_train = MODELS_TO_TRAIN
    else:
        models_to_train = [args.model]

    # Train models
    results = []
    for model_name in models_to_train:
        result = train_model(model_name, train_loader, val_loader, test_loader)
        results.append(result)

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    for r in results:
        print(f"{r['model_name']:20s} | Val: {r['best_val_acc']:.2f}% | Test: {r['test_acc']:.2f}%")
    
    print(f"\nCheckpoints saved to: {CHECKPOINTS_DIR}")


if __name__ == "__main__":
    main()
