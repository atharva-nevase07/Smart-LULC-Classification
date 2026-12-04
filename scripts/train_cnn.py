"""CLI script to train the Custom CNN model on EuroSAT RGB."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CNN_CHECKPOINT_PATH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS_CNN,
    NUM_CLASSES,
    RANDOM_SEED,
)
from src.dataset import create_dataloaders
from src.models import CustomCNN
from src.train import train_model
from src.utils import ensure_directories, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Custom CNN on EuroSAT RGB.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS_CNN, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a fast smoke test on a small subset.")
    args = parser.parse_args()

    ensure_directories()
    set_seed(RANDOM_SEED)

    max_per_class = 25 if args.smoke_test else None
    train_loader, val_loader, _, _ = create_dataloaders(
        batch_size=args.batch_size,
        max_per_class=max_per_class,
    )
    model = CustomCNN(num_classes=NUM_CLASSES)
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        checkpoint_path=CNN_CHECKPOINT_PATH,
        model_name="CustomCNN",
    )
    best_val = max(history["val_acc"]) * 100.0 if history["val_acc"] else 0.0
    print(f"\n[CNN] Training complete. Best Val Accuracy: {best_val:.2f}%")


if __name__ == "__main__":
    main()
