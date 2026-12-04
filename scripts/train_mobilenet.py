"""CLI script to train MobileNetV2 with Transfer Learning on EuroSAT RGB."""

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_BATCH_SIZE,
    MOBILENET_CHECKPOINT_PATH,
    MOBILENET_FINETUNE_EPOCHS,
    MOBILENET_HEAD_EPOCHS,
    NUM_CLASSES,
    RANDOM_SEED,
)
from src.dataset import create_dataloaders
from src.models import build_mobilenet_v2, unfreeze_mobilenet_top_layers
from src.train import train_model
from src.utils import ensure_directories, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 on EuroSAT RGB.")
    parser.add_argument("--head-epochs", type=int, default=MOBILENET_HEAD_EPOCHS, help="Epochs for frozen-backbone head training.")
    parser.add_argument("--finetune-epochs", type=int, default=MOBILENET_FINETUNE_EPOCHS, help="Epochs for fine-tuning top layers.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size.")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="Learning rate for classification head.")
    parser.add_argument("--finetune-lr", type=float, default=1e-4, help="Learning rate for fine-tuning.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a fast smoke test on a small subset.")
    args = parser.parse_args()

    ensure_directories()
    set_seed(RANDOM_SEED)

    max_per_class = 25 if args.smoke_test else None
    train_loader, val_loader, _, _ = create_dataloaders(
        batch_size=args.batch_size,
        max_per_class=max_per_class,
    )

    model, weights_loaded = build_mobilenet_v2(
        num_classes=NUM_CLASSES,
        pretrained=True,
        freeze_backbone=True,
    )
    print(f"[MobileNetV2] Pretrained ImageNet weights loaded: {weights_loaded}")

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.head_epochs,
        lr=args.head_lr,
        checkpoint_path=MOBILENET_CHECKPOINT_PATH,
        model_name="MobileNetV2 (Head)",
    )

    if args.finetune_epochs > 0:
        if MOBILENET_CHECKPOINT_PATH.exists():
            ckpt = torch.load(MOBILENET_CHECKPOINT_PATH, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"])
        unfreeze_mobilenet_top_layers(model, num_blocks=4)
        ft_history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.finetune_epochs,
            lr=args.finetune_lr,
            checkpoint_path=MOBILENET_CHECKPOINT_PATH,
            model_name="MobileNetV2 (Fine-Tune)",
        )
        best_val = max(ft_history["val_acc"]) * 100.0 if ft_history["val_acc"] else 0.0
    else:
        best_val = max(history["val_acc"]) * 100.0 if history["val_acc"] else 0.0

    print(f"\n[MobileNetV2] Training complete. Best Val Accuracy: {best_val:.2f}%")


if __name__ == "__main__":
    main()
