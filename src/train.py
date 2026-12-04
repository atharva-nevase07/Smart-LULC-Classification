"""Training loop with early stopping, LR scheduling, and checkpointing."""

import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import DEVICE, EARLY_STOPPING_PATIENCE, EUROSAT_CLASSES
from src.utils import save_json


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer = None,
    device: torch.device = DEVICE,
):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = running_loss / max(total, 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    checkpoint_path: Path,
    model_name: str,
    patience: int = EARLY_STOPPING_PATIENCE,
    device: torch.device = DEVICE,
) -> Dict[str, List[float]]:
    """Train a model, save the best checkpoint based on validation accuracy, and return history."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    epochs_no_improve = 0

    print(f"[Train] Starting {model_name} on {device} for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, None, device)
        scheduler.step(val_acc)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_no_improve = 0
            torch.save(
                {
                    "model_name": model_name,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "model_state_dict": model.state_dict(),
                    "class_names": EUROSAT_CLASSES,
                    "history": history,
                },
                checkpoint_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[Train] Early stopping triggered at epoch {epoch}.")
                break

    history_path = checkpoint_path.parent / "training_history.json"
    save_json(history, history_path)
    print(f"[Train] {model_name} finished. Best Val Acc: {best_val_acc*100:.2f}% -> {checkpoint_path}")
    return history
