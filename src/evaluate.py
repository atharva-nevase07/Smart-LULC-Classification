"""Model evaluation, metrics export, and comparison chart generation."""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.config import (
    CLASSIFICATION_REPORT_PATH,
    CNN_CHECKPOINT_PATH,
    CNN_MODEL_DIR,
    DEVICE,
    EUROSAT_CLASSES,
    GRAPHS_DIR,
    METRICS_JSON_PATH,
    MOBILENET_CHECKPOINT_PATH,
    MOBILENET_MODEL_DIR,
    ensure_directories,
)
from src.models import CustomCNN, build_mobilenet_v2
from src.utils import load_json, save_json


def _evaluate_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    test_loader: DataLoader,
    class_names: List[str],
    device: torch.device = DEVICE,
) -> Optional[Dict[str, Any]]:
    if not checkpoint_path.exists():
        return None

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    acc = float(accuracy_score(all_labels, all_preds))
    prec = float(precision_score(all_labels, all_preds, average="weighted", zero_division=0))
    rec = float(recall_score(all_labels, all_preds, average="weighted", zero_division=0))
    f1 = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    report = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "epoch": ckpt.get("epoch"),
    }


def _plot_confusion_matrix(cm: np.ndarray, class_names: List[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_training_history(cnn_hist: Dict, mob_hist: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if cnn_hist:
        epochs = range(1, len(cnn_hist["train_acc"]) + 1)
        axes[0].plot(epochs, cnn_hist["train_acc"], label="CNN Train Acc")
        axes[0].plot(epochs, cnn_hist["val_acc"], label="CNN Val Acc", linestyle="--")
        axes[1].plot(epochs, cnn_hist["train_loss"], label="CNN Train Loss")
        axes[1].plot(epochs, cnn_hist["val_loss"], label="CNN Val Loss", linestyle="--")
    if mob_hist:
        epochs = range(1, len(mob_hist["train_acc"]) + 1)
        axes[0].plot(epochs, mob_hist["train_acc"], label="MobileNetV2 Train Acc")
        axes[0].plot(epochs, mob_hist["val_acc"], label="MobileNetV2 Val Acc", linestyle="--")
        axes[1].plot(epochs, mob_hist["train_loss"], label="MobileNetV2 Train Loss")
        axes[1].plot(epochs, mob_hist["val_loss"], label="MobileNetV2 Val Loss", linestyle="--")

    axes[0].set_title("Training & Validation Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Training & Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_model_comparison(metrics: Dict[str, Any], out_path: Path) -> None:
    models_present = [m for m in ["CustomCNN", "MobileNetV2"] if m in metrics]
    if not models_present:
        return

    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, m_name in enumerate(models_present):
        vals = [metrics[m_name][k] * 100 for k in metric_keys]
        offset = (idx - (len(models_present) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=m_name)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    ax.set_ylabel("Score (%)")
    ax.set_title("Model Performance Comparison (Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_all_models(
    test_loader: DataLoader,
    class_names: List[str] = EUROSAT_CLASSES,
    mobilenet_test_loader: Optional[DataLoader] = None,
) -> Dict[str, Any]:
    """Evaluate available checkpoints on the unseen test set and save metrics & graphs."""
    ensure_directories()
    metrics: Dict[str, Any] = {}
    reports: Dict[str, Any] = {}

    if CNN_CHECKPOINT_PATH.exists():
        cnn_model = CustomCNN(num_classes=len(class_names))
        res = _evaluate_checkpoint(cnn_model, CNN_CHECKPOINT_PATH, test_loader, class_names)
        if res:
            metrics["CustomCNN"] = {k: res[k] for k in ["accuracy", "precision", "recall", "f1_score", "epoch"]}
            metrics["CustomCNN"]["test_samples"] = len(test_loader.dataset)
            reports["CustomCNN"] = res["classification_report"]
            _plot_confusion_matrix(
                np.array(res["confusion_matrix"]),
                class_names,
                "Custom CNN - Confusion Matrix",
                GRAPHS_DIR / "confusion_matrix_cnn.png",
            )

    if MOBILENET_CHECKPOINT_PATH.exists():
        mnv2_loader = mobilenet_test_loader or test_loader
        mob_model, _ = build_mobilenet_v2(num_classes=len(class_names), pretrained=False, freeze_backbone=False)
        res = _evaluate_checkpoint(mob_model, MOBILENET_CHECKPOINT_PATH, mnv2_loader, class_names)
        if res:
            metrics["MobileNetV2"] = {k: res[k] for k in ["accuracy", "precision", "recall", "f1_score", "epoch"]}
            metrics["MobileNetV2"]["test_samples"] = len(mnv2_loader.dataset)
            reports["MobileNetV2"] = res["classification_report"]
            _plot_confusion_matrix(
                np.array(res["confusion_matrix"]),
                class_names,
                "MobileNetV2 - Confusion Matrix",
                GRAPHS_DIR / "confusion_matrix_mobilenetv2.png",
            )

    save_json(metrics, METRICS_JSON_PATH)
    save_json(reports, CLASSIFICATION_REPORT_PATH)

    cnn_hist = load_json(CNN_MODEL_DIR / "training_history.json")
    mob_hist = load_json(MOBILENET_MODEL_DIR / "training_history.json")
    if cnn_hist or mob_hist:
        _plot_training_history(cnn_hist, mob_hist, GRAPHS_DIR / "training_history.png")
    if metrics:
        _plot_model_comparison(metrics, GRAPHS_DIR / "model_comparison.png")

    return metrics
