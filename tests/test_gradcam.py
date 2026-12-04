"""Tests for MobileNetV2 Grad-CAM generation."""

from pathlib import Path
import sys

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.gradcam as gradcam_mod
import src.inference as inference_mod
from src.config import IMAGE_SIZE
from src.models import build_mobilenet_v2


def test_gradcam_generates_valid_heatmap_and_overlay(tmp_path, monkeypatch):
    ckpt_path = tmp_path / "best_mobilenetv2.pth"
    model, _ = build_mobilenet_v2(num_classes=10, pretrained=False, freeze_backbone=False)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "val_acc": 0.5}, ckpt_path)
    monkeypatch.setattr(inference_mod, "MOBILENET_CHECKPOINT_PATH", ckpt_path)

    img = Image.new("RGB", (64, 64), color=(30, 90, 160))
    res = gradcam_mod.generate_gradcam_visuals(img)

    assert res["original"].size == (IMAGE_SIZE, IMAGE_SIZE)
    assert res["heatmap"].size == (IMAGE_SIZE, IMAGE_SIZE)
    assert res["overlay"].size == (IMAGE_SIZE, IMAGE_SIZE)
    assert 0.0 <= res["confidence"] <= 100.0
    assert res["predicted_class"] is not None
