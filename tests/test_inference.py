"""Tests for inference pipeline and error handling."""

from pathlib import Path
import sys

import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.inference as inference_mod
from src.models import CustomCNN


def test_predict_image_missing_checkpoint(tmp_path, monkeypatch):
    missing_ckpt = tmp_path / "missing.pth"
    monkeypatch.setattr(inference_mod, "CNN_CHECKPOINT_PATH", missing_ckpt)

    img = Image.new("RGB", (64, 64), color=(10, 120, 40))
    with pytest.raises(FileNotFoundError):
        inference_mod.predict_image(img, model_name="CustomCNN")


def test_predict_image_corrupt_checkpoint(tmp_path, monkeypatch):
    bad_ckpt = tmp_path / "corrupt.pth"
    bad_ckpt.write_bytes(b"corrupted-checkpoint-bytes")
    monkeypatch.setattr(inference_mod, "CNN_CHECKPOINT_PATH", bad_ckpt)

    img = Image.new("RGB", (64, 64), color=(10, 120, 40))
    with pytest.raises(RuntimeError):
        inference_mod.predict_image(img, model_name="CustomCNN")


def test_predict_image_valid_checkpoint(tmp_path, monkeypatch):
    ckpt_path = tmp_path / "best_cnn.pth"
    model = CustomCNN(num_classes=10)
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1, "val_acc": 0.5}, ckpt_path)
    monkeypatch.setattr(inference_mod, "CNN_CHECKPOINT_PATH", ckpt_path)

    img = Image.new("RGB", (64, 64), color=(50, 150, 80))
    res = inference_mod.predict_image(img, model_name="CustomCNN")
    assert res["status"] == "Success"
    assert len(res["top3"]) == 3
    assert 0.0 <= res["confidence"] <= 100.0
