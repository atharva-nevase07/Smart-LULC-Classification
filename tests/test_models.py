"""Tests for Custom CNN and MobileNetV2 model architectures."""

from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import CustomCNN, build_mobilenetv2, count_parameters


def test_custom_cnn_forward_and_probabilities():
    model = CustomCNN(num_classes=10)
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    probs = model.predict_proba(x)
    assert logits.shape == (2, 10)
    assert probs.shape == (2, 10)
    assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)


def test_mobilenetv2_forward_and_freezing():
    model, _ = build_mobilenetv2(num_classes=10, pretrained=False, freeze_backbone=True)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 10)
    params = count_parameters(model)
    assert params["trainable"] < params["total"]
