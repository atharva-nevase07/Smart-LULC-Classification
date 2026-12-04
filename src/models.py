"""Deep Learning model architectures: Custom CNN and MobileNetV2."""

from typing import Tuple
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights

from src.config import NUM_CLASSES


class CustomCNN(nn.Module):
    """Custom Convolutional Neural Network for 10-class EuroSAT classification."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax confidence scores for inference."""
        return torch.softmax(self.forward(x), dim=1)


def build_mobilenet_v2(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> Tuple[nn.Module, bool]:
    """
    Build MobileNetV2 with a 10-class classification head.
    Returns (model, weights_loaded). Falls back gracefully if ImageNet weights cannot be downloaded.
    """
    weights_loaded = False
    if pretrained:
        try:
            model = models.mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
            weights_loaded = True
        except Exception as exc:
            print(f"[Model] Warning: Could not load pretrained ImageNet weights ({exc}). Using random init.")
            model = models.mobilenet_v2(weights=None)
    else:
        model = models.mobilenet_v2(weights=None)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model, weights_loaded


def unfreeze_mobilenet_top_layers(model: nn.Module, num_blocks: int = 4) -> None:
    """Unfreeze the last `num_blocks` inverted residual blocks of MobileNetV2 for fine-tuning."""
    total_blocks = len(model.features)
    for idx, layer in enumerate(model.features):
        if idx >= total_blocks - num_blocks:
            for param in layer.parameters():
                param.requires_grad = True


def create_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = True,
):
    """Factory function to create Custom CNN or MobileNetV2."""
    key = model_name.strip().lower()
    if key in {"cnn", "custom_cnn", "custom cnn"}:
        return CustomCNN(num_classes=num_classes), {"model_name": "cnn", "pretrained_loaded": False}
    if key in {"mobilenet", "mobilenetv2", "mobilenet_v2"}:
        model, weights_loaded = build_mobilenet_v2(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
        return model, {"model_name": "mobilenetv2", "pretrained_loaded": weights_loaded}
    raise ValueError(f"Unsupported model name: {model_name}")


build_mobilenetv2 = build_mobilenet_v2


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def create_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    freeze_backbone: bool = True,
):
    """Factory function to create Custom CNN or MobileNetV2."""
    key = model_name.strip().lower()
    if key in {"cnn", "custom_cnn", "custom cnn"}:
        return CustomCNN(num_classes=num_classes), {"model_name": "cnn", "pretrained_loaded": False}
    if key in {"mobilenet", "mobilenetv2", "mobilenet_v2"}:
        model, weights_loaded = build_mobilenet_v2(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
        return model, {"model_name": "mobilenetv2", "pretrained_loaded": weights_loaded}
    raise ValueError(f"Unsupported model name: {model_name}")


def build_mobilenetv2(
    num_classes: int = 10,
    pretrained: bool = True,
    freeze_backbone: bool = True,
):
    """Alias for build_mobilenet_v2."""
    return build_mobilenet_v2(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
    )


def create_model(
    model_name: str,
    num_classes: int = 10,
    pretrained: bool = True,
    freeze_backbone: bool = True,
):
    """Factory function to create CustomCNN or MobileNetV2."""
    key = model_name.strip().lower()
    if key in {"cnn", "custom_cnn", "custom cnn"}:
        return CustomCNN(num_classes=num_classes), {"model_name": "cnn", "pretrained_loaded": False}
    if key in {"mobilenet", "mobilenetv2", "mobilenet_v2"}:
        model, loaded = build_mobilenet_v2(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
        return model, {"model_name": "mobilenetv2", "pretrained_loaded": loaded}
    raise ValueError(f"Unsupported model name: {model_name}")


def count_parameters(model: nn.Module) -> dict:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
