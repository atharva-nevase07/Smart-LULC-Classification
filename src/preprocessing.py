"""Preprocessing pipelines for training, evaluation, and inference."""

from PIL import Image
import torch
from torchvision import transforms

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Data augmentation and normalization for training."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Deterministic preprocessing for validation, testing, and inference."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def preprocess_pil_image(image: Image.Image, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Convert a PIL image to RGB and apply eval transforms, returning a (1, C, H, W) tensor."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    tensor = get_eval_transforms(image_size)(image)
    return tensor.unsqueeze(0)
