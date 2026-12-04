"""Preprocessing pipelines for training, evaluation, and inference."""

from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Train-time variation for crop scale, orientation, and satellite color conditions."""
    return transforms.Compose([
        transforms.RandomResizedCrop(
            image_size,
            scale=(0.85, 1.0),
            ratio=(0.95, 1.05),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomApply(
            [transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12, hue=0.02)],
            p=0.5,
        ),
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


def to_rgb(image: Image.Image) -> Image.Image:
    """Ensure the image is in RGB mode."""
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def center_crop_to_square(image: Image.Image) -> Image.Image:
    """Square center-crop so wide map screenshots are not stretched."""
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def resize_with_area(image: Image.Image, size: int) -> Image.Image:
    """Downscale with OpenCV INTER_AREA to better match satellite resolution."""
    arr = np.asarray(image)
    resized = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
    return Image.fromarray(resized)


def split_into_quadrants(image: Image.Image) -> List[Image.Image]:
    """Split a (preferably square) image into 2x2 quadrant patches."""
    width, height = image.size
    mid_x, mid_y = width // 2, height // 2
    return [
        image.crop((0, 0, mid_x, mid_y)),
        image.crop((mid_x, 0, width, mid_y)),
        image.crop((0, mid_y, mid_x, height)),
        image.crop((mid_x, mid_y, width, height)),
    ]


def prepare_map_image(
    image: Image.Image,
    image_size: int = IMAGE_SIZE,
) -> Tuple[Image.Image, Image.Image]:
    """
    Convert to RGB, square center-crop, then INTER_AREA-downscale to model size.

    Returns (cropped_rgb_square, model_ready_rgb) where model_ready is image_size x image_size.
    """
    rgb = to_rgb(image)
    cropped = center_crop_to_square(rgb)
    model_ready = resize_with_area(cropped, image_size)
    return cropped, model_ready


def preprocess_pil_image(image: Image.Image, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """
    Convert a PIL image for inference: RGB → square center-crop → INTER_AREA
    downscale to EuroSAT/model resolution → normalize as (1, C, H, W).
    """
    _, model_ready = prepare_map_image(image, image_size=image_size)
    tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])(model_ready)
    return tensor.unsqueeze(0)
