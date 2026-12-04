"""Model loading and image classification inference."""

from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, UnidentifiedImageError
import torch
import torch.nn.functional as F

from src.config import (
    CNN_CHECKPOINT_PATH,
    DEVICE,
    EUROSAT_CLASSES,
    MOBILENET_CHECKPOINT_PATH,
)
from src.models import CustomCNN, build_mobilenet_v2
from src.preprocessing import (
    center_crop_to_square,
    preprocess_pil_image,
    split_into_quadrants,
    to_rgb,
)

CONFIDENCE_THRESHOLD = 60.0
TTA_CONSISTENCY_THRESHOLD = 0.67

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_available_models() -> List[str]:
    """Return list of model names that have saved checkpoints."""
    available = []
    if CNN_CHECKPOINT_PATH.exists():
        available.append("CustomCNN")
    if MOBILENET_CHECKPOINT_PATH.exists():
        available.append("MobileNetV2")
    return available


def load_trained_model(model_name: str, device: torch.device = DEVICE) -> Tuple[torch.nn.Module, List[str]]:
    """Load a trained model checkpoint safely."""
    if model_name == "CustomCNN":
        ckpt_path = CNN_CHECKPOINT_PATH
        if not ckpt_path.exists():
            raise FileNotFoundError("CustomCNN checkpoint not found. Please train CustomCNN first.")
        model = CustomCNN(num_classes=len(EUROSAT_CLASSES))
    elif model_name == "MobileNetV2":
        ckpt_path = MOBILENET_CHECKPOINT_PATH
        if not ckpt_path.exists():
            raise FileNotFoundError("MobileNetV2 checkpoint not found. Please train MobileNetV2 first.")
        model, _ = build_mobilenet_v2(num_classes=len(EUROSAT_CLASSES), pretrained=False, freeze_backbone=False)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
    except Exception as exc:
        raise RuntimeError(f"Failed to load checkpoint {ckpt_path} (file may be corrupt): {exc}") from exc

    model = model.to(device)
    model.eval()
    class_names = ckpt.get("class_names", EUROSAT_CLASSES)
    return model, class_names


def validate_and_open_image(file_obj_or_path) -> Image.Image:
    """Validate and open an uploaded image file or path as RGB."""
    if file_obj_or_path is None:
        raise ValueError("No image provided.")
    if isinstance(file_obj_or_path, (str, Path)):
        p = Path(file_obj_or_path)
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file format '{p.suffix}'. Use JPG, JPEG, or PNG.")
    try:
        img = Image.open(file_obj_or_path)
        img.verify()
        # Re-open after verify()
        if hasattr(file_obj_or_path, "seek"):
            file_obj_or_path.seek(0)
        img = Image.open(file_obj_or_path).convert("RGB")
        return img
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def _probs_to_top3(probs: torch.Tensor, class_names: List[str]) -> List[Dict[str, Any]]:
    top_probs, top_idxs = torch.topk(probs, k=min(3, len(class_names)))
    return [
        {"class": class_names[int(idx)], "confidence": round(float(prob) * 100.0, 2)}
        for prob, idx in zip(top_probs, top_idxs)
    ]


def _predict_tta(model: torch.nn.Module, image: Image.Image, device: torch.device):
    """Average class probabilities across identity and flip views; return agreement too."""
    views = (
        image,
        image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        image.transpose(Image.Transpose.FLIP_TOP_BOTTOM),
    )
    probabilities = []
    for view in views:
        tensor = preprocess_pil_image(view).to(device)
        probabilities.append(F.softmax(model(tensor), dim=1).squeeze(0))
    stacked = torch.stack(probabilities)
    agreement = float((stacked.argmax(dim=1) == stacked.mean(dim=0).argmax()).float().mean().item())
    return stacked.mean(dim=0), agreement


def predict_image(
    image: Image.Image,
    model_name: str,
    device: torch.device = DEVICE,
    high_res_map_mode: bool = False,
) -> Dict[str, Any]:
    """
    Run model inference on a PIL image and return top-3 predictions.

    Default mode uses a single preprocessed image (ideal for local EuroSAT samples).
    When high_res_map_mode is True, the square center-crop is split into 4 quadrants,
    each is classified independently, and softmax probabilities are averaged to better
    handle mixed land cover in wide Google Maps screenshots.
    """
    model, class_names = load_trained_model(model_name, device=device)

    agreements = []
    patch_agreement = 1.0
    with torch.no_grad():
        if high_res_map_mode:
            cropped = center_crop_to_square(to_rgb(image))
            patches = split_into_quadrants(cropped)
            patch_probs = []
            for patch in patches:
                probs_for_patch, agreement = _predict_tta(model, patch, device)
                patch_probs.append(probs_for_patch)
                agreements.append(agreement)
            # A single averaged score can hide a map made of several different
            # land-cover types. Track whether the four areas agree as well.
            patch_labels = [int(p.argmax().item()) for p in patch_probs]
            patch_agreement = max(patch_labels.count(label) for label in set(patch_labels)) / len(patch_labels)
            probs = torch.stack(patch_probs, dim=0).mean(dim=0).cpu()
        else:
            probs, agreement = _predict_tta(model, to_rgb(image), device)
            agreements.append(agreement)
            probs = probs.cpu()

    top3 = _probs_to_top3(probs, class_names)

    consistency = round(100.0 * sum(agreements) / max(len(agreements), 1), 2)
    uncertain = (
        top3[0]["confidence"] < CONFIDENCE_THRESHOLD
        or consistency < TTA_CONSISTENCY_THRESHOLD * 100
        or (high_res_map_mode and patch_agreement < 0.75)
        # CustomCNN is a weak baseline in this project (57.3% test accuracy).
        # Do not present its confident guesses as reliable results.
        or model_name == "CustomCNN"
    )
    return {
        "model": model_name,
        "predicted_class": top3[0]["class"],
        "confidence": top3[0]["confidence"],
        "top3": top3,
        "status": "Success",
        "high_res_map_mode": high_res_map_mode,
        "uncertain": uncertain,
        "tta_consistency": consistency,
        "patch_agreement": round(patch_agreement * 100.0, 2),
        "display_class": "Mixed / Uncertain Land Cover" if uncertain else top3[0]["class"],
    }
