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
from src.preprocessing import preprocess_pil_image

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


def predict_image(
    image: Image.Image,
    model_name: str,
    device: torch.device = DEVICE,
) -> Dict[str, Any]:
    """Run actual model inference on a PIL image and return top-3 predictions."""
    model, class_names = load_trained_model(model_name, device=device)
    tensor = preprocess_pil_image(image).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu()

    top_probs, top_idxs = torch.topk(probs, k=min(3, len(class_names)))
    top3 = [
        {"class": class_names[int(idx)], "confidence": round(float(prob) * 100.0, 2)}
        for prob, idx in zip(top_probs, top_idxs)
    ]

    return {
        "model": model_name,
        "predicted_class": top3[0]["class"],
        "confidence": top3[0]["confidence"],
        "top3": top3,
        "status": "Success",
    }
