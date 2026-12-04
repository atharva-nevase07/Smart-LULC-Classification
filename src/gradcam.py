"""Gradient-weighted Class Activation Mapping (Grad-CAM) for MobileNetV2."""

from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.config import DEVICE, IMAGE_SIZE
from src.inference import load_trained_model
from src.preprocessing import preprocess_pil_image


class MobileNetGradCAM:
    """Computes genuine Grad-CAM heatmaps from the last convolutional layer of MobileNetV2."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.model.eval()
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        target_layer = self.model.features[-1]
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> Dict[str, Any]:
        self.model.zero_grad()
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

        if class_idx is None:
            class_idx = int(probs.argmax().item())

        score = logits[0, class_idx]
        score.backward()

        # Global average pooling of gradients -> channel weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return {
            "heatmap": cam,
            "class_idx": class_idx,
            "confidence": round(float(probs[class_idx].item()) * 100.0, 2),
        }


def generate_gradcam_visuals(image: Image.Image, device: torch.device = DEVICE) -> Dict[str, Any]:
    """
    Generate original, Grad-CAM heatmap, and overlay PIL images for an uploaded satellite image
    using the trained MobileNetV2 model.
    """
    model, class_names = load_trained_model("MobileNetV2", device=device)
    rgb_img = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    tensor = preprocess_pil_image(rgb_img).to(device)

    gradcam = MobileNetGradCAM(model)
    try:
        res = gradcam.generate(tensor)
    finally:
        gradcam.remove_hooks()

    cam = res["heatmap"]
    colormap = matplotlib.colormaps["jet"]
    heatmap_rgba = colormap(cam)
    heatmap_rgb = (heatmap_rgba[:, :, :3] * 255).astype(np.uint8)
    heatmap_pil = Image.fromarray(heatmap_rgb)

    orig_np = np.array(rgb_img).astype(np.float32)
    overlay_np = (0.55 * orig_np + 0.45 * heatmap_rgb.astype(np.float32)).clip(0, 255).astype(np.uint8)
    overlay_pil = Image.fromarray(overlay_np)

    return {
        "original": rgb_img,
        "heatmap": heatmap_pil,
        "overlay": overlay_pil,
        "predicted_class": class_names[res["class_idx"]],
        "confidence": res["confidence"],
    }
