"""Shared utility helpers for SMART LULC."""

import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from src.config import ensure_directories


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_hardware_summary() -> Dict[str, Any]:
    """Return hardware execution summary."""
    info = get_device_info()
    info["device_name"] = info["gpu_name"]
    return info


def set_seed(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device_info() -> Dict[str, Any]:
    """Return hardware execution details without assuming CUDA is installed."""
    cuda_ok = torch.cuda.is_available()
    return {
        "device": "cuda" if cuda_ok else "cpu",
        "cuda_available": cuda_ok,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else "None (CPU Mode)",
        "torch_version": torch.__version__,
    }


def save_json(data: Dict[str, Any], path: Path) -> None:
    """Save dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path) -> Dict[str, Any]:
    """Load JSON file if it exists, otherwise return empty dict."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
