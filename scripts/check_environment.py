"""Check Python environment, dependencies, RAM, and GPU/CUDA availability."""

import importlib
import os
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def check_environment() -> bool:
    """Inspect system and Python dependencies and print a diagnostic report."""
    print("=" * 60)
    print("SMART LULC - Environment Diagnostic")
    print("=" * 60)
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"CPU Cores: {os.cpu_count()}")

    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        avail_gb = psutil.virtual_memory().available / (1024 ** 3)
        print(f"Total RAM: {ram_gb:.2f} GB (Available: {avail_gb:.2f} GB)")
    except ImportError:
        print("Total RAM: psutil not installed")

    required_packages = [
        "torch",
        "torchvision",
        "streamlit",
        "numpy",
        "pandas",
        "PIL",
        "sklearn",
        "matplotlib",
        "plotly",
        "tqdm",
        "requests",
        "pytest",
    ]

    all_ok = True
    print("\nDependency Check:")
    for pkg in required_packages:
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg:<14} {version}")
        except ImportError as exc:
            print(f"  [MISSING] {pkg:<14} ({exc})")
            all_ok = False

    try:
        import torch

        print("\nHardware Acceleration:")
        print(f"  CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU Device: {torch.cuda.get_device_name(0)}")
        else:
            print("  Running in CPU mode.")
    except ImportError:
        pass

    print("=" * 60)
    return all_ok


if __name__ == "__main__":
    success = check_environment()
    sys.exit(0 if success else 1)
