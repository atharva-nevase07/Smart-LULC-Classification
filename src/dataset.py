"""EuroSAT RGB dataset download, validation, and stratified splitting."""

import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import ImageFolder

from src.config import (
    DEFAULT_BATCH_SIZE,
    EUROSAT_CLASSES,
    EUROSAT_DIR,
    EUROSAT_FALLBACK_URL,
    EUROSAT_URL,
    EUROSAT_ZIP_NAME,
    NUM_WORKERS,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    ensure_directories,
)
from src.preprocessing import get_eval_transforms, get_train_transforms
from src.utils import load_json, save_json

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def find_eurosat_root(base_dir: Path = RAW_DATA_DIR) -> Optional[Path]:
    """Locate the directory containing the 10 official EuroSAT class folders."""
    candidates = [EUROSAT_DIR, base_dir / "2750", base_dir / "EuroSAT"]
    for cand in candidates:
        if cand.exists() and all((cand / cls).is_dir() for cls in EUROSAT_CLASSES):
            return cand
    # Fallback: search one level deep
    if base_dir.exists():
        for sub in base_dir.iterdir():
            if sub.is_dir() and all((sub / cls).is_dir() for cls in EUROSAT_CLASSES):
                return sub
    return None


def validate_dataset(dataset_root: Optional[Path] = None) -> Dict[str, object]:
    """Validate that all 10 EuroSAT classes exist and count images per class."""
    root = dataset_root or find_eurosat_root()
    if root is None or not root.exists():
        return {"valid": False, "root": None, "total_images": 0, "class_counts": {}}

    class_counts: Dict[str, int] = {}
    for cls in EUROSAT_CLASSES:
        cls_dir = root / cls
        if not cls_dir.is_dir():
            return {"valid": False, "root": str(root), "total_images": 0, "class_counts": {}}
        count = sum(1 for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
        class_counts[cls] = count

    total = sum(class_counts.values())
    valid = total > 0 and all(c > 0 for c in class_counts.values())
    return {
        "valid": valid,
        "root": str(root),
        "total_images": total,
        "num_classes": len(EUROSAT_CLASSES),
        "class_counts": class_counts,
    }


def download_eurosat(force: bool = False) -> Path:
    """Download and extract EuroSAT RGB dataset with validation and resume/cleanup."""
    ensure_directories()
    existing = find_eurosat_root()
    if existing is not None and not force:
        info = validate_dataset(existing)
        if info["valid"]:
            print(f"[Dataset] EuroSAT RGB already exists at {existing} ({info['total_images']} images).")
            return existing

    zip_path = RAW_DATA_DIR / EUROSAT_ZIP_NAME
    part_path = RAW_DATA_DIR / (EUROSAT_ZIP_NAME + ".part")

    urls = [EUROSAT_URL, EUROSAT_FALLBACK_URL]
    downloaded = False
    last_err = None

    for url in urls:
        try:
            print(f"[Dataset] Downloading EuroSAT RGB from {url} ...")
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                total_size = int(resp.headers.get("content-length", 0))
                written = 0
                with open(part_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                            if total_size > 0 and written % (10 * 1024 * 1024) < 1024 * 1024:
                                pct = (written / total_size) * 100
                                print(f"  Downloaded {written // (1024*1024)} MB ({pct:.1f}%)")
            shutil.move(str(part_path), str(zip_path))
            downloaded = True
            break
        except Exception as exc:
            last_err = exc
            print(f"[Dataset] Download failed from {url}: {exc}")
            if part_path.exists():
                part_path.unlink()

    if not downloaded and not zip_path.exists():
        raise RuntimeError(f"Could not download EuroSAT RGB dataset: {last_err}")

    print(f"[Dataset] Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DATA_DIR)

    root = find_eurosat_root()
    if root is None:
        raise RuntimeError("Extraction completed, but EuroSAT class folders were not found.")
    info = validate_dataset(root)
    if not info["valid"]:
        raise RuntimeError(f"Dataset validation failed after extraction: {info}")
    print(f"[Dataset] Ready at {root} ({info['total_images']} images across {info['num_classes']} classes).")
    return root


class TransformSubset(Dataset):
    """Subset wrapper that applies its own transform without mutating the base dataset."""

    def __init__(self, base_dataset: ImageFolder, indices: List[int], transform):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        path, label = self.base_dataset.samples[self.indices[idx]]
        img = self.base_dataset.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def get_stratified_splits(
    dataset_root: Path,
    seed: int = RANDOM_SEED,
    max_per_class: Optional[int] = None,
) -> Tuple[ImageFolder, List[int], List[int], List[int]]:
    """
    Create or load reproducible 70/15/15 stratified train/val/test indices.
    If max_per_class is set (smoke-test mode), subsample each class first.
    """
    base_dataset = ImageFolder(root=str(dataset_root))
    targets = [s[1] for s in base_dataset.samples]
    all_indices = list(range(len(targets)))

    if max_per_class is not None:
        selected = []
        by_cls: Dict[int, List[int]] = {}
        for idx, lbl in zip(all_indices, targets):
            by_cls.setdefault(lbl, []).append(idx)
        for lbl in sorted(by_cls.keys()):
            selected.extend(by_cls[lbl][:max_per_class])
        sub_targets = [targets[i] for i in selected]
        train_idx, temp_idx, _, temp_y = train_test_split(
            selected, sub_targets, test_size=(VAL_RATIO + TEST_RATIO), stratify=sub_targets, random_state=seed
        )
        rel_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=rel_test, stratify=temp_y, random_state=seed
        )
        return base_dataset, train_idx, val_idx, test_idx

    splits_file = PROCESSED_DATA_DIR / "splits.json"
    if splits_file.exists():
        cached = load_json(splits_file)
        if cached.get("total") == len(all_indices) and cached.get("seed") == seed:
            return base_dataset, cached["train"], cached["val"], cached["test"]

    train_idx, temp_idx, _, temp_y = train_test_split(
        all_indices, targets, test_size=(VAL_RATIO + TEST_RATIO), stratify=targets, random_state=seed
    )
    rel_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=rel_test, stratify=temp_y, random_state=seed
    )

    save_json({"seed": seed, "total": len(all_indices), "train": train_idx, "val": val_idx, "test": test_idx}, splits_file)
    return base_dataset, train_idx, val_idx, test_idx


def create_dataloaders(
    dataset_root: Optional[Path] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_per_class: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Build train, val, and test DataLoaders with zero data leakage."""
    root = dataset_root or find_eurosat_root()
    if root is None:
        raise FileNotFoundError("EuroSAT RGB dataset not found. Run scripts/download_dataset.py first.")

    base_dataset, train_idx, val_idx, test_idx = get_stratified_splits(root, max_per_class=max_per_class)

    train_ds = TransformSubset(base_dataset, train_idx, get_train_transforms())
    val_ds = TransformSubset(base_dataset, val_idx, get_eval_transforms())
    test_ds = TransformSubset(base_dataset, test_idx, get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

    return train_loader, val_loader, test_loader, base_dataset.classes
