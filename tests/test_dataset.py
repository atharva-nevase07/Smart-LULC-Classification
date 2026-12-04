"""Tests for dataset configuration, preprocessing, and split integrity."""

from io import BytesIO
from pathlib import Path
import sys

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EUROSAT_CLASSES, IMAGE_SIZE
from src.dataset import find_eurosat_root, get_stratified_splits, validate_dataset
from src.inference import validate_and_open_image
from src.preprocessing import get_eval_transforms, get_train_transforms, preprocess_pil_image


def test_official_eurosat_classes_count():
    assert len(EUROSAT_CLASSES) == 10
    assert "AnnualCrop" in EUROSAT_CLASSES
    assert "SeaLake" in EUROSAT_CLASSES


def test_transforms_output_shapes():
    img = Image.new("RGB", (64, 64), color=(120, 180, 90))
    train_t = get_train_transforms()(img)
    eval_t = get_eval_transforms()(img)
    batch_t = preprocess_pil_image(img)
    assert train_t.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert eval_t.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert batch_t.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)


def test_validate_and_open_image_handles_invalid_inputs():
    with pytest.raises(ValueError):
        validate_and_open_image(None)
    with pytest.raises(ValueError):
        validate_and_open_image(BytesIO(b"not-an-image"))

    buf = BytesIO()
    Image.new("L", (32, 32), color=128).save(buf, format="PNG")
    buf.seek(0)
    rgb = validate_and_open_image(buf)
    assert rgb.mode == "RGB"
    assert rgb.size == (32, 32)


def test_splits_have_no_leakage_when_dataset_present():
    root = find_eurosat_root()
    if root is None:
        pytest.skip("EuroSAT dataset not downloaded yet.")
    info = validate_dataset(root)
    assert info["valid"] is True
    assert info["total_images"] == 27000
    _, train_idx, val_idx, test_idx = get_stratified_splits(root)
    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0
    assert len(train_idx) == 18900
    assert len(val_idx) == 4050
    assert len(test_idx) == 4050
