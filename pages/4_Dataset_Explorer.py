"""Page 5: Dataset Explorer - EuroSAT RGB statistics, samples, and preprocessing details."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    EUROSAT_CLASSES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from src.dataset import find_eurosat_root, validate_dataset
from src.ui import apply_custom_theme, get_plotly_dark_layout, render_metric_card, render_page_header

CLASS_DESCRIPTIONS = {
    "AnnualCrop": "Cropland planted with seasonal crops harvested annually (e.g., wheat, corn).",
    "Forest": "Dense tree canopy and woodland areas.",
    "HerbaceousVegetation": "Natural grasslands, meadows, and non-woody vegetation.",
    "Highway": "Major roads, expressways, and paved transportation corridors.",
    "Industrial": "Factories, warehouses, and large commercial/industrial complexes.",
    "Pasture": "Grazing land and managed grassy fields for livestock.",
    "PermanentCrop": "Orchards, vineyards, and perennial agricultural plantations.",
    "Residential": "Urban and suburban housing neighborhoods.",
    "River": "Flowing inland waterways, streams, and river channels.",
    "SeaLake": "Large open water bodies including seas, lakes, and reservoirs.",
}

st.set_page_config(page_title="SMART LULC | Dataset Explorer", page_icon="🛰️", layout="wide")
apply_custom_theme()

render_page_header(
    "🛰️ EuroSAT RGB Dataset Explorer",
    "Explore class distribution, sample satellite imagery, split ratios, and preprocessing pipelines.",
)

root = find_eurosat_root()
info = validate_dataset(root) if root else {"valid": False}

if not info.get("valid"):
    st.warning("EuroSAT dataset is not downloaded yet. Run `python scripts/download_dataset.py` first.")
else:
    total_imgs = info["total_images"]
    train_n = int(total_imgs * TRAIN_RATIO)
    val_n = int(total_imgs * VAL_RATIO)
    test_n = total_imgs - train_n - val_n

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Images", f"{total_imgs:,}")
    with c2:
        render_metric_card("Classes", str(info["num_classes"]))
    with c3:
        render_metric_card("Train / Val / Test", f"{train_n} / {val_n} / {test_n}", "70% / 15% / 15% stratified")
    with c4:
        render_metric_card("Random Seed", str(RANDOM_SEED), "Reproducible split")

    st.subheader("Class Distribution")
    dist_df = pd.DataFrame(
        {
            "Class": list(info["class_counts"].keys()),
            "Count": list(info["class_counts"].values()),
        }
    )
    fig = px.bar(
        dist_df,
        x="Class",
        y="Count",
        color="Count",
        text="Count",
        color_continuous_scale="Tealgrn",
    )
    fig.update_layout(**get_plotly_dark_layout("EuroSAT RGB Class Distribution"))
    fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sample Images Across All 10 Classes")
    cols = st.columns(5)
    for idx, cls_name in enumerate(EUROSAT_CLASSES):
        with cols[idx % 5]:
            cls_dir = root / cls_name
            imgs = sorted(p for p in cls_dir.iterdir() if p.is_file())
            if imgs:
                with Image.open(imgs[0]) as im:
                    st.image(im.convert("RGB"), caption=cls_name, use_container_width=True)
            st.caption(CLASS_DESCRIPTIONS.get(cls_name, ""))

st.subheader("Preprocessing & Data Augmentation Pipeline")
p1, p2 = st.columns(2)
with p1:
    st.markdown("#### Training Transform")
    st.json(
        {
            "resize": f"{IMAGE_SIZE} x {IMAGE_SIZE} RGB",
            "augmentations": [
                "RandomHorizontalFlip (p=0.5)",
                "RandomVerticalFlip (p=0.5)",
                "RandomRotation (+/- 15 deg)",
            ],
            "normalization_mean": IMAGENET_MEAN,
            "normalization_std": IMAGENET_STD,
        }
    )
with p2:
    st.markdown("#### Evaluation & Inference Transform")
    st.json(
        {
            "resize": f"{IMAGE_SIZE} x {IMAGE_SIZE} RGB",
            "augmentations": "None (deterministic)",
            "normalization_mean": IMAGENET_MEAN,
            "normalization_std": IMAGENET_STD,
        }
    )
