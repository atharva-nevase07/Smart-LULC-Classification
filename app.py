"""SMART LULC - Main Streamlit Dashboard (Page 1: Dashboard)."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.config import APP_NAME, DEVICE, METRICS_DIR, PROJECT_TITLE
from src.dataset import find_eurosat_root, validate_dataset
from src.inference import get_available_models
from src.ui import apply_custom_theme, get_plotly_dark_layout, render_metric_card, render_page_header
from src.utils import load_json

st.set_page_config(
    page_title="SMART LULC | Dashboard",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

render_page_header(
    f"🛰️ {APP_NAME}",
    f"Official Project: {PROJECT_TITLE}",
)

st.markdown(
    """
    **SMART LULC** is an AI-powered satellite image analysis platform that classifies RGB satellite imagery
    into **10 official EuroSAT Land Use and Land Cover (LULC)** categories using a **Custom CNN** and
    **Transfer Learning (MobileNetV2)**, supported by **Grad-CAM** visual explanations.
    """
)

# Gather live system status
root = find_eurosat_root()
ds_info = validate_dataset(root) if root else {"valid": False}
stats = (
    {
        "total_images": ds_info["total_images"],
        "num_classes": ds_info["num_classes"],
        "class_counts": ds_info["class_counts"],
    }
    if ds_info.get("valid")
    else None
)
avail_models = get_available_models()
metrics_data = load_json(METRICS_DIR / "metrics.json")
hw = {
    "device": str(DEVICE),
    "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "torch_version": torch.__version__,
}

trained_list = []
if "CustomCNN" in avail_models:
    trained_list.append("Custom CNN")
if "MobileNetV2" in avail_models:
    trained_list.append("MobileNetV2")

cnn_acc_str = "Model Not Trained"
mnv2_acc_str = "Model Not Trained"
if metrics_data:
    cnn_info = metrics_data.get("CustomCNN") or metrics_data.get("models", {}).get("cnn", {})
    if isinstance(cnn_info, dict) and "accuracy" in cnn_info:
        cnn_acc_str = f"{cnn_info['accuracy'] * 100:.2f}%"
    mnv2_info = metrics_data.get("MobileNetV2") or metrics_data.get("models", {}).get("mobilenetv2", {})
    if isinstance(mnv2_info, dict) and "accuracy" in mnv2_info:
        mnv2_acc_str = f"{mnv2_info['accuracy'] * 100:.2f}%"

col1, col2, col3, col4 = st.columns(4)
with col1:
    total_imgs = f"{stats['total_images']:,}" if stats else "Not Downloaded"
    render_metric_card("Total Dataset Images", total_imgs, "EuroSAT RGB")
with col2:
    num_cls = str(stats["num_classes"]) if stats else "10"
    render_metric_card("Land Cover Classes", num_cls, "Official EuroSAT labels")
with col3:
    trained_val = ", ".join(trained_list) if trained_list else "None"
    render_metric_card("Trained Models", f"{len(trained_list)} / 2", trained_val)
with col4:
    best_acc = mnv2_acc_str if mnv2_acc_str != "Model Not Trained" else cnn_acc_str
    render_metric_card("MobileNetV2 Test Acc", best_acc, f"CNN: {cnn_acc_str}")

st.sidebar.markdown("### System Hardware")
st.sidebar.info(f"Device: **{hw['device'].upper()}** ({hw['device_name']})\nPyTorch: `{hw['torch_version']}`")

left_col, right_col = st.columns([1.35, 1])

with left_col:
    st.subheader("EuroSAT Dataset Distribution")
    if stats and stats.get("class_counts"):
        dist_df = pd.DataFrame(
            {
                "Class": list(stats["class_counts"].keys()),
                "Images": list(stats["class_counts"].values()),
            }
        )
        fig = px.bar(
            dist_df,
            x="Class",
            y="Images",
            color="Images",
            color_continuous_scale="Tealgrn",
        )
        fig.update_layout(**get_plotly_dark_layout("Images per Land Cover Class"))
        fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("EuroSAT dataset is not downloaded yet. Run `python scripts/download_dataset.py` to populate statistics.")

with right_col:
    st.subheader("Project Workflow")
    st.markdown(
        """
        <div class="lulc-card">
            <p><strong>1. Data Ingestion:</strong> Download & validate EuroSAT RGB (10 classes).</p>
            <p><strong>2. Stratified Split:</strong> 70% Train / 15% Val / 15% Test (seed 42).</p>
            <p><strong>3. Model Training:</strong> Custom CNN & MobileNetV2 Transfer Learning.</p>
            <p><strong>4. Evaluation:</strong> Accuracy, Precision, Recall, F1 & Confusion Matrix.</p>
            <p><strong>5. Inference & Grad-CAM:</strong> Live classification with visual attribution.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.subheader("Recent Prediction History (Current Session)")
history = st.session_state["prediction_history"]
if history:
    hist_df = pd.DataFrame(history)
    st.dataframe(hist_df, use_container_width=True, hide_index=True)
else:
    st.info("No predictions made in this session yet. Go to **Image Classification** in the sidebar to classify a satellite image.")
