"""Page 3: Model Performance - Actual evaluation metrics, comparisons, and charts."""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import GRAPHS_DIR, METRICS_DIR
from src.ui import apply_custom_theme, get_plotly_dark_layout, render_metric_card, render_page_header
from src.utils import load_json

st.set_page_config(page_title="SMART LULC | Model Performance", page_icon="📊", layout="wide")
apply_custom_theme()

render_page_header(
    "📊 Model Performance & Comparison",
    "Actual test-set evaluation metrics, training curves, and confusion matrices for Custom CNN and MobileNetV2.",
)

metrics_data = load_json(METRICS_DIR / "metrics.json")
reports_data = load_json(METRICS_DIR / "classification_report.json")

if not metrics_data:
    st.warning(
        "No evaluation results found yet. Train the models and run `python scripts/evaluate_models.py` "
        "to generate actual performance metrics and charts."
    )
    st.stop()

cnn_m = metrics_data.get("CustomCNN", {})
mnv2_m = metrics_data.get("MobileNetV2", {})

col1, col2 = st.columns(2)
with col1:
    st.subheader("Custom CNN")
    if isinstance(cnn_m, dict) and "accuracy" in cnn_m:
        c1, c2 = st.columns(2)
        with c1:
            render_metric_card("Accuracy", f"{cnn_m['accuracy']*100:.2f}%", f"Test samples: {cnn_m.get('test_samples', 'N/A')}")
            render_metric_card("Precision (Weighted)", f"{cnn_m['precision']*100:.2f}%")
        with c2:
            render_metric_card("Recall (Weighted)", f"{cnn_m['recall']*100:.2f}%")
            render_metric_card("F1-Score (Weighted)", f"{cnn_m['f1_score']*100:.2f}%")
    else:
        st.info("Custom CNN: **Model Not Trained**")

with col2:
    st.subheader("MobileNetV2 (Transfer Learning)")
    if isinstance(mnv2_m, dict) and "accuracy" in mnv2_m:
        c1, c2 = st.columns(2)
        with c1:
            render_metric_card("Accuracy", f"{mnv2_m['accuracy']*100:.2f}%", f"Test samples: {mnv2_m.get('test_samples', 'N/A')}")
            render_metric_card("Precision (Weighted)", f"{mnv2_m['precision']*100:.2f}%")
        with c2:
            render_metric_card("Recall (Weighted)", f"{mnv2_m['recall']*100:.2f}%")
            render_metric_card("F1-Score (Weighted)", f"{mnv2_m['f1_score']*100:.2f}%")
    else:
        st.info("MobileNetV2: **Model Not Trained**")

comp_rows = []
for key, label in [("CustomCNN", "Custom CNN"), ("MobileNetV2", "MobileNetV2")]:
    m = metrics_data.get(key, {})
    if isinstance(m, dict) and "accuracy" in m:
        for metric_key, metric_label in [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1_score", "F1-Score"),
        ]:
            comp_rows.append(
                {
                    "Model": label,
                    "Metric": metric_label,
                    "Score (%)": round(m[metric_key] * 100, 2),
                }
            )

if comp_rows:
    st.subheader("CNN vs MobileNetV2 Metric Comparison")
    comp_df = pd.DataFrame(comp_rows)
    fig = px.bar(
        comp_df,
        x="Metric",
        y="Score (%)",
        color="Model",
        barmode="group",
        text="Score (%)",
        color_discrete_map={"Custom CNN": "#00B4D8", "MobileNetV2": "#5BC0BE"},
    )
    fig.update_layout(**get_plotly_dark_layout("Test Set Performance Comparison"))
    fig.update_layout(yaxis_range=[0, 108])
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Training Curves & Confusion Matrices")
hist_path = GRAPHS_DIR / "training_history.png"
comp_img_path = GRAPHS_DIR / "model_comparison.png"
cm_cnn_path = GRAPHS_DIR / "confusion_matrix_cnn.png"
cm_mnv2_path = GRAPHS_DIR / "confusion_matrix_mobilenetv2.png"

if hist_path.exists():
    st.image(str(hist_path), caption="Training & Validation Accuracy and Loss", use_container_width=True)

cm_cols = st.columns(2)
with cm_cols[0]:
    if cm_cnn_path.exists():
        st.image(str(cm_cnn_path), caption="Custom CNN Confusion Matrix", use_container_width=True)
with cm_cols[1]:
    if cm_mnv2_path.exists():
        st.image(str(cm_mnv2_path), caption="MobileNetV2 Confusion Matrix", use_container_width=True)

if comp_img_path.exists():
    st.image(str(comp_img_path), caption="Model Comparison Summary", use_container_width=True)

if reports_data:
    st.subheader("Per-Class Classification Report")
    selected_report_model = st.selectbox(
        "Select model report",
        list(reports_data.keys()),
        format_func=lambda x: "Custom CNN" if x == "CustomCNN" else "MobileNetV2",
    )
    rep = reports_data.get(selected_report_model, {})
    rows = []
    for cls_name, vals in rep.items():
        if isinstance(vals, dict) and "precision" in vals:
            rows.append(
                {
                    "Class / Average": cls_name,
                    "Precision": round(vals["precision"], 4),
                    "Recall": round(vals["recall"], 4),
                    "F1-Score": round(vals["f1-score"], 4),
                    "Support": int(vals["support"]),
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
