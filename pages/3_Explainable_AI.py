"""Page 4: Explainable AI - MobileNetV2 Grad-CAM visual attribution."""

import sys
from io import BytesIO
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gradcam import generate_gradcam_visuals
from src.inference import get_available_models, validate_and_open_image
from src.ui import apply_custom_theme, render_metric_card, render_page_header

st.set_page_config(page_title="SMART LULC | Explainable AI (Grad-CAM)", page_icon="🧠", layout="wide")
apply_custom_theme()

render_page_header(
    "🧠 Explainable AI – Grad-CAM",
    "Visualize which satellite image regions most influenced MobileNetV2's land-cover prediction.",
)

avail = get_available_models()
if "MobileNetV2" not in avail:
    st.error(
        "Grad-CAM is unavailable because the **MobileNetV2** model has not been trained yet. "
        "Run `python scripts/train_mobilenet.py` to train MobileNetV2 and enable Grad-CAM."
    )
    st.stop()

uploaded = st.file_uploader(
    "Upload a satellite image for Grad-CAM explanation",
    type=["jpg", "jpeg", "png"],
)

use_last = False
if uploaded is None and "last_uploaded_bytes" in st.session_state:
    use_last = st.checkbox(
        f"Use last classified image ({st.session_state.get('last_uploaded_name', 'previous image')})",
        value=True,
    )

image_bytes = uploaded.getvalue() if uploaded is not None else (
    st.session_state["last_uploaded_bytes"] if use_last else None
)

if image_bytes is not None:
    if st.button("✨ Generate Grad-CAM Explanation", use_container_width=False):
        try:
            pil_img = validate_and_open_image(BytesIO(image_bytes))
            with st.spinner("Computing gradients and Grad-CAM heatmap..."):
                res = generate_gradcam_visuals(pil_img)

            if res["uncertain"]:
                st.warning(
                    "Treat this result as uncertain: the score is low or the predicted class changes "
                    "across flipped views. Grad-CAM shows influential image regions; it does not verify that the class is correct."
                )

            c1, c2 = st.columns(2)
            with c1:
                render_metric_card("Predicted Land Cover", res["predicted_class"])
            with c2:
                render_metric_card(
                    "Confidence Score",
                    f"{res['confidence']:.2f}%",
                    "MobileNetV2 softmax score",
                )

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.image(res["original"], caption="Original Satellite Image", use_container_width=True)
            with col_b:
                st.image(res["heatmap"], caption="Grad-CAM Heatmap", use_container_width=True)
            with col_c:
                st.image(res["overlay"], caption="Grad-CAM Overlay", use_container_width=True)

            st.markdown("### Interpretation")
            st.info(
                f"MobileNetV2 predicted **{res['predicted_class']}** ({res['confidence']:.2f}% softmax score). "
                f"Flip-view agreement: **{res['tta_consistency']:.0f}%**. "
                "In the Grad-CAM overlay, **red and yellow regions** highlight the image areas that had the "
                "strongest positive influence on this prediction, while **blue regions** had minimal influence."
            )
        except Exception as exc:
            st.error(f"Failed to generate Grad-CAM: {exc}")
else:
    st.info("Upload a satellite image (JPG, JPEG, PNG) or classify an image first to inspect Grad-CAM.")
