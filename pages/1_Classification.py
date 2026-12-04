"""Page 2: Image Classification - Upload satellite imagery and run model inference."""

import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
try:
    from streamlit_cropper import st_cropper
except ImportError:
    st_cropper = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EUROSAT_CLASSES, METRICS_JSON_PATH
from src.dataset import find_eurosat_root
from src.inference import get_available_models, predict_image, validate_and_open_image
from src.ui import apply_custom_theme, get_plotly_dark_layout, render_metric_card, render_page_header
from src.utils import load_json

st.set_page_config(page_title="SMART LULC | Image Classification", page_icon="🔍", layout="wide")
apply_custom_theme()

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

render_page_header(
    "🔍 Satellite Image Classification",
    "Upload an RGB satellite image (JPG, JPEG, PNG) or test with a EuroSAT sample to classify land cover.",
)

avail = get_available_models()
if not avail:
    st.warning(
        "No trained model checkpoints found yet. Please run `python scripts/train_cnn.py` or "
        "`python scripts/train_mobilenet.py` before running predictions."
    )

left_col, right_col = st.columns([1, 1.2])

with left_col:
    st.subheader("1. Select Input Image")
    uploaded_file = st.file_uploader(
        "Upload Satellite Image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )
    st.info(
        "Tip: For Google Maps screenshots, turn off map labels/POIs and upload a "
        "square crop of the area of interest for best EuroSAT-style results."
    )

    sample_choice_path = None
    eurosat_root = find_eurosat_root()
    if eurosat_root is not None:
        with st.expander("Or choose a sample image from the local EuroSAT dataset"):
            selected_cls = st.selectbox("Sample Class", EUROSAT_CLASSES)
            cls_dir = eurosat_root / selected_cls
            if cls_dir.is_dir():
                imgs = sorted(cls_dir.glob("*.jpg"))
                if imgs:
                    sample_choice_path = imgs[0]

    pil_image = None
    image_label = None
    if uploaded_file is not None:
        try:
            raw_bytes = uploaded_file.getvalue()
            pil_image = validate_and_open_image(BytesIO(raw_bytes))
            image_label = uploaded_file.name
            st.session_state["last_uploaded_bytes"] = raw_bytes
            st.session_state["last_uploaded_name"] = image_label
        except Exception as exc:
            st.error(f"Invalid image: {exc}")
    elif sample_choice_path is not None and st.checkbox("Use selected EuroSAT sample image"):
        try:
            raw_bytes = sample_choice_path.read_bytes()
            pil_image = validate_and_open_image(BytesIO(raw_bytes))
            image_label = f"{sample_choice_path.parent.name}/{sample_choice_path.name}"
            st.session_state["last_uploaded_bytes"] = raw_bytes
            st.session_state["last_uploaded_name"] = image_label
        except Exception as exc:
            st.error(f"Could not open sample image: {exc}")

    if pil_image is not None:
        crop_mode = st.radio(
            "Image framing",
            ["Center square crop", "Interactive square crop"],
            horizontal=True,
            help="Square framing preserves satellite proportions. Interactive crop requires streamlit-cropper.",
        )
        if crop_mode == "Interactive square crop" and st_cropper is not None:
            inference_image = st_cropper(
                pil_image,
                realtime_update=True,
                box_color="#00A6FF",
                aspect_ratio=(1, 1),
                return_type="image",
            )
        else:
            from src.preprocessing import center_crop_to_square
            inference_image = center_crop_to_square(pil_image)
            if crop_mode == "Interactive square crop":
                st.info("Interactive cropper is not installed; using the center square crop. Install with `pip install streamlit-cropper` to enable it.")
        st.image(inference_image, caption=f"Square preview: {image_label}", use_container_width=True)
    else:
        inference_image = None

    st.subheader("2. Select Model")
    # Keep both trained models available while defaulting to the stronger one.
    model_options = [name for name in ["MobileNetV2", "CustomCNN"] if name in avail]
    if not model_options:
        model_options = ["MobileNetV2"]
    selected_model = st.selectbox(
        "Model Architecture",
        model_options,
        format_func=lambda name: "MobileNetV2 (94.3% EuroSAT test accuracy)" if name == "MobileNetV2" else "CustomCNN (57.3% EuroSAT test accuracy)",
        help="MobileNetV2 is recommended (94.3% EuroSAT test accuracy); CustomCNN is available as a lighter baseline (57.3%).",
    )
    if selected_model not in avail:
        st.info(f"Status: **{selected_model}** checkpoint not found (Model Not Trained).")
    else:
        metrics = load_json(METRICS_JSON_PATH) if METRICS_JSON_PATH.exists() else {}
        model_metrics = metrics.get(selected_model, {})
        test_acc = model_metrics.get("accuracy")
        if test_acc is not None:
            st.caption(f"Test accuracy for **{selected_model}**: **{test_acc * 100:.1f}%**")
    high_res_map_mode = st.checkbox(
        "High-Res Map Mode (2x2 Patch Prediction)",
        value=False,
        help=(
            "Splits the selected square crop into 4 quadrants, applies horizontal and vertical flip test-time augmentation to each patch, "
            "and averages softmax probabilities. Useful for mixed land cover in "
            "wide Google Maps screenshots. Leave off for local EuroSAT samples."
        ),
    )

    predict_clicked = st.button("🚀 Predict Land Cover", use_container_width=True)

with right_col:
    st.subheader("3. Classification Results")
    if predict_clicked:
        if pil_image is None:
            st.error("Please upload a valid JPG, JPEG, or PNG image first.")
        else:
            try:
                result = predict_image(
                    inference_image,
                    model_name=selected_model,
                    high_res_map_mode=high_res_map_mode,
                )
                st.success(f"Prediction Status: **{result['status']}**")
                c1, c2, c3 = st.columns(3)
                with c1:
                    render_metric_card("Predicted Land Cover", result["display_class"])
                with c2:
                    render_metric_card(
                        "Confidence Score",
                        f"{result['confidence']:.2f}%",
                        "Softmax output score",
                    )
                with c3:
                    render_metric_card("Selected Model", result["model"])

                st.caption(
                    f"*(Softmax score: {result['confidence']:.2f}%; flip-view agreement: {result['tta_consistency']:.0f}%. "
                    f"Patch agreement: {result['patch_agreement']:.0f}%. These are not guarantees of correctness; the models were trained on EuroSAT satellite tiles, so Google Maps screenshots may be out of domain.)*"
                )

                top3_df = pd.DataFrame(
                    [
                        {
                            "Rank": i + 1,
                            "Land Cover Class": item["class"],
                            "Confidence (%)": item["confidence"],
                        }
                        for i, item in enumerate(result["top3"])
                    ]
                )
                st.markdown("#### Top 3 Predictions")
                fig = px.bar(
                    top3_df,
                    x="Confidence (%)",
                    y="Land Cover Class",
                    orientation="h",
                    text="Confidence (%)",
                    color="Confidence (%)",
                    color_continuous_scale="Blues",
                )
                fig.update_layout(**get_plotly_dark_layout("Top-3 Softmax Confidence Scores"))
                fig.update_layout(yaxis={"categoryorder": "total ascending"}, coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(top3_df, use_container_width=True, hide_index=True)

                st.session_state["prediction_history"].insert(
                    0,
                    {
                        "Timestamp": datetime.now().strftime("%H:%M:%S"),
                        "Image": image_label,
                        "Model": result["model"],
                        "Predicted Class": result["display_class"],
                        "Confidence (%)": f"{result['confidence']:.2f}%",
                    },
                )
            except FileNotFoundError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
    else:
        st.info("Upload an image, choose a trained model, and click **Predict Land Cover** to view results.")
