"""Product overview for the SMART LULC application."""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui import apply_custom_theme, render_page_header

st.set_page_config(page_title="SMART LULC | About", page_icon="🌍", layout="wide")
apply_custom_theme()

# Hero overview
render_page_header(
    "SMART LULC",
    "A practical workspace for exploring land cover in satellite imagery.",
)
st.markdown(
    """
    Use SMART LULC to classify an image, review model confidence, compare model
    performance, and inspect visual explanations. The platform brings these
    workflows together in one clear, interactive interface.
    """
)
st.success("Explore an image, inspect the prediction, and use the supporting views to understand the result.")

st.divider()

# Key platform capabilities
st.subheader("Key Platform Capabilities")
capability_columns = st.columns(3)
capabilities = [
    (
        "Image classification",
        "Upload a satellite image or select an available dataset sample. Compare predictions from MobileNetV2 and a custom CNN, with top-class scores and alternatives.",
    ),
    (
        "Model performance",
        "Review evaluation metrics and class-level results to understand how the trained models perform across the supported land-cover categories.",
    ),
    (
        "Visual explanations",
        "Use Grad-CAM views to see which image regions contributed to a MobileNetV2 prediction, alongside dataset exploration tools.",
    ),
]
for column, (title, description) in zip(capability_columns, capabilities):
    with column:
        with st.container(border=True):
            st.markdown(f"#### {title}")
            st.write(description)

st.divider()

# System architecture and technology stack
st.subheader("System Architecture & Technology Stack")
architecture_column, technology_column = st.columns(2)
with architecture_column:
    with st.container(border=True):
        st.markdown("#### System architecture")
        st.markdown(
            """
            1. **Image input** — upload RGB imagery or choose a local EuroSAT sample.
            2. **Preprocessing** — convert to RGB, frame as a square, resize, and normalize.
            3. **Inference** — run the selected trained classifier and calculate class scores.
            4. **Review** — inspect results, evaluation summaries, and Grad-CAM visualizations.
            """
        )
with technology_column:
    with st.container(border=True):
        st.markdown("#### Technology stack")
        st.markdown(
            """
            - **Application:** Streamlit
            - **Models:** PyTorch and Torchvision (MobileNetV2 and custom CNN)
            - **Training data:** EuroSAT RGB, with 10 land-cover classes
            - **Explainability:** Grad-CAM
            - **Analysis and charts:** Scikit-learn, Pandas, Matplotlib, and Plotly
            - **Image processing:** Pillow, NumPy, and OpenCV
            """
        )

st.divider()

# Scope and roadmap
st.subheader("Scope & Future Roadmap")
scope_column, roadmap_column = st.columns(2)
with scope_column:
    with st.container(border=True):
        st.markdown("#### Current scope")
        st.write(
            "The current classifiers recognize 10 land-cover categories from RGB imagery "
            "using patterns learned from EuroSAT. They provide image-level predictions; "
            "they do not produce georeferenced, pixel-level maps or measure land-cover "
            "change over time."
        )
        st.info(
            "Google Maps screenshots and other imagery can differ from EuroSAT in scale, "
            "resolution, labels, and image characteristics. Confidence scores are model "
            "outputs and do not guarantee correctness."
        )
with roadmap_column:
    with st.container(border=True):
        st.markdown("#### Future roadmap")
        st.markdown(
            """
            - Add georeferenced satellite imagery and map-aware exploration.
            - Support multispectral inputs, including bands beyond visible RGB.
            - Develop pixel-level segmentation for more detailed land-cover maps.
            - Explore change analysis with co-registered imagery from multiple dates.
            - Improve confidence calibration and handling of unfamiliar imagery.
            """
        )
        st.success("These directions describe potential extensions beyond the current image-classification workflow.")
