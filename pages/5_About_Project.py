"""Page 6: About Project - Academic details, methodology, limitations, and future scope."""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import APP_NAME, PROJECT_GUIDE, PROJECT_TITLE, TEAM_MEMBERS
from src.ui import apply_custom_theme, render_page_header

st.set_page_config(page_title="SMART LULC | About Project", page_icon="📘", layout="wide")
apply_custom_theme()

render_page_header(
    "📘 About the Project",
    APP_NAME,
)

st.markdown(f"### Official Project Title\n**{PROJECT_TITLE}**")

col1, col2 = st.columns(2)
with col1:
    st.markdown(
        """
        ### Project Team
        """
        + "\n".join(f"- **{member}**" for member in TEAM_MEMBERS)
        + f"\n\n### Project Guide\n- **{PROJECT_GUIDE}**"
    )
    st.markdown(
        """
        ### Core Objectives
        1. Automate satellite image preprocessing and stratified dataset splitting.
        2. Train and compare a Custom CNN and Transfer Learning MobileNetV2 on EuroSAT RGB.
        3. Evaluate models using Accuracy, Precision, Recall, F1-score, and Confusion Matrices.
        4. Provide transparent visual explanations using Grad-CAM.
        5. Deliver an interactive, beginner-friendly Streamlit analytics dashboard.
        """
    )

with col2:
    st.markdown(
        """
        ### Technologies Used
        - **Language:** Python
        - **Deep Learning:** PyTorch & Torchvision
        - **Dataset:** EuroSAT RGB (10 Land Cover Classes)
        - **Explainable AI:** Grad-CAM
        - **Evaluation & Visualization:** Scikit-learn, Matplotlib, Plotly
        - **Frontend:** Streamlit
        """
    )
    st.markdown(
        """
        ### Methodology
        - **Data Ingestion:** Official EuroSAT RGB images (64x64) split 70% Train / 15% Val / 15% Test.
        - **Model 1 (Custom CNN):** 4 Conv-BatchNorm-ReLU-Pool blocks + Dropout + Fully Connected classifier.
        - **Model 2 (MobileNetV2):** ImageNet-pretrained backbone with frozen head training followed by selective top-block fine-tuning.
        - **Explainability:** Gradient-weighted Class Activation Mapping (Grad-CAM) on MobileNetV2's final convolutional layer.
        """
    )

st.markdown(
    """
    ### Current Limitations
    - Classification operates on single RGB image patches (image-level classification) rather than multi-spectral Sentinel-2 bands (e.g., NIR, SWIR).
    - Confidence scores represent softmax probabilities over the 10 EuroSAT classes and do not guarantee real-world correctness on out-of-distribution imagery.

    ### Future Scope (Land Cover Change Detection)
    The current system performs **image-level land-cover classification** on EuroSAT RGB images.
    Implementing true **geographical land-cover change detection** in future work would require:
    - Georeferenced, co-registered satellite imagery captured over the **exact same geographic coordinates** across multiple dates (multi-temporal pairs).
    - A dedicated temporal comparison pipeline (such as Siamese networks or post-classification pixel/tile differencing) to quantify transitions (e.g., Forest to Residential) over time.
    """
)
