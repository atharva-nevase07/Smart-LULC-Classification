"""Shared UI theme, CSS styling, and reusable dashboard components for Streamlit."""

import streamlit as st


def apply_custom_theme() -> None:
    """Inject a dark navy geospatial intelligence theme into Streamlit."""
    st.markdown(
        """
        <style>
        /* Main app background */
        .stApp {
            background: linear-gradient(165deg, #070D1F 0%, #0B132B 55%, #111D3B 100%);
            color: #E6EDF7;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #091024 0%, #101B36 100%);
            border-right: 1px solid #22345A;
        }

        /* Header banner */
        .lulc-header {
            background: linear-gradient(135deg, #132247 0%, #1B3162 100%);
            border: 1px solid #2B4578;
            border-radius: 14px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
        }
        .lulc-header h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.01em;
        }
        .lulc-header p {
            margin: 0.4rem 0 0 0;
            color: #A9C2E6;
            font-size: 0.96rem;
        }

        /* Metric / Info cards */
        .lulc-card {
            background: #14213D;
            border: 1px solid #263B66;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
        }
        .lulc-card-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #7FA4D6;
            margin-bottom: 0.35rem;
            font-weight: 600;
        }
        .lulc-card-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .lulc-card-sub {
            font-size: 0.82rem;
            color: #90E0EF;
            margin-top: 0.25rem;
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #0077B6 0%, #00B4D8 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.55rem 1.2rem;
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background: linear-gradient(135deg, #0096C7 0%, #48CAE4 100%);
            box-shadow: 0 4px 14px rgba(0, 180, 216, 0.35);
        }

        /* Section headings */
        h2, h3 {
            color: #E0F2FE !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a styled top header card."""
    st.markdown(
        f"""
        <div class="lulc-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str = "") -> None:
    """Render a dark-navy KPI card."""
    sub_html = f'<div class="lulc-card-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="lulc-card">
            <div class="lulc-card-label">{label}</div>
            <div class="lulc-card-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_plotly_dark_layout(title: str = "") -> dict:
    """Return consistent dark-navy Plotly layout settings."""
    return {
        "title": {"text": title, "font": {"color": "#FFFFFF", "size": 16}},
        "paper_bgcolor": "#14213D",
        "plot_bgcolor": "#14213D",
        "font": {"color": "#E6EDF7"},
        "xaxis": {"gridcolor": "#263B66", "zerolinecolor": "#263B66"},
        "yaxis": {"gridcolor": "#263B66", "zerolinecolor": "#263B66"},
        "margin": {"l": 45, "r": 25, "t": 50, "b": 45},
    }
