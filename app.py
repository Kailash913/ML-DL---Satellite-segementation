"""
Streamlit Deployment Interface for Satellite Segmentation.

UI Features:
  • Upload a satellite image
  • Choose model architecture (U-Net / SegNet / Attention U-Net / DeepLabV3+)
  • Run prediction and display the segmentation output
  • Show urban planning statistics with interactive charts
  • Side-by-side visualization of original, mask, and overlay

Launch:
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import cv2
import numpy as np
import streamlit as st
import torch

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from train import build_model, load_checkpoint
from predict import predict_single
from utils.analytics import compute_urban_stats, urban_growth_comparison
from utils.visualize import mask_to_color, overlay_segmentation


# ─────────────────────────────────────────────────────────────────────────────
#  Page Configuration
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Satellite Segmentation — Urban Planning",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Dark premium gradient header */
    .main-header {
        background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-family: 'Inter', 'Segoe UI', sans-serif;
        font-size: 2.4rem;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #b0b0d0;
        font-size: 1.05rem;
        margin-top: 0.5rem;
    }

    /* Stat cards */
    .stat-card {
        background: linear-gradient(145deg, #1e1e2f, #2a2a40);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1.3rem 1.5rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.2);
        transition: transform 0.2s ease;
    }
    .stat-card:hover { transform: translateY(-3px); }
    .stat-card .label {
        color: #a0a0c0;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.3rem;
    }
    .stat-card .value {
        color: #ffffff;
        font-size: 1.7rem;
        font-weight: 700;
        font-family: 'Inter', monospace;
    }

    /* Legend bar */
    .legend-item {
        display: inline-flex;
        align-items: center;
        margin-right: 1.2rem;
        font-size: 0.9rem;
        color: #d0d0e0;
    }
    .legend-dot {
        width: 14px; height: 14px;
        border-radius: 3px;
        margin-right: 6px;
        display: inline-block;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] label {
        color: #c0c0e0 !important;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🛰️ Satellite Imagery Segmentation</h1>
    <p>Deep-learning powered land-use classification for urban planning</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    model_choice = st.selectbox(
        "Model Architecture",
        options=["unet", "segnet", "attention_unet", "unet_resnet34", "deeplabv3plus"],
        index=0,
        help="Choose the segmentation model to use for prediction.",
    )

    checkpoint_path = st.text_input(
        "Checkpoint Path",
        value=config.BEST_MODEL_PATH,
        help="Path to the trained .pth checkpoint file.",
    )

    st.markdown("---")
    st.markdown("### 🎨 Class Legend")
    legend_html = ""
    for idx, name in enumerate(config.CLASS_NAMES):
        r, g, b = config.COLOR_MAP[idx]
        legend_html += (
            f'<div class="legend-item">'
            f'<span class="legend-dot" style="background:rgb({r},{g},{b})"></span>'
            f'{name}</div><br>'
        )
    st.markdown(legend_html, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        f"**Device:** `{config.DEVICE.upper()}`  \n"
        f"**Image Size:** `{config.IMAGE_SIZE}×{config.IMAGE_SIZE}`  \n"
        f"**Classes:** `{config.NUM_CLASSES}`"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Model Loading (cached)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model …")
def load_model(model_type: str, ckpt_path: str):
    """Load and cache the segmentation model."""
    device = config.DEVICE
    model = build_model(model_type).to(device)
    if os.path.isfile(ckpt_path):
        model, _, _, _ = load_checkpoint(model, None, ckpt_path, device)
    else:
        st.warning(f"Checkpoint not found at `{ckpt_path}`. Using untrained model.")
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
#  Main Content
# ─────────────────────────────────────────────────────────────────────────────

uploaded = st.file_uploader(
    "📤  Upload a satellite image",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
    help="Supported formats: PNG, JPEG, TIFF, BMP",
)

if uploaded is not None:
    # Save uploaded file temporarily
    suffix = os.path.splitext(uploaded.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    # Run prediction
    model = load_model(model_choice, checkpoint_path)
    with st.spinner("Running segmentation …"):
        pred_mask, colored_mask, original = predict_single(model, tmp_path, config.DEVICE)

    # Resize original for display consistency
    display_original = cv2.resize(original, (config.IMAGE_SIZE, config.IMAGE_SIZE))
    overlay = overlay_segmentation(display_original, pred_mask)

    # ── Visualisation ─────────────────────────────────────────────────────
    st.markdown("### 📊 Segmentation Results")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Original Image**")
        st.image(display_original, use_container_width=True)
    with col2:
        st.markdown("**Predicted Mask**")
        st.image(colored_mask, use_container_width=True)
    with col3:
        st.markdown("**Overlay**")
        st.image(overlay, use_container_width=True)

    # ── Urban Statistics ──────────────────────────────────────────────────
    stats = compute_urban_stats(pred_mask)

    st.markdown("### 🏙️ Urban Planning Statistics")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="label">🏢 Building Density</div>
            <div class="value">{stats['building_density']*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="label">🛣️ Road Coverage</div>
            <div class="value">{stats['road_coverage_pct']:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="label">💧 Water Area</div>
            <div class="value">{stats['water_area']:.0f} px²</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="label">🌿 Vegetation</div>
            <div class="value">{stats['vegetation_coverage_pct']:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Bar chart of class distribution ───────────────────────────────────
    st.markdown("### 📈 Class Distribution")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3))
    class_percentages = []
    bar_colors = []
    for i, name in enumerate(config.CLASS_NAMES):
        pct = float((pred_mask == i).sum()) / pred_mask.size * 100
        class_percentages.append(pct)
        r, g, b = config.COLOR_MAP[i]
        bar_colors.append(f"#{r:02x}{g:02x}{b:02x}")

    bars = ax.barh(config.CLASS_NAMES, class_percentages, color=bar_colors,
                   edgecolor="white", linewidth=0.5, height=0.6)
    ax.set_xlabel("Coverage (%)", fontsize=10)
    ax.set_title("Land-Use Class Distribution", fontsize=12, fontweight="bold")
    ax.set_xlim(0, max(class_percentages) * 1.2 + 1)
    for bar, pct in zip(bars, class_percentages):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.title.set_color("white")
    for label in ax.get_yticklabels():
        label.set_color("white")
    plt.tight_layout()
    st.pyplot(fig)

    # ── Download ──────────────────────────────────────────────────────────
    st.markdown("### 💾 Download Results")
    dcol1, dcol2 = st.columns(2)
    with dcol1:
        _, buf = cv2.imencode(".png", cv2.cvtColor(colored_mask, cv2.COLOR_RGB2BGR))
        st.download_button("Download Colored Mask", buf.tobytes(),
                           file_name="predicted_mask.png", mime="image/png")
    with dcol2:
        _, buf2 = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        st.download_button("Download Overlay", buf2.tobytes(),
                           file_name="overlay.png", mime="image/png")

    # ── Urban Growth Comparison (optional second upload) ──────────────────
    st.markdown("---")
    st.markdown("### 🔄 Urban Growth Comparison")
    st.markdown("Upload a **second** satellite image (same area, different time) to compare land-use changes.")

    uploaded2 = st.file_uploader(
        "Upload comparison image", type=["png", "jpg", "jpeg", "tif"],
        key="compare_upload",
    )
    if uploaded2 is not None:
        suffix2 = os.path.splitext(uploaded2.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix2) as tmp2:
            tmp2.write(uploaded2.read())
            tmp2_path = tmp2.name

        with st.spinner("Segmenting comparison image …"):
            pred2, colored2, orig2 = predict_single(model, tmp2_path, config.DEVICE)

        comparison = urban_growth_comparison(pred_mask, pred2)

        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown("**Image 1 (Before)**")
            st.image(colored_mask, use_container_width=True)
        with gc2:
            st.markdown("**Image 2 (After)**")
            st.image(colored2, use_container_width=True)

        st.markdown("#### Change Summary")
        import pandas as pd
        df = pd.DataFrame(comparison).T
        df.columns = ["Before (%)", "After (%)", "Change (%)"]
        st.dataframe(df.style.format("{:.2f}").background_gradient(
            subset=["Change (%)"], cmap="RdYlGn", vmin=-10, vmax=10
        ), use_container_width=True)

    # Clean up temp file
    try:
        os.unlink(tmp_path)
    except OSError:
        pass

else:
    # Placeholder state
    st.info("👆 Upload a satellite image to get started.")
    st.markdown("""
    <div style="text-align:center; padding: 3rem; color: #808090;">
        <h2 style="color:#606080;">How it works</h2>
        <p style="font-size:1.1rem; max-width:600px; margin:auto;">
            1. Upload a satellite/aerial image<br>
            2. Select a model architecture<br>
            3. View the segmentation mask and urban statistics<br>
            4. Download results or compare with another image
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#606080; font-size:0.85rem;'>"
    "Satellite Segmentation for Urban Planning  •  Powered by PyTorch & Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
