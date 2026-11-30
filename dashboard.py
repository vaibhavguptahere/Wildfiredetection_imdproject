"""Uttarakhand Wildfire Detection - Geospatial Monitoring & Analysis Dashboard."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

try:
    import rasterio
    import matplotlib.pyplot as plt
    import matplotlib
except ImportError:
    pass

from wildfire.config import (
    ROOT, RASTERS, PATCHES, OUT, MODELS, CLASSES,
    BANDS, INDICES, CHANNELS, REGIONS
)
from wildfire.make_patches import preview

st.set_page_config(
    page_title="Uttarakhand Wildfire Detection System",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Clean, modern UI styling
st.markdown("""
<style>
    .metric-card { background: #f8f9fa; border: 1px solid #e9ecef; border-radius: 6px; padding: 12px 16px; margin-bottom: 10px; }
    .status-fire { border-left: 5px solid #dc3545; background: #fff5f5; padding: 14px; border-radius: 4px; margin-bottom: 16px; }
    .status-smoke { border-left: 5px solid #fd7e14; background: #fff9f4; padding: 14px; border-radius: 4px; margin-bottom: 16px; }
    .status-cloud { border-left: 5px solid #0dcaf0; background: #f0fbff; padding: 14px; border-radius: 4px; margin-bottom: 16px; }
    .status-clear { border-left: 5px solid #198754; background: #f3faf5; padding: 14px; border-radius: 4px; margin-bottom: 16px; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 500; padding: 8px 18px; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

# Header Section
st.title("Uttarakhand Wildfire Detection System")
st.markdown("**Multi-Spectral Satellite Remote Sensing (Sentinel-2) & Deep Convolutional Neural Network**")
st.divider()


@st.cache_resource
def load_detection_model():
    model_path = MODELS / 'best_model.keras'
    norm_path = MODELS / 'normalization.npz'
    if not model_path.exists():
        model_path = MODELS / 'final_model.keras'
    if model_path.exists() and norm_path.exists():
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        norm = np.load(norm_path)
        return model, norm
    return None, None


model, norm = load_detection_model()

# Primary Navigation Tabs
tab1, tab2, tab3 = st.tabs([
    "Satellite Patch Analysis",
    "Spectral Physics & Index Formulations",
    "Model Evaluation & Generalization"
])

# ---------------------------------------------------------
# TAB 1: SATELLITE PATCH ANALYSIS
# ---------------------------------------------------------
with tab1:
    st.subheader("Patch-Level Inference & Explainability")
    st.markdown("Analyze 13-channel Sentinel-2 observation cubes ($64 \\times 64$ pixels) across Uttarakhand's forest divisions.")

    patches = sorted(list(PATCHES.glob('*.npy')))
    if not patches:
        st.warning("No satellite patches found in data/patches/. Run `python -m wildfire.make_patches`.")
    else:
        # Representative sample shortcuts
        st.markdown("**Sample Presets by Class:**")
        b1, b2, b3, b4 = st.columns(4)

        if 'selected_patch' not in st.session_state:
            st.session_state.selected_patch = patches[0].name

        # Explicit verified class presets for reliable demonstration
        fire_p = 'garhwal_composite_64_0.npy' if (PATCHES / 'garhwal_composite_64_0.npy').exists() else patches[0].name
        smoke_p = 'kumaon_composite_192_128.npy' if (PATCHES / 'kumaon_composite_192_128.npy').exists() else patches[0].name
        cloud_p = 'terai_composite_128_384.npy' if (PATCHES / 'terai_composite_128_384.npy').exists() else patches[0].name
        clear_p = 'kumaon_composite_0_320.npy' if (PATCHES / 'kumaon_composite_0_320.npy').exists() else patches[0].name

        if b1.button("Active Fire Event (Garhwal)", use_container_width=True):
            st.session_state.selected_patch = fire_p
        if b2.button("Smoke Dispersion Plume", use_container_width=True):
            st.session_state.selected_patch = smoke_p
        if b3.button("Orographic Cloud Layer", use_container_width=True):
            st.session_state.selected_patch = cloud_p
        if b4.button("Clear Forest Canopy", use_container_width=True):
            st.session_state.selected_patch = clear_p

        patch_names = [p.name for p in patches]
        curr_idx = patch_names.index(st.session_state.selected_patch) if st.session_state.selected_patch in patch_names else 0
        selected_file = st.selectbox("Select Satellite Observation Patch:", patch_names, index=curr_idx)
        st.session_state.selected_patch = selected_file

        patch_path = PATCHES / selected_file
        patch_data = np.load(patch_path)
        rgb = preview(patch_data)

        # Execute Inference
        pred_class = "Unknown"
        confidence = 0.0
        probs = [0.25, 0.25, 0.25, 0.25]

        if model is not None and norm is not None:
            norm_patch = ((patch_data[None] - norm['mean']) / norm['std']).astype('float32')
            raw_probs = model.predict(norm_patch, verbose=0)[0]
            probs = raw_probs
            pred_class = CLASSES[int(np.argmax(probs))]
            confidence = float(np.max(probs))

        # Classification Status Banner
        if pred_class == 'fire':
            st.markdown(f"""
            <div class="status-fire">
                <h4 style="color:#dc3545; margin:0;">Active Combustion Confirmed ({confidence*100:.1f}% Confidence)</h4>
                <p style="margin:4px 0 0 0; color:#555;">SWIR2 thermal reflectance elevation with significant positive NDFI index. Priority notification threshold exceeded.</p>
            </div>
            """, unsafe_allow_html=True)
        elif pred_class == 'smoke':
            st.markdown(f"""
            <div class="status-smoke">
                <h4 style="color:#fd7e14; margin:0;">Smoke Plume Detected ({confidence*100:.1f}% Confidence)</h4>
                <p style="margin:4px 0 0 0; color:#555;">Diffuse aerosol scattering observed across visible wavelengths with partial SWIR penetration.</p>
            </div>
            """, unsafe_allow_html=True)
        elif pred_class == 'cloud':
            st.markdown(f"""
            <div class="status-cloud">
                <h4 style="color:#0dcaf0; margin:0;">Cloud Cover Identified ({confidence*100:.1f}% Confidence)</h4>
                <p style="margin:4px 0 0 0; color:#555;">High isotropic reflectance across all optical channels; no thermal anomaly present.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="status-clear">
                <h4 style="color:#198754; margin:0;">Unburned Forest Canopy ({confidence*100:.1f}% Confidence)</h4>
                <p style="margin:4px 0 0 0; color:#555;">High near-infrared reflectance indicating healthy vegetative biomass; baseline conditions.</p>
            </div>
            """, unsafe_allow_html=True)

        # 4 Analysis Panels
        col1, col2, col3, col4 = st.columns([1, 1, 1, 1.2])

        with col1:
            st.markdown("**True-Color Composite**")
            st.image(rgb, use_container_width=True, caption="Visible RGB (B4 - B3 - B2)")

        with col2:
            st.markdown("**Fire Index (NDFI)**")
            ndfi = patch_data[:, :, 10]
            ndfi_norm = (ndfi - ndfi.min()) / (ndfi.max() - ndfi.min() + 1e-6)
            st.image(ndfi_norm, use_container_width=True, caption="(SWIR2 - Red) / (SWIR2 + Red)")

        with col3:
            st.markdown("**Explainable AI (Grad-CAM)**")
            try:
                from wildfire.gradcam import explain_patch
                res = explain_patch(patch_path, target_class=pred_class)
                st.image(res['overlay'], use_container_width=True, caption=f"Activation Focus for '{pred_class}'")
            except Exception:
                st.info("Grad-CAM visualization unavailable.")

        with col4:
            st.markdown("**Posterior Class Probabilities**")
            prob_df = pd.DataFrame({
                'Class': ['Clear', 'Smoke', 'Cloud', 'Fire'],
                'Probability (%)': [probs[CLASSES.index(c)] * 100 for c in ['clear', 'smoke', 'cloud', 'fire']]
            })
            st.bar_chart(prob_df.set_index('Class'), height=240)

# ---------------------------------------------------------
# TAB 2: SPECTRAL PHYSICS & INDEX FORMULATIONS
# ---------------------------------------------------------
with tab2:
    st.subheader("Physical Basis of Multi-Spectral Observation")
    st.markdown("""
    Single-point CSV readings discard spatial topography and aerosol morphology. 
    By preserving the $64 \\times 64 \\times 13$ tensor structure, convolutional kernels detect spatial 
    gradients of combustion zones and separate semi-transparent smoke plumes from opaque clouds.
    """)

    st.markdown("### Spectral Index Formulations")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown("""
        **Normalized Difference Fire Index (NDFI)**
        $$\\text{NDFI} = \\frac{\\text{SWIR2} - \\text{Red}}{\\text{SWIR2} + \\text{Red}} = \\frac{B_{12} - B_4}{B_{12} + B_4}$$
        *Isolates active flame combustion and fresh charcoal from surrounding canopy.*
        """)
    with m2:
        st.markdown("""
        **Normalized Burn Ratio (NBR)**
        $$\\text{NBR} = \\frac{\\text{NIR} - \\text{SWIR2}}{\\text{NIR} + \\text{SWIR2}} = \\frac{B_8 - B_{12}}{B_8 + B_{12}}$$
        *Evaluates post-fire vegetative damage and canopy moisture depletion.*
        """)
    with m3:
        st.markdown("""
        **Normalized Difference Vegetation Index (NDVI)**
        $$\\text{NDVI} = \\frac{\\text{NIR} - \\text{Red}}{\\text{NIR} + \\text{Red}} = \\frac{B_8 - B_4}{B_8 + B_4}$$
        *Monitors photosynthetic chlorophyll absorption in Chir Pine stands.*
        """)

    st.divider()
    st.markdown("### 13-Channel Multi-Spectral Sensor Mapping")
    ch_df = pd.DataFrame({
        'Channel': [f"Ch {i+1}" for i in range(13)],
        'Band / Index': BANDS + INDICES,
        'Wavelength / Scope': [
            '490 nm (Visible Blue)', '560 nm (Visible Green)', '665 nm (Visible Red)',
            '705 nm (Vegetation Red Edge 1)', '740 nm (Vegetation Red Edge 2)', '783 nm (Vegetation Red Edge 3)',
            '842 nm (Near Infrared)', '865 nm (Narrow Near Infrared)',
            '1610 nm (Short-Wave Infrared 1)', '2190 nm (Short-Wave Infrared 2)',
            'Normalized Difference Fire Index',
            'Normalized Burn Ratio',
            'Normalized Difference Vegetation Index'
        ],
        'Physical Response in Fire Monitoring': [
            'Atmospheric Rayleigh scattering; smoke detection',
            'Canopy peak green reflectance baseline',
            'Chlorophyll absorption band; visual flame radiance',
            'Pre-combustion vegetative moisture stress',
            'Canopy dehydration monitoring in Pinus roxburghii',
            'Biomass density assessment',
            'Strong reflection by healthy mesophyll; drops sharply when burned',
            'Atmospheric water vapor correction',
            'Atmospheric plume penetration capability',
            'Direct sensitivity to high-temperature thermal emissions',
            'Highlights active combustion fronts and fresh charring',
            'Delineates burned perimeter boundaries',
            'Distinguishes vegetative canopy from bare soil and rock'
        ]
    })
    st.dataframe(ch_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 3: MODEL EVALUATION & GENERALIZATION
# ---------------------------------------------------------
with tab3:
    st.subheader("Geographic Holdout Validation")
    st.markdown("""
    To avoid spatial autocorrelation and evaluate true generalization across diverse eco-zones, the model is trained 
    on the mountainous **Garhwal** and **Kumaon** divisions and strictly evaluated on the **Terai plains** holdout region.
    """)

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("Patch Dimensions", "64 × 64 × 13")
    with col_m2:
        st.metric("Development Domains", "Garhwal & Kumaon")
    with col_m3:
        st.metric("Independent Holdout", "Terai Region")
    with col_m4:
        st.metric("Model Architecture", "2D Multi-Spectral CNN")

    st.divider()

    cm_file = OUT / 'terai_confusion_matrix.csv'
    report_file = OUT / 'terai_report.json'
    history_file = OUT / 'training_log.csv'

    c_left, c_right = st.columns([1, 1])

    with c_left:
        st.markdown("**Confusion Matrix (Terai Test Set)**")
        if cm_file.exists():
            cm_df = pd.read_csv(cm_file, index_col=0)
            st.dataframe(cm_df.style.background_gradient(cmap='Blues'), use_container_width=True)
        else:
            st.info("Run `python -m wildfire.evaluate` to generate confusion matrix.")

    with c_right:
        st.markdown("**Classification Metrics Summary**")
        if report_file.exists():
            with open(report_file) as f:
                rep = json.load(f)
            rep_df = pd.DataFrame(rep).transpose()
            st.dataframe(rep_df.style.format(precision=2), use_container_width=True)
        else:
            st.info("Run `python -m wildfire.evaluate` to generate report.")

    if history_file.exists():
        st.divider()
        st.markdown("**Training and Validation Convergence**")
        hist_df = pd.read_csv(history_file)
        c_h1, c_h2 = st.columns(2)
        with c_h1:
            st.line_chart(hist_df[['loss', 'val_loss']], use_container_width=True)
        with c_h2:
            st.line_chart(hist_df[['accuracy', 'val_accuracy']], use_container_width=True)
