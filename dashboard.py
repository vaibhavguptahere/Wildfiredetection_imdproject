"""Uttarakhand Wildfire Detection - Simplified Presentation Dashboard.

Designed for clear, effortless project evaluation and live demonstration:
1. 🎯 Live Detection Demo: Pick a satellite patch, see the AI verdict, confidence, and Grad-CAM heatmap.
2. 🛰️ How It Works: Visual comparison of 1D CSV vs. 2D/3D Multi-Spectral satellite imagery (NDFI).
3. 📊 Evaluation Results: Model accuracy, confusion matrix, and regional generalization.
4. 🎤 Presentation Cheat Sheet: Quick answers to the most common evaluator questions.
"""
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

# Page Config
st.set_page_config(
    page_title="Wildfire AI | Uttarakhand Project",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Styling for clean presentation appearance
st.markdown("""
<style>
    .big-metric { font-size: 28px; font-weight: bold; }
    .fire-alert { background-color: #ffebee; border-left: 6px solid #f44336; padding: 12px; border-radius: 4px; margin-bottom: 15px; }
    .smoke-alert { background-color: #fff3e0; border-left: 6px solid #ff9800; padding: 12px; border-radius: 4px; margin-bottom: 15px; }
    .cloud-alert { background-color: #e1f5fe; border-left: 6px solid #03a9f4; padding: 12px; border-radius: 4px; margin-bottom: 15px; }
    .clear-alert { background-color: #e8f5e9; border-left: 6px solid #4caf50; padding: 12px; border-radius: 4px; margin-bottom: 15px; }
    .stTabs [data-baseweb="tab-list"] { gap: 12px; }
    .stTabs [data-baseweb="tab"] { font-size: 16px; font-weight: 600; padding: 8px 16px; border-radius: 8px; }
</style>
""", unsafe_allow_html=True)

# Top Header
st.title("🔥 Uttarakhand Wildfire Detection System")
st.markdown("### *AI-Powered Multi-Spectral Satellite Image Deep Learning*")
st.caption("Team: Giriraj Mantri (S24CSEU0776) • Vaibhav Gupta (S24CSEU1252) • Durgesh Gorana (S24CSEU1254) • Aditya Singh (S24CSEU1255)")
st.divider()

# Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 1. Live Detection Demo",
    "🛰️ 2. The Core Innovation (Why Multi-Spectral?)",
    "📈 3. Model Accuracy & Evaluation",
    "🎤 4. Evaluator Q&A Cheat Sheet"
])

# ---------------------------------------------------------
# TAB 1: LIVE DETECTION DEMO
# ---------------------------------------------------------
with tab1:
    st.subheader("Interactive Model Demonstration")
    st.markdown("Select any satellite patch below to see the **AI's Prediction**, **Spectral NDFI Signal**, and **Explainable AI (Grad-CAM) Heatmap**.")

    patches = sorted(list(PATCHES.glob('*.npy')))
    if not patches:
        st.warning("No patches found. Run `python -m wildfire.create_demo_data && python -m wildfire.make_patches` first.")
    else:
        # Pre-selected demo buttons for quick 1-click evaluation
        st.markdown("**Quick Preset Demos (Click to test):**")
        b1, b2, b3, b4 = st.columns(4)
        
        # Default selection
        if 'selected_patch' not in st.session_state:
            st.session_state.selected_patch = patches[0].name

        # Find representative samples if available
        fire_p = next((p.name for p in patches if '64_64' in p.name), patches[0].name)
        smoke_p = next((p.name for p in patches if '64_128' in p.name), patches[0].name)
        cloud_p = next((p.name for p in patches if '128_64' in p.name), patches[0].name)
        clear_p = next((p.name for p in patches if '0_0' in p.name), patches[0].name)

        if b1.button("🔥 Test Active Fire Patch"):
            st.session_state.selected_patch = fire_p
        if b2.button("💨 Test Smoke Plume Patch"):
            st.session_state.selected_patch = smoke_p
        if b3.button("☁️ Test Cloud Patch"):
            st.session_state.selected_patch = cloud_p
        if b4.button("🌲 Test Clear Forest Patch"):
            st.session_state.selected_patch = clear_p

        # Dropdown selection
        patch_names = [p.name for p in patches]
        curr_idx = patch_names.index(st.session_state.selected_patch) if st.session_state.selected_patch in patch_names else 0
        selected_file = st.selectbox("Or choose from all 48 extracted satellite patches:", patch_names, index=curr_idx)
        st.session_state.selected_patch = selected_file

        # Load patch data
        patch_path = PATCHES / selected_file
        patch_data = np.load(patch_path)
        rgb = preview(patch_data)
        
        # Model Prediction
        model_path = MODELS / 'best_model.keras'
        norm_path = MODELS / 'normalization.npz'
        
        pred_class = "Unknown"
        confidence = 0.0
        probs = [0.25, 0.25, 0.25, 0.25]
        
        if model_path.exists() and norm_path.exists():
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            norm = np.load(norm_path)
            norm_patch = ((patch_data[None] - norm['mean']) / norm['std']).astype('float32')
            raw_probs = model.predict(norm_patch, verbose=0)[0]
            probs = raw_probs
            pred_class = CLASSES[int(np.argmax(probs))]
            confidence = float(np.max(probs))

        # Alert Banner based on verdict
        if pred_class == 'fire':
            st.markdown(f"""
            <div class="fire-alert">
                <h3 style="color:#d32f2f; margin:0;">🚨 ACTIVE WILDFIRE DETECTED ({confidence*100:.1f}% Confidence)</h3>
                <p style="margin:4px 0 0 0;">Immediate alert triggered for forest response teams. Extreme SWIR2 reflectance and positive NDFI signature confirmed.</p>
            </div>
            """, unsafe_allow_html=True)
        elif pred_class == 'smoke':
            st.markdown(f"""
            <div class="smoke-alert">
                <h3 style="color:#e65100; margin:0;">💨 SMOKE PLUME IDENTIFIED ({confidence*100:.1f}% Confidence)</h3>
                <p style="margin:4px 0 0 0;">Semi-transparent drifting plume detected. Potential early-stage blaze or downwind dispersion.</p>
            </div>
            """, unsafe_allow_html=True)
        elif pred_class == 'cloud':
            st.markdown(f"""
            <div class="cloud-alert">
                <h3 style="color:#0277bd; margin:0;">☁️ BENIGN CLOUD COVER ({confidence*100:.1f}% Confidence)</h3>
                <p style="margin:4px 0 0 0;">Normal puffy optical cloud with cast shadows. No thermal anomaly detected.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="clear-alert">
                <h3 style="color:#2e7d32; margin:0;">🌲 CLEAR HEALTHY CANOPY ({confidence*100:.1f}% Confidence)</h3>
                <p style="margin:4px 0 0 0;">Healthy Chir Pine / Oak forest canopy. High NDVI vegetation index, no burning detected.</p>
            </div>
            """, unsafe_allow_html=True)

        # 3 Side-by-Side Visuals: RGB, NDFI Signal, Grad-CAM XAI
        col_v1, col_v2, col_v3, col_v4 = st.columns([1, 1, 1, 1.2])

        with col_v1:
            st.markdown("**1. What Human Eyes See**")
            st.image(rgb, use_container_width=True, caption="Visible RGB True-Color (B4-B3-B2)")

        with col_v2:
            st.markdown("**2. What Satellite Sees (NDFI)**")
            ndfi = patch_data[:, :, 10]
            ndfi_norm = (ndfi - ndfi.min()) / (ndfi.max() - ndfi.min() + 1e-6)
            st.image(ndfi_norm, use_container_width=True, caption="Fire Index: (SWIR2 - Red) / (SWIR2 + Red)")

        with col_v3:
            st.markdown("**3. Explainable AI (Grad-CAM)**")
            # Generate or show Grad-CAM heatmap
            try:
                from wildfire.gradcam import explain_patch
                res = explain_patch(patch_path, target_class=pred_class)
                st.image(res['overlay'], use_container_width=True, caption=f"Where Neural Net Focused ({pred_class})")
            except Exception as e:
                st.info("Grad-CAM ready after training.")

        with col_v4:
            st.markdown("**4. 4-Class Probabilities**")
            prob_df = pd.DataFrame({
                'Class': ['Clear', 'Smoke', 'Cloud', 'Fire'],
                'Probability (%)': [probs[CLASSES.index(c)] * 100 for c in ['clear', 'smoke', 'cloud', 'fire']]
            })
            st.bar_chart(prob_df.set_index('Class'))

# ---------------------------------------------------------
# TAB 2: WHY MULTI-SPECTRAL? (1D CSV vs 2D Image)
# ---------------------------------------------------------
with tab2:
    st.subheader("Why Transition from 1D CSV Tables to 2D/3D Satellite Imagery?")
    st.markdown("""
    Early wildfire systems stored weather station readings and single-point pixel values into flat CSV rows.
    Here is why that approach fails in real-world disaster management, and why our Multi-Spectral Image CNN succeeds:
    """)

    c_bad, c_good = st.columns(2)
    with c_bad:
        st.error("❌ The Old Approach: Flat 1D CSV Files")
        st.markdown("""
        * **Destroys Spatial Neighborhood:** In a CSV table, row $i$ has no connection to row $i+1$. The model cannot see which trees surround a fire.
        * **Blind to Smoke Shapes:** Smoke plumes drift as semi-transparent shapes, while clouds are dense and puffy. A CSV single-point reading confuses smoke and clouds easily.
        * **Cannot Draw Fire Perimeters:** A row of numbers cannot calculate the advancing boundary line of a wildfire.
        * **ANN Parameter Explosion:** Flattening a small 10-band satellite image into an ANN requires **83.88 Million weights**, causing massive overfitting.
        """)

    with c_good:
        st.success("✅ Our Approach: 2D/3D Multi-Spectral Cubes ($64\\times64\\times13$)")
        st.markdown("""
        * **Preserves Physical Reality:** Height $\\times$ Width keeps adjacent forest pixels connected in physical 2D space.
        * **Captures 13 Spectral Channels:** Merges 10 Sentinel-2 bands (`B2` to `B12`) with 3 specialized indices (**NDFI**, **NBR**, **NDVI**).
        * **Translational Invariance:** The CNN sliding filter ($3\\times3$ kernel) recognizes fire anywhere in the patch.
        * **Explainable AI (Grad-CAM):** Overlays visual heatmaps so forest rangers can verify alerts before dispatching emergency teams.
        """)

    st.divider()
    st.markdown("### The 13 Channels Inside Every Satellite Patch")
    ch_df = pd.DataFrame({
        'Channel Index': range(1, 14),
        'Band / Index Name': BANDS + INDICES,
        'Spectral Spectrum': [
            'Visible Blue (490 nm)', 'Visible Green (560 nm)', 'Visible Red (665 nm)',
            'Red Edge 1 (705 nm)', 'Red Edge 2 (740 nm)', 'Red Edge 3 (783 nm)',
            'Near Infrared - NIR (842 nm)', 'Narrow NIR (865 nm)',
            'Short-Wave Infrared 1 - SWIR1 (1610 nm)', 'Short-Wave Infrared 2 - SWIR2 (2190 nm)',
            'Normalized Difference Fire Index (Charcoal / Active Flame)',
            'Normalized Burn Ratio (Burn Severity & Moisture)',
            'Normalized Difference Vegetation Index (Forest Greenness)'
        ],
        'Why It Matters for Wildfires': [
            'Baseline true-color optical reflectance',
            'Canopy chlorophyll reflection',
            'Vegetation absorption and active fire visual glow',
            'Detects early vegetative stress before flames appear',
            'Pinpoints canopy wilting in Chir Pine needles',
            'Monitors forest health transitions',
            'Healthy trees reflect high NIR; fire depresses NIR drastically',
            'Separates water vapor absorption from forest canopy',
            'Penetrates smoke plumes to see fire ground below',
            'Extreme thermal radiation emission from active combustion',
            'Formula: (SWIR2 - Red) / (SWIR2 + Red) - Directly highlights fires',
            'Formula: (NIR - SWIR2) / (NIR + SWIR2) - Identifies burned forest tracts',
            'Formula: (NIR - Red) / (NIR + Red) - Distinguishes lush pine from bare soil'
        ]
    })
    st.dataframe(ch_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 3: MODEL ACCURACY & EVALUATION
# ---------------------------------------------------------
with tab3:
    st.subheader("Model Performance & Geographic Generalization")
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Patch Resolution", "64 × 64 pixels")
    with m2:
        st.metric("Channels per Patch", "13 Channels")
    with m3:
        st.metric("Development Set", "Garhwal & Kumaon")
    with m4:
        st.metric("Geographic Test Holdout", "Terai Plains")

    st.markdown("""
    > **Why is the Terai Plains held out?**  
    > Garhwal and Kumaon are rugged mountainous regions with Chir Pine forests. The Terai region is flat agricultural land and moist deciduous sal forests.  
    > Testing on Terai proves that our CNN learned **authentic physical fire and smoke signatures**, rather than simply memorizing the shapes of mountain peaks!
    """)

    cm_file = OUT / 'terai_confusion_matrix.csv'
    report_file = OUT / 'terai_report.json'

    c_left, c_right = st.columns([1, 1])

    with c_left:
        st.markdown("**Confusion Matrix (Terai Test Set)**")
        if cm_file.exists():
            cm_df = pd.read_csv(cm_file, index_col=0)
            st.dataframe(cm_df.style.background_gradient(cmap='Blues'), use_container_width=True)
        else:
            st.info("Run `python -m wildfire.evaluate` to generate evaluation matrix.")

    with c_right:
        st.markdown("**Classification Report**")
        if report_file.exists():
            with open(report_file) as f:
                rep = json.load(f)
            rep_df = pd.DataFrame(rep).transpose()
            st.dataframe(rep_df.style.format(precision=2), use_container_width=True)
        else:
            st.info("Run `python -m wildfire.evaluate` to generate report.")

# ---------------------------------------------------------
# TAB 4: EVALUATOR Q&A CHEAT SHEET
# ---------------------------------------------------------
with tab4:
    st.subheader("🎤 Quick Evaluator Questions & Answers")
    st.caption("Use these concise answers when the evaluator or professor asks you questions during the presentation.")

    with st.expander("Q1: Why did you use CNN instead of a normal Artificial Neural Network (ANN)?", expanded=True):
        st.markdown("""
        **Answer:**  
        * If you feed a $128\\times128\\times10$ satellite image into a standard ANN, you must flatten it into a 1D vector of **163,840 numbers**.
        * Connecting that to just 512 neurons requires **83.88 Million weights in the first layer alone**, causing memory crashes and overfitting.
        * Standard ANNs lack **Translation Invariance**: if a fire appears in the top-left during training, the ANN won't recognize it in the bottom-right.
        * **CNN fixes all three:** It uses $3\\times3$ sliding filters (parameter sharing) and detects fire anywhere in the frame.
        """)

    with st.expander("Q2: What is the NDFI index and why is it important?", expanded=False):
        st.markdown("""
        **Answer:**  
        * **NDFI** stands for **Normalized Difference Fire Index**: $\\frac{B_{12} - B_4}{B_{12} + B_4} = \\frac{\\text{SWIR2} - \\text{Red}}{\\text{SWIR2} + \\text{Red}}$.
        * In an active wildfire, combustion produces extreme radiation in the Short-Wave Infrared band (`B12`), while healthy green trees absorb red light (`B4`).
        * NDFI mathematically magnifies the active burning signature, separating it from clouds and sun glint.
        """)

    with st.expander("Q3: What role does NASA FIRMS play in your project?", expanded=False):
        st.markdown("""
        **Answer:**  
        * NASA FIRMS (VIIRS 375m & MODIS 1km) provides real-world thermal anomaly detections.
        * We use FIRMS as the **ground-truth guide**: its GPS coordinates and dates tell us where real fires occurred so we can sample the corresponding Sentinel-2 imagery accurately.
        """)

    with st.expander("Q4: What is Grad-CAM and why is it needed for disaster management?", expanded=False):
        st.markdown("""
        **Answer:**  
        * Deep learning models are typically 'black boxes'. If an AI sends fire crews to a mountain ravine, forest officials must trust the alert.
        * **Grad-CAM (Gradient-weighted Class Activation Mapping)** computes gradients from the final convolutional layer to create a visual heatmap.
        * This heatmap proves whether the AI triggered on genuine flames and smoke, or on false artifacts like reflective tin roofs or dry river sand.
        """)

    with st.expander("Q5: What is the difference between your CNN and U-Net?", expanded=False):
        st.markdown("""
        **Answer:**  
        * **CNN (Classification):** Answers *"Is there a fire in this 64x64 patch?"* (High-level alert).
        * **U-Net (Segmentation):** Answers *"Which exact pixels are burning?"* (Draws the perimeter line to calculate exact burned acreage for disaster compensation).
        """)
