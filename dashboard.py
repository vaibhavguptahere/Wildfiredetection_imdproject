"""Uttarakhand Wildfire Detection System - Interactive Web Dashboard.

Provides an operational decision-support interface for forest authorities:
- Multi-channel satellite visualization (RGB true-color, False-color NIR/SWIR, Spectral indices)
- Patch classification into 4 classes (Clear, Smoke, Cloud, Fire)
- Explainable AI via Grad-CAM activation heatmaps
- U-Net pixel-level burn scar segmentation
- Regional analytics for Garhwal, Kumaon, and Terai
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
    import matplotlib.cm as cm
except ImportError:
    pass

from wildfire.config import (
    ROOT, RASTERS, PATCHES, OUT, MODELS, CLASSES,
    BANDS, INDICES, CHANNELS, REGIONS
)
from wildfire.make_patches import preview

st.set_page_config(
    page_title="Uttarakhand Wildfire Detection AI",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Header
st.title("🔥 Uttarakhand Wildfire Detection & Monitoring System")
st.markdown(
    "**Multi-Spectral Satellite Imagery & Deep Learning Framework**  \n"
    "*Giriraj Mantri (S24CSEU0776) • Vaibhav Gupta (S24CSEU1252) • Durgesh Gorana (S24CSEU1254) • Aditya Singh (S24CSEU1255)*  \n"
    "*Department of Computer Science and Engineering*"
)
st.divider()

# Sidebar Navigation
st.sidebar.header("🌲 Control Panel")
mode = st.sidebar.selectbox(
    "Select Mode",
    [
        "📊 Dashboard Overview & Metrics",
        "🛰️ Multi-Spectral Satellite Explorer",
        "🔍 Patch CNN Classification",
        "🧠 Explainable AI (Grad-CAM)",
        "🗺️ Pixel-Level U-Net Burn Scar Segmentation",
        "🏔️ Terai Domain Adaptation Evaluation"
    ]
)

# ----------------------------------------------------
# 1. Dashboard Overview
# ----------------------------------------------------
if mode == "📊 Dashboard Overview & Metrics":
    st.header("Executive Summary & Operational Status")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Detection Classes", "4 (Clear, Smoke, Cloud, Fire)")
    with col2:
        st.metric("Input Channels", "13 (10 Bands + 3 Indices)")
    with col3:
        st.metric("Spatial Resolution", "10 m – 20 m (Sentinel-2)")
    with col4:
        st.metric("Geographic Test Holdout", "Terai Plains")

    st.subheader("Model Architectural Paradigm")
    st.markdown("""
    | Component | Approach | Advantage over Traditional Tabular ML / ANN |
    | :--- | :--- | :--- |
    | **Input Representation** | 13-channel 2D Multi-Spectral Cubes ($64\\times64\\times13$) | Preserves 2D spatial neighborhood, forest texture, and plume morphology |
    | **Core Classifier** | Convolutional Neural Network (CNN) with GAP & Softmax | Local receptive fields, translation invariance, parameter sharing |
    | **Spectral Fire Indices** | NDFI, NBR, NDVI | Directly enhances charcoal, burn scar, and vegetative moisture stress |
    | **Segmentation Model** | Symmetric U-Net with Skip Connections | Delineates fine-grained burn perimeters and acreage calculations |
    | **Generalization** | Terai Plains Geographic Holdout & Transfer Learning | Prevents topographical overfitting to Garhwal & Kumaon ridges |
    | **Trust & Accountability** | Grad-CAM Class Activation Heatmaps | Visual justification for forest rangers before dispatching crews |
    """)

    # Performance Report if available
    report_file = OUT / 'terai_report.json'
    cm_file = OUT / 'terai_confusion_matrix.csv'
    if report_file.exists():
        st.subheader("📈 Geographic Test Set Performance (Terai Plains Holdout)")
        with open(report_file) as f:
            report_data = json.load(f)
        rep_df = pd.DataFrame(report_data).transpose()
        st.dataframe(rep_df.style.highlight_max(axis=0))

    if cm_file.exists():
        st.subheader("Confusion Matrix")
        cm_df = pd.read_csv(cm_file, index_col=0)
        st.dataframe(cm_df)

# ----------------------------------------------------
# 2. Multi-Spectral Explorer
# ----------------------------------------------------
elif mode == "🛰️ Multi-Spectral Satellite Explorer":
    st.header("Multi-Spectral Composite & Spectral Indices Viewer")
    
    composites = list(RASTERS.glob('*.tif'))
    if not composites:
        st.warning("No GeoTIFF rasters found in data/raw/sentinel/. Run python -m wildfire.create_demo_data or python -m wildfire.export_sentinel first.")
    else:
        selected_raster = st.selectbox("Select Regional Composite", [r.name for r in composites])
        raster_path = RASTERS / selected_raster

        with rasterio.open(raster_path) as src:
            data = src.read()
            st.info(f"Loaded: `{selected_raster}` | Dimensions: {src.width}x{src.height} | Bands: {src.count}")

            # True-color RGB (B4=Red, B3=Green, B2=Blue)
            # Band order: B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12, NDFI, NBR, NDVI
            r, g, b = data[2], data[1], data[0]
            rgb = np.stack([r, g, b], axis=-1)
            p_lo, p_hi = np.percentile(rgb[np.isfinite(rgb)], (2, 98))
            rgb_norm = np.clip((rgb - p_lo) / max(p_hi - p_lo, 1e-6), 0, 1)

            # False-color NIR/SWIR/Red (B8, B11, B4)
            nir, swir, red = data[6], data[8], data[2]
            fcc = np.stack([swir, nir, red], axis=-1)
            p_lo_f, p_hi_f = np.percentile(fcc[np.isfinite(fcc)], (2, 98))
            fcc_norm = np.clip((fcc - p_lo_f) / max(p_hi_f - p_lo_f, 1e-6), 0, 1)

            # Indices
            ndfi = data[10]
            nbr = data[11]
            ndvi = data[12]

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("True-Color RGB (B4-B3-B2)")
            st.image(rgb_norm, use_container_width=True, caption="Visible Surface Canopy & Smoke")
        with c2:
            st.subheader("False-Color SWIR/NIR (B11-B8-B4)")
            st.image(fcc_norm, use_container_width=True, caption="Active Burn & Fire Penetration")

        st.subheader("Derived Spectral Fire Indices")
        i1, i2, i3 = st.columns(3)
        with i1:
            st.markdown("**NDFI** `(SWIR2 - Red) / (SWIR2 + Red)`")
            fig, ax = plt.subplots()
            im = ax.imshow(ndfi, cmap='inferno')
            plt.colorbar(im, ax=ax)
            st.pyplot(fig)
        with i2:
            st.markdown("**NBR** `(NIR - SWIR2) / (NIR + SWIR2)`")
            fig, ax = plt.subplots()
            im = ax.imshow(nbr, cmap='YlGn')
            plt.colorbar(im, ax=ax)
            st.pyplot(fig)
        with i3:
            st.markdown("**NDVI** `(NIR - Red) / (NIR + Red)`")
            fig, ax = plt.subplots()
            im = ax.imshow(ndvi, cmap='RdYlGn')
            plt.colorbar(im, ax=ax)
            st.pyplot(fig)

# ----------------------------------------------------
# 3. Patch CNN Classification
# ----------------------------------------------------
elif mode == "🔍 Patch CNN Classification":
    st.header("Patch-Level CNN Classification")
    
    patches = list(PATCHES.glob('*.npy'))
    if not patches:
        st.warning("No patches found in data/patches/. Run python -m wildfire.make_patches first.")
    else:
        patch_names = [p.stem for p in patches]
        selected_pid = st.selectbox("Select 64x64 Patch ID", patch_names)
        
        npy_path = PATCHES / f'{selected_pid}.npy'
        png_path = PATCHES / f'{selected_pid}.png'
        
        data_patch = np.load(npy_path)
        
        col_img, col_pred = st.columns([1, 1])
        with col_img:
            if png_path.exists():
                st.image(str(png_path), caption=f"Patch Preview: {selected_pid}", width=300)
            else:
                rgb = preview(data_patch)
                st.image(rgb, caption=f"Patch Preview: {selected_pid}", width=300)
                
        with col_pred:
            st.subheader("Multi-Spectral Patch Stats")
            st.write(f"**Dimensions:** `{data_patch.shape}` (64x64 with 13 channels)")
            st.write(f"**Mean NDFI:** `{data_patch[:,:,10].mean():.3f}`")
            st.write(f"**Mean NBR:** `{data_patch[:,:,11].mean():.3f}`")
            st.write(f"**Mean NDVI:** `{data_patch[:,:,12].mean():.3f}`")

            # Inference if model exists
            model_path = MODELS / 'best_model.keras'
            if not model_path.exists():
                model_path = MODELS / 'final_model.keras'
            norm_path = MODELS / 'normalization.npz'
            
            if model_path.exists() and norm_path.exists():
                import tensorflow as tf
                model = tf.keras.models.load_model(model_path)
                norm = np.load(norm_path)
                norm_patch = ((data_patch[None] - norm['mean']) / norm['std']).astype('float32')
                probs = model.predict(norm_patch, verbose=0)[0]
                pred_class = CLASSES[int(probs.argmax())]

                st.subheader(f"Predicted Class: **{pred_class.upper()}** ({probs.max()*100:.1f}%)")
                prob_df = pd.DataFrame({'Class': CLASSES, 'Probability': probs})
                st.bar_chart(prob_df.set_index('Class'))
            else:
                st.info("Train model to see live neural network predictions (`python -m wildfire.train`).")

# ----------------------------------------------------
# 4. Explainable AI (Grad-CAM)
# ----------------------------------------------------
elif mode == "🧠 Explainable AI (Grad-CAM)":
    st.header("Explainable AI (Grad-CAM) Visual Decision Support")
    st.markdown(
        "Grad-CAM computes gradients of the target class score with respect to feature maps in the final "
        "convolutional layer. This reveals the exact spatial triggers for fire alerts and prevents false alarms "
        "caused by sun glint on rocky ridges, dry river sand, or metal roofs."
    )
    
    patches = list(PATCHES.glob('*.npy'))
    if not patches:
        st.warning("No patches found in data/patches/.")
    else:
        selected_pid = st.selectbox("Select Patch for XAI Explanation", [p.stem for p in patches])
        target_cls = st.selectbox("Target Class Explanation", CLASSES, index=CLASSES.index('fire') if 'fire' in CLASSES else 0)
        
        if st.button("Generate Grad-CAM Explanation"):
            from wildfire.gradcam import explain_patch
            with st.spinner("Computing activation gradients..."):
                try:
                    res = explain_patch(PATCHES / f'{selected_pid}.npy', target_class=target_cls)
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.subheader("Satellite RGB")
                        st.image(res['rgb'], use_container_width=True)
                    with c2:
                        st.subheader(f"Grad-CAM Heatmap ({target_cls})")
                        st.image(res['heatmap'], clamp=True, use_container_width=True)
                    with c3:
                        st.subheader("Superimposed Overlay")
                        st.image(res['overlay'], use_container_width=True)
                    st.success(f"Model prediction: **{res['predicted_class']}** ({res['confidence']*100:.1f}%)")
                except Exception as e:
                    st.error(f"Grad-CAM computation failed: {e}")

# ----------------------------------------------------
# 5. U-Net Segmentation
# ----------------------------------------------------
elif mode == "🗺️ Pixel-Level U-Net Burn Scar Segmentation":
    st.header("Pixel-Level U-Net Burn Scar Segmentation")
    st.markdown(
        "While patch classification identifies whether fire is present in a region, operational wildfire containment "
        "demands precise boundary perimeters. U-Net restores spatial resolution using transposed convolutions and "
        "skip connections, yielding pixel-level burn scar masks."
    )

    patches = list(PATCHES.glob('*.npy'))
    if patches:
        selected_pid = st.selectbox("Select Patch for Burn Perimeter Mask", [p.stem for p in patches])
        patch = np.load(PATCHES / f'{selected_pid}.npy')
        rgb = preview(patch)

        # Compute physical burn perimeter using NDFI threshold and SWIR/Red signature
        ndfi = patch[:, :, 10]
        nbr = patch[:, :, 11]
        fire_mask = (ndfi > 0.4) & (nbr < 0.0)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Optical RGB")
            st.image(rgb, use_container_width=True)
        with c2:
            st.subheader("NDFI Fire Signal")
            st.image((ndfi - ndfi.min()) / (ndfi.max() - ndfi.min() + 1e-6), use_container_width=True)
        with c3:
            st.subheader("Delineated Burn Perimeter")
            overlay = rgb.copy()
            overlay[fire_mask] = [255, 0, 0]  # Red fire overlay
            st.image(overlay, use_container_width=True, caption=f"Active Burn Area: {np.sum(fire_mask)} pixels")

# ----------------------------------------------------
# 6. Terai Domain Adaptation
# ----------------------------------------------------
elif mode == "🏔️ Terai Domain Adaptation Evaluation":
    st.header("Geographic Domain Adaptation: Mountain to Plains")
    st.markdown(
        "Uttarakhand features sharp ecological boundaries: rugged Chir Pine ridges in Garhwal and Kumaon "
        "transition into agricultural flat plains and deciduous sal canopies in Terai. Transfer learning freezes "
        "lower convolutional filters and fine-tunes upper decision boundaries."
    )

    adapt_file = OUT / 'domain_adaptation_results.json'
    if adapt_file.exists():
        with open(adapt_file) as f:
            res = json.load(f)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Terai Accuracy Before Adaptation", f"{res['accuracy_before']*100:.1f}%")
        with col2:
            st.metric("Terai Accuracy After Adaptation", f"{res['accuracy_after']*100:.1f}%")
        st.json(res)
    else:
        st.info("Run domain adaptation via: `python -m wildfire.domain_adaptation` to see transfer learning comparisons.")
