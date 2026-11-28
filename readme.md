# Uttarakhand Wildfire Detection System

A multi-spectral satellite deep learning framework for wildfire and smoke detection across the Himalayan ecosystems of Uttarakhand, India.

---

## Authors & Affiliation
* **Giriraj Mantri** (S24CSEU0776)
* **Vaibhav Gupta** (S24CSEU1252)
* **Durgesh Gorana** (S24CSEU1254)
* **Aditya Singh** (S24CSEU1255)  
*Department of Computer Science and Engineering*

---

## 1. Overview and Problem Background

Forest fires present an acute ecological crisis across Uttarakhand's Himalayan forest divisions. The dominance of **Chir Pine (*Pinus roxburghii*)** across altitudes between 1,000 m and 2,000 m results in a dense accumulation of resin-rich, combustible pine needles shedding during the dry pre-monsoon window (March through June). Steep terrain and severe topographic relief accelerate upslope fire propagation, compromising containment efforts in the **Garhwal** and **Kumaon** divisions.

Traditional detection pipelines relying on 1D tabular CSV records or isolated single-point sensor readings fail under real-world monitoring:
1. **Destruction of Spatial Topography:** Flattening pixel coordinates discards spatial neighborhood continuity and flame-front boundaries.
2. **Ambiguity Between Smoke and Clouds:** Point readings cannot distinguish translucent, drifting smoke plumes from dense orographic clouds.
3. **Absence of Delineation:** Tabular approaches provide no mechanism to compute fire perimeters or burn scar severity.

This project transitions wildfire detection to an **end-to-end multi-spectral image deep learning architecture** operating on $64 \times 64 \times 13$ Sentinel-2 observation cubes paired with NASA FIRMS active fire hotspots.

---

## 2. Multi-Spectral Data Specification

Each observation patch comprises 13 aligned channels incorporating 10 Sentinel-2 surface reflectance bands and 3 physically derived indices:

| Channel | Band / Index | Central Wavelength | Physical Application |
| :--- | :--- | :--- | :--- |
| 1 | B2 (Blue) | 490 nm | Aerosol and atmospheric scattering; smoke detection |
| 2 | B3 (Green) | 560 nm | Canopy green reflectance baseline |
| 3 | B4 (Red) | 665 nm | Chlorophyll absorption; visual combustion radiance |
| 4 | B5 (Red Edge 1) | 705 nm | Early vegetation moisture stress |
| 5 | B6 (Red Edge 2) | 740 nm | Canopy dehydration monitoring |
| 6 | B7 (Red Edge 3) | 783 nm | Vegetative biomass density assessment |
| 7 | B8 (NIR) | 842 nm | High reflectance in healthy canopy; sharp drop when burned |
| 8 | B8A (Narrow NIR) | 865 nm | Atmospheric water vapor correction |
| 9 | B11 (SWIR1) | 1610 nm | Smoke plume penetration to ground level |
| 10 | B12 (SWIR2) | 2190 nm | Thermal radiation detection from active combustion |
| 11 | **NDFI** | Derived | Normalized Difference Fire Index (Active fire detection) |
| 12 | **NBR** | Derived | Normalized Burn Ratio (Burn scar severity) |
| 13 | **NDVI** | Derived | Normalized Difference Vegetation Index (Canopy vigor) |

### Mathematical Formulations:
* **Normalized Difference Fire Index (NDFI):**
  $$\text{NDFI} = \frac{\text{SWIR2} - \text{Red}}{\text{SWIR2} + \text{Red}} = \frac{B_{12} - B_4}{B_{12} + B_4}$$
* **Normalized Burn Ratio (NBR):**
  $$\text{NBR} = \frac{\text{NIR} - \text{SWIR2}}{\text{NIR} + \text{SWIR2}} = \frac{B_8 - B_{12}}{B_8 + B_{12}}$$
* **Normalized Difference Vegetation Index (NDVI):**
  $$\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}} = \frac{B_8 - B_4}{B_8 + B_4}$$

---

## 3. Geographic Study Area and Holdout Strategy

To rigorously evaluate regional generalization and prevent spatial autocorrelation:
* **Development Regions (Garhwal & Kumaon):** High-altitude, rugged terrain dominated by *Pinus roxburghii* and mixed pine-oak ecosystems.
* **Geographic Test Holdout (Terai Plains):** Low-altitude plains with moist deciduous sal forests and agricultural land.

Training strictly on mountain divisions and evaluating on the Terai holdout ensures the network learns invariant physical spectral signatures of combustion rather than memorizing local mountain ridge lines.

---

## 4. Deep Learning Architecture

### 2D Multi-Spectral CNN (Classification)
* **Input Tensor:** $64 \times 64 \times 13$
* **Gaussian Noise Regularization:** $\sigma = 0.02$
* **Block 1:** $2 \times$ [Conv2D(32, $3\times3$) $\rightarrow$ BatchNorm $\rightarrow$ ReLU] $\rightarrow$ MaxPool($2\times2$) $\rightarrow$ Dropout(0.15)
* **Block 2:** $2 \times$ [Conv2D(64, $3\times3$) $\rightarrow$ BatchNorm $\rightarrow$ ReLU] $\rightarrow$ MaxPool($2\times2$) $\rightarrow$ Dropout(0.15)
* **Block 3:** $2 \times$ [Conv2D(128, $3\times3$) $\rightarrow$ BatchNorm $\rightarrow$ ReLU] $\rightarrow$ MaxPool($2\times2$) $\rightarrow$ Dropout(0.15)
* **Classification Head:** GlobalAveragePooling2D $\rightarrow$ Dense(128, ReLU) $\rightarrow$ Dropout(0.35) $\rightarrow$ Dense(4, Softmax)
* **Classes:** `clear`, `smoke`, `cloud`, `fire`

### Advanced Research Modules
1. **Explainable AI (Grad-CAM):** Gradient-weighted Class Activation Mapping computes gradients from the final convolutional layer relative to the predicted class score, generating spatial heatmaps to verify focus on flame fronts and smoke dispersal.
2. **Burn Scar Segmentation (U-Net):** Symmetric Encoder-Decoder network with skip connections and Dice loss to delineate pixel-level burn scars ($64 \times 64 \times 1$).
3. **Geographic Domain Adaptation:** Freezes convolutional feature extractors and fine-tunes dense decision layers on local holdout patches to adapt from mountain to plains terrain.

---

## 5. Project Directory Structure

```
.
├── wildfire/
│   ├── __init__.py
│   ├── config.py                 # Regional bboxes, spectral bands, indices, constants
│   ├── download_firms.py         # NASA FIRMS VIIRS active fire hotspot extraction
│   ├── export_sentinel.py        # Earth Engine 13-channel Sentinel-2 composite extraction
│   ├── make_patches.py           # GeoTIFF tiling into 64x64 numpy arrays and previews
│   ├── build_dataset.py          # Train/val/test splits with Terai geographic holdout
│   ├── model.py                  # 2D Multi-spectral CNN architecture
│   ├── train.py                  # Model training with class weighting & scheduling
│   ├── evaluate.py               # Evaluation on Terai test holdout with confusion matrix
│   ├── predict_raster.py         # Sliding-window inference generating GeoJSON detections
│   ├── gradcam.py                # Explainable AI gradient class activation mapping
│   ├── unet.py                   # U-Net pixel-level burn scar segmentation
│   └── domain_adaptation.py      # Mountain-to-plains transfer learning
├── test/
│   ├── __init__.py
│   └── test_wildfire.py          # Automated unit test suite
├── docs/
│   ├── IEEE_Research_Paper.pdf
│   ├── Presentation_Slides.pptx
│   └── CNN_Implementation_Guide.pdf
├── dashboard.py                  # Streamlit geospatial monitoring dashboard
├── requirements.txt              # Production Python dependencies
├── .env.example                  # Environment configuration template
└── README.md
```

---

## 6. Execution Instructions

### Prerequisites & Environment Setup
Create a virtual environment with Python 3.10 or 3.11:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

Configure credentials in `.env`:
```bash
cp .env.example .env
# Edit .env with your credentials:
# FIRMS_MAP_KEY=your_nasa_firms_key
# GEE_PROJECT=your_google_cloud_project_id
```

Authenticate Earth Engine:
```bash
earthengine authenticate
```

### End-to-End Pipeline Execution

1. **Download Active Fire Reference Points:**
   ```bash
   python -m wildfire.download_firms
   ```
2. **Export Sentinel-2 13-Channel Composites from Earth Engine:**
   ```bash
   python -m wildfire.export_sentinel
   ```
3. **Extract $64 \times 64$ Multi-Spectral Patches:**
   ```bash
   python -m wildfire.make_patches
   ```
4. **Assemble Dataset with Terai Holdout:**
   ```bash
   python -m wildfire.build_dataset
   ```
5. **Train the Multi-Spectral CNN:**
   ```bash
   python -m wildfire.train
   ```
6. **Evaluate on Independent Terai Holdout:**
   ```bash
   python -m wildfire.evaluate
   ```
7. **Sliding-Window Inference on Large Rasters:**
   ```bash
   python -m wildfire.predict_raster --input data/raw/sentinel/garhwal_composite.tif
   ```
8. **Run Explainable AI (Grad-CAM):**
   ```bash
   python -m wildfire.gradcam --patch data/patches/garhwal_composite_64_64.npy --class_name fire
   ```
9. **Launch Geospatial Monitoring Dashboard:**
   ```bash
   streamlit run dashboard.py
   ```

### Running Test Suite
Execute the automated test suite:
```bash
python -m unittest test/test_wildfire.py
```

---

## 7. References

1. P. Jain et al., *"Forest Fire Analysis in India: A Remote Sensing Perspective,"* Remote Sensing Applications: Society and Environment, vol. 22, p. 100500, 2021.
2. S. K. Srivastava et al., *"Monitoring Forest Fires in Uttarakhand using Sentinel-2 Data,"* International Journal of Remote Sensing, vol. 40, no. 15, pp. 5890–5905, 2019.
3. E. Chuvieco et al., *"Standardizing Remote Sensing Indices for Burn Scars,"* IEEE TGRS, vol. 58, no. 4, pp. 2450–2462, 2020.
4. O. Ronneberger, P. Fischer, and T. Brox, *"U-Net: Convolutional Networks for Biomedical Image Segmentation,"* MICCAI, Springer, 2015, pp. 234–241.
5. R. R. Selvaraju et al., *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,"* IEEE ICCV, pp. 618–626, 2017.
