# 🔥 Uttarakhand Wildfire Detection Using Satellite Images & Machine Learning

**Transitioning from 1D Tabular Feature Tables to Multi-Spectral Image Deep Learning**

[![Python 3.10 | 3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![TensorFlow 2.15+](https://img.shields.io/badge/TensorFlow-2.15%2B-orange.svg)](https://tensorflow.org)
[![Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-API-green.svg)](https://earthengine.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

### 👥 Project Team
* **Giriraj Mantri** — `S24CSEU0776`
* **Vaibhav Gupta** — `S24CSEU1252`
* **Durgesh Gorana** — `S24CSEU1254`
* **Aditya Singh** — `S24CSEU1255`  
*Department of Computer Science and Engineering*

---

## 📌 Abstract & Problem Background

Forest fires represent a recurrent ecological crisis across the Himalayan landscapes of Uttarakhand. The predominance of **Chir Pine (*Pinus roxburghii*)** across mid-altitude slopes creates extreme vulnerability: shedding thick carpets of highly combustible, resin-rich dry needles during the dry pre-monsoon season from **March to June**. When ignited, fires propagate rapidly uphill along steep mountain ravines, threatening biodiversity, fragile timber canopies, and rural settlements across the **Garhwal** and **Kumaon** divisions.

Early automated wildfire detection systems relied on flat 1D tabular records and CSV files containing isolated point readings and hand-crafted meteorological indicators. However, tabular data completely discards spatial geometry, neighborhood relations, and visual smoke morphology.

This project transitions the detection framework from traditional tabular learning to an **end-to-end multi-spectral image deep learning paradigm** using 13-channel satellite observation cubes from Sentinel-2, combined with NASA FIRMS active fire hotspots. The system identifies four essential surface classes: **Clear**, **Smoke**, **Cloud**, and **Fire**, incorporates **U-Net pixel-level burn scar segmentation**, evaluates regional generalization on the **Terai plains geographic holdout**, and provides **Explainable AI (Grad-CAM)** heatmaps to support operational firefighting dispatch.

---

## 🧠 Theoretical & Architectural Rationale

### 1. Why Intelligent Models in Sensitive Disaster Applications?
- **High Cost of Classification Errors:** A false negative allows an uncontained blaze to consume hundreds of hectares of mountain canopy, while false positives cause alert fatigue and waste emergency mobilization in steep ravines.
- **Extreme Class Imbalance:** Active fire accounts for $<1\%$ of regional satellite pixels. Benign clouds, bare rock, and dry river sand mimic fire signatures if an algorithm lacks spatial reasoning.
- **Pervasive Edge & Drone Surveillance:** Edge watchtowers and autonomous UAVs require direct scene understanding without reliance on manual, brittle feature extraction pipelines.

### 2. Why Not CSV Files? (1D Tabular vs. 2D/3D Multi-Spectral Cubes)
| Traditional 1D CSV / Tabular Approach | 2D/3D Multi-Spectral Image Deep Learning |
| :--- | :--- |
| **Destroys 2D Topography:** Flattens spatial coordinates into disconnected rows; pixel $i$ has no connection to neighbor $i+1$. | **Preserves Physical Continuity:** Height $\times$ Width retains spatial adjacency of burning trees, advancing flame fronts, and ash. |
| **Blind to Visual Morphology:** Cloud and smoke pixels often share identical single-point spectral values; tabular models fail. | **Learns Shape & Texture:** Distinctly separates puffy clouds with cast shadows from semi-transparent drifting smoke plumes. |
| **Rigid Manual Feature Engineering:** Relies strictly on hand-engineered threshold rules. | **Automated Hierarchical Discovery:** Convolutional kernels automatically discover spatial edges, gradients, and plume expansion. |
| **No Boundary Segmentation:** Only produces isolated point labels; cannot delineate fire perimeters. | **Pixel-Level Burn Perimeter:** Enables U-Net segmentation for exact burn scar acreage calculations. |

### 3. Why CNN Over Traditional ANN?
Feeding a satellite image patch of size $128 \times 128$ with $10$ spectral channels into an Artificial Neural Network (Multi-Layer Perceptron) causes catastrophic failure:
1. **Destruction of 2D Topography:** Flattening produces a 1D vector of $128 \times 128 \times 10 = 163,840$ values, disconnecting vertically and diagonally adjacent pixels.
2. **Explosion of Learnable Parameters:** Connecting $163,840$ inputs to a modest hidden layer of $512$ neurons requires $163,840 \times 512 \approx 83.88\text{ million}$ weights in the first layer alone, causing GPU memory exhaustion and severe overfitting.
3. **Lack of Translation Invariance:** If an active fire appears in the top-left corner during training, an ANN cannot recognize that same fire in the bottom-right corner during testing.

**CNN Solutions:**
- **Local Receptive Fields ($3 \times 3$ sliding filters):** Preserves spatial topology.
- **Parameter Sharing (Weight Sharing):** Dramatically reduces trainable parameters.
- **Translation Invariance:** Features are detected anywhere across the satellite frame.

---

## 🛰️ Satellite Data & Multi-Source Fusion

The system fuses multi-source satellite streams into **$64 \times 64 \times 13$** image patches:

| Source | Parameters Captured | Operational Role |
| :--- | :--- | :--- |
| **Sentinel-2** | 10 Narrow Bands: `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12` | Primary multi-spectral reflectance |
| **Derived Fire Indices** | **NDFI**, **NBR**, **NDVI** | Physical fire, charcoal, and moisture stress |
| **NASA FIRMS** | VIIRS 375 m / MODIS 1 km thermal hotspots | Ground-truth reference for label creation |
| **MODIS (Terra/Aqua)** | Land Surface Temperature (LST) & thermal anomalies | Daily thermal context |
| **ERA5-Land** | Wind vectors, temperature, VPD (~9 km) | Meteorological background |
| **SRTM V3 DEM** | Elevation, slope, aspect (30 m) | Topographic terrain context |
| **ESA WorldCover** | Land cover classes (10 m) | Chir pine / oak forest masking |

### Derived Spectral Fire Indices:
- **Normalized Difference Fire Index (NDFI):**  
  $$\text{NDFI} = \frac{\text{SWIR2} - \text{Red}}{\text{SWIR2} + \text{Red}} = \frac{B_{12} - B_4}{B_{12} + B_4}$$
- **Normalized Burn Ratio (NBR):**  
  $$\text{NBR} = \frac{\text{NIR} - \text{SWIR2}}{\text{NIR} + \text{SWIR2}} = \frac{B_8 - B_{12}}{B_8 + B_{12}}$$
- **Normalized Difference Vegetation Index (NDVI):**  
  $$\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}} = \frac{B_8 - B_4}{B_8 + B_4}$$

---

## 🏔️ Geographic Study Area & Holdout Strategy

- **Garhwal Division (Development Set):** Rugged high-altitude mountains, steep slopes, high solar radiation, dense Chir pine.
- **Kumaon Division (Development Set):** Medium-to-high hills with mixed pine-oak forests; heavy historical fire activity.
- **Terai Region (Strict Geographic Holdout):** Low-altitude flat plains with moist deciduous sal forests and agriculture.
- **Why Geographic Holdout?** Evaluates true regional generalization. It proves the model learns authentic physical fire and smoke signatures rather than memorizing local mountain ridge lines.

---

## 🏗️ Deep Learning Architecture

```
Input Patch (64 x 64 x 13)
        │
   GaussianNoise (0.02)
        │
┌─── Block 1 ───────────────────────────────┐
│ Conv2D (32, 3x3) -> BatchNorm -> ReLU     │
│ Conv2D (32, 3x3) -> BatchNorm -> ReLU     │
│ MaxPooling2D (2x2) -> Dropout (0.15)      │
└───────────────────────────────────────────┘
        │
┌─── Block 2 ───────────────────────────────┐
│ Conv2D (64, 3x3) -> BatchNorm -> ReLU     │
│ Conv2D (64, 3x3) -> BatchNorm -> ReLU     │
│ MaxPooling2D (2x2) -> Dropout (0.15)      │
└───────────────────────────────────────────┘
        │
┌─── Block 3 ───────────────────────────────┐
│ Conv2D (128, 3x3) -> BatchNorm -> ReLU    │
│ Conv2D (128, 3x3) -> BatchNorm -> ReLU    │
│ MaxPooling2D (2x2) -> Dropout (0.15)      │
└───────────────────────────────────────────┘
        │
   GlobalAveragePooling2D
        │
   Dense (128, ReLU) -> Dropout (0.35)
        │
   Dense (4, Softmax) ──> [Clear, Smoke, Cloud, Fire]
```

### Advanced Extensions:
1. **U-Net Pixel-Level Burn Scar Segmentation (`wildfire/unet.py`):**  
   Encoder-decoder network with skip connections to delineate continuous flame fronts and calculate precise burn scar acreage.
2. **Explainable AI via Grad-CAM (`wildfire/gradcam.py`):**  
   Produces class activation heatmaps overlaying satellite RGB to verify whether activations triggered on genuine flames or non-fire artifacts (metal roofs, river sand).
3. **Geographic Domain Adaptation (`wildfire/domain_adaptation.py`):**  
   Freezes convolutional backbones and fine-tunes decision layers on Terai plains patches to overcome mountain-to-plains distribution shifts.

---

## 📂 Project Structure

```
.
├── .env.example                     # API credentials template
├── .gitignore                       # Git ignore configuration
├── README.md                        # Project documentation
├── README_LABELS.md                 # 4-class human-review labeling guide
├── requirements.txt                 # Python dependencies
├── dashboard.py                     # Streamlit interactive web decision support
├── wildfire/
│   ├── __init__.py                  # Package marker
│   ├── config.py                    # Global paths, bands, indices, coordinates
│   ├── create_demo_data.py          # Synthetic Sentinel-2 generator for instant testing
│   ├── download_firms.py            # NASA FIRMS active fire downloader
│   ├── export_sentinel.py           # Google Earth Engine multi-spectral composite exporter
│   ├── make_patches.py              # Splits rasters into 64x64 patches and previews
│   ├── build_dataset.py             # Normalization and Terai holdout train/val/test splits
│   ├── model.py                     # 2D CNN multispectral classifier architecture
│   ├── train.py                     # CNN model training with class weights and callbacks
│   ├── evaluate.py                  # Evaluation on Terai geographic test set
│   ├── predict_raster.py            # Raster-scale sliding-window prediction (GeoJSON)
│   ├── unet.py                      # U-Net architecture for pixel-level burn scars
│   ├── gradcam.py                   # Explainable AI (Grad-CAM) visual heatmap generator
│   └── domain_adaptation.py         # Transfer learning & fine-tuning for Terai plains
├── data/
│   ├── raw/sentinel/                # Regional GeoTIFF composites
│   ├── raw/firms/                   # Active fire reference CSVs
│   └── patches/                     # 64x64 .npy multi-spectral patches and .png previews
├── models/
│   ├── best_model.keras             # Checkpointed optimal weights
│   ├── normalization.npz            # Train-set channel mean & standard deviation
│   └── class_names.json             # Four class labels
└── outputs/
    ├── patch_index.csv              # Extracted patch coordinates and metadata
    ├── labels.csv                   # Labeled patch index (Clear, Smoke, Cloud, Fire)
    ├── training_log.csv             # Epoch-by-epoch loss and accuracy metrics
    ├── terai_confusion_matrix.csv   # Geographic holdout confusion matrix
    ├── terai_report.json            # Evaluation metrics report
    └── predictions.geojson          # Spatial vector boundaries with fire probabilities
```

---

## 🚀 Setup & Execution Guide

### 1. Prerequisites & Environment Setup
Requires Python 3.10 or 3.11.

```bash
# Create and activate virtual environment
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS / Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Credentials (For Live Satellite Ingestion)
Copy `.env.example` to `.env` and enter your credentials:
```bash
FIRMS_MAP_KEY=your_nasa_firms_map_key
GEE_PROJECT=your_google_earth_engine_project_id
```
Authenticate Earth Engine:
```bash
earthengine authenticate
```

---

## ⚡ Option A: Quickstart with Demo Data (No Cloud Credentials Required)

To verify and inspect the entire end-to-end pipeline immediately without waiting for satellite downloads:

```bash
# 1. Generate synthetic Sentinel-2 13-channel composites for Garhwal, Kumaon & Terai
python -m wildfire.create_demo_data

# 2. Extract 64x64 multi-spectral patches and RGB previews
python -m wildfire.make_patches

# 3. Auto-populate labels for demonstration
python -c "from wildfire.create_demo_data import auto_label_demo_patches; auto_label_demo_patches()"

# 4. Normalize arrays and create Terai geographic holdout split
python -m wildfire.build_dataset

# 5. Train the 2D Multi-Spectral CNN
python -m wildfire.train

# 6. Evaluate on the Terai holdout test set
python -m wildfire.evaluate

# 7. Generate raster-wide prediction GeoJSON
python -m wildfire.predict_raster --input data/raw/sentinel/garhwal_composite.tif

# 8. Run Explainable AI (Grad-CAM)
python -m wildfire.gradcam --patch data/patches/garhwal_composite_64_64.npy --class_name fire

# 9. Launch the Interactive Decision Support Dashboard
streamlit run dashboard.py
```

---

## 🛰️ Option B: Production Satellite Execution

When executing with live Google Earth Engine and NASA FIRMS:

```bash
# Step 1: Download FIRMS reference points
python -m wildfire.download_firms

# Step 2: Export Sentinel-2 13-band regional composites from Google Earth Engine
python -m wildfire.export_sentinel

# Step 3: Extract 64x64 patches and generate RGB previews
python -m wildfire.make_patches

# Step 4: Inspect PNG previews in data/patches/ and label outputs/labels.csv
# Valid labels: clear, smoke, cloud, fire, or exclude

# Step 5: Build normalized datasets with Terai holdout
python -m wildfire.build_dataset

# Step 6: Train CNN model with class weighting and early stopping
python -m wildfire.train

# Step 7: Evaluate model on Terai plains test set
python -m wildfire.evaluate

# Step 8: Perform domain adaptation transfer learning on Terai
python -m wildfire.domain_adaptation

# Step 9: Predict sliding window on new raster scene
python -m wildfire.predict_raster --input data/raw/sentinel/garhwal_composite.tif
```

---

## 🖥️ Interactive Web Dashboard

Launch the operational dashboard:
```bash
streamlit run dashboard.py
```
**Features:**
- **Executive Metrics:** Test set accuracy, precision, recall, confusion matrix.
- **Multi-Spectral Explorer:** Compare True-Color (B4-B3-B2) with False-Color SWIR/NIR (B11-B8-B4) and individual fire indices (NDFI, NBR, NDVI).
- **Patch Classifier:** Real-time 4-class probabilities on any selected patch.
- **Explainable AI (Grad-CAM):** Visual activation heatmaps highlighting what triggered the fire classification.
- **Pixel-Level Burn Scar Segmentation:** U-Net delineated burn scar perimeters.
- **Domain Adaptation Tracker:** Mountain vs. plains transfer learning performance comparison.

---

## 📚 References

1. P. Jain, et al., *"Forest Fire Analysis in India: A Remote Sensing Perspective,"* Remote Sensing Applications: Society and Environment, vol. 22, p. 100500, 2021.
2. S. K. Srivastava, et al., *"Monitoring Forest Fires in Uttarakhand using Sentinel-2 Data,"* International Journal of Remote Sensing, vol. 40, no. 15, pp. 5890–5905, 2019.
3. E. Chuvieco, et al., *"Standardizing Remote Sensing Indices for Burn Scars,"* IEEE TGRS, vol. 58, no. 4, pp. 2450–2462, 2020.
4. O. Ronneberger, P. Fischer, and T. Brox, *"U-Net: Convolutional Networks for Biomedical Image Segmentation,"* MICCAI, Springer, 2015, pp. 234–241.
5. R. R. Selvaraju, et al., *"Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,"* IEEE ICCV, pp. 618–626, 2017.
