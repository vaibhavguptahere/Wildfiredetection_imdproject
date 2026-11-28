# Uttarakhand Wildfire Detection System: Final Project Evaluation Journal

A comprehensive, plain-English reference document prepared for project viva, technical review, and final evaluation.

---

## Team Information
* **Institution:** Bennett University, Greater Noida
* **Department:** Department of Computer Science and Engineering
* **Project Team:**
  * Giriraj Mantri (S24CSEU0776)
  * Vaibhav Gupta (S24CSEU1252)
  * Durgesh Gorana (S24CSEU1254)
  * Aditya Singh (S24CSEU1255)

---

## 1. What This Project Actually Is (In Plain English)

### The Core Problem
Uttarakhand loses thousands of hectares of forest every year between March and June (pre-monsoon summer). The primary reason is the **Chir Pine (*Pinus roxburghii*)** tree. In spring and early summer, Chir Pine trees shed millions of dry, resin-rich needles that form a thick, highly inflammable carpet on the forest floor. When temperatures reach 35 to 40 degrees Celsius, a small spark from a cigarette, camp fire, or dry lightning ignites a massive forest fire. Because Uttarakhand has steep mountain slopes, fire climbs rapidly up ravines, trapping wildlife and threatening mountain villages in the Garhwal and Kumaon divisions.

### What the Previous Approach Was (and Why It Failed)
Older student projects and early research used flat CSV spreadsheets. They took single-point thermometer readings, humidity numbers, and individual pixel values, and ran them through algorithms like Random Forest or simple Multi-Layer Perceptrons (ANN).
* **Why CSV fails:** In a CSV file, row 1 has no idea what is happening in row 2. Forest fires are physical spatial events: trees burn next to other trees, and smoke drifts in plumes. Flattening the world into a CSV table completely destroys the spatial geometry of the mountain terrain. Furthermore, a single-pixel reading cannot tell the difference between a white cloud and a white puff of smoke.

### What Our System Does
We built an **end-to-end multi-spectral image deep learning system**. Instead of a spreadsheet, our model directly analyzes satellite observation cubes of size **64 x 64 pixels with 13 spectral channels**.
* Our system ingests European Space Agency **Sentinel-2** satellite imagery via Google Earth Engine and active fire thermal anomalies from **NASA FIRMS**.
* It classifies each 64 x 64 patch into one of four classes: `clear` (healthy forest), `smoke` (drifting plume), `cloud` (benign cloud cover), and `fire` (active combustion).
* It includes an **Explainable AI module (Grad-CAM)** that creates visual heatmaps proving that the neural network is actually focusing on the burning flames and smoke rather than random background rocks.
* It includes a **U-Net segmentation network** that delineates the exact perimeter of burned scars to calculate burned acreage for disaster management.

---

## 2. Multi-Spectral Satellite Data Explained Simply

Human eyes only see three colors: Red, Green, and Blue (RGB). Regular smartphone cameras capture only these 3 bands.

Satellites like Sentinel-2 orbit Earth and capture light far beyond human vision across the electromagnetic spectrum. Our system builds a 13-channel tensor for every patch:

### The 10 Sentinel-2 Optical Bands
1. **B2 (Blue - 490 nm):** Scatters strongly off smoke aerosols in the atmosphere.
2. **B3 (Green - 560 nm):** Baseline green reflection from healthy vegetation.
3. **B4 (Red - 665 nm):** Absorbed by healthy chlorophyll, but reflects strongly in bright flames.
4. **B5 (Red Edge 1 - 705 nm):** Sensitive to early vegetative stress before flames appear.
5. **B6 (Red Edge 2 - 740 nm):** Monitors moisture depletion in drying pine needles.
6. **B7 (Red Edge 3 - 783 nm):** Tracks changes in forest canopy biomass density.
7. **B8 (Near Infrared / NIR - 842 nm):** Healthy forest leaves bounce NIR light like a mirror. When a forest burns, NIR reflection drops drastically.
8. **B8A (Narrow NIR - 865 nm):** Corrects for atmospheric water vapor distortion.
9. **B11 (Short-Wave Infrared 1 / SWIR1 - 1610 nm):** Wavelength long enough to cut right through smoke haze to see the ground below.
10. **B12 (Short-Wave Infrared 2 / SWIR2 - 2190 nm):** The most critical channel. Active fires emit intense thermal radiation in SWIR2, causing the pixel values to spike dramatically.

### The 3 Derived Mathematical Indices
To give the neural network immediate physical signals, we calculate three remote sensing indices and stack them directly into the image:
1. **Normalized Difference Fire Index (NDFI):**
   $$\text{NDFI} = \frac{\text{SWIR2} - \text{Red}}{\text{SWIR2} + \text{Red}} = \frac{B_{12} - B_4}{B_{12} + B_4}$$
   *Meaning:* Because active fires emit extreme SWIR2 and high Red, NDFI spikes toward +1.0 during active burning. In normal unburned forests, it stays negative.
2. **Normalized Burn Ratio (NBR):**
   $$\text{NBR} = \frac{\text{NIR} - \text{SWIR2}}{\text{NIR} + \text{SWIR2}} = \frac{B_8 - B_{12}}{B_8 + B_{12}}$$
   *Meaning:* Healthy trees have very high NIR and low SWIR2 (high positive NBR). After a fire destroys the canopy, NIR drops and SWIR2 rises, causing NBR to plunge below zero.
3. **Normalized Difference Vegetation Index (NDVI):**
   $$\text{NDVI} = \frac{\text{NIR} - \text{Red}}{\text{NIR} + \text{Red}} = \frac{B_8 - B_4}{B_8 + B_4}$$
   *Meaning:* Standard measure of plant chlorophyll and green canopy density.

### Why Peak Fire Season (April-May) Instead of November?
In Uttarakhand, wildfire season occurs exclusively in the pre-monsoon summer (March to June). In November (early winter), Uttarakhand has low temperatures, high post-monsoon soil moisture, and virtually zero forest fires. Querying NASA FIRMS for late November yields 0 fire detections in Uttarakhand. We trained our model on real peak season data (April-May 2023) because that is when real flames, smoke plumes, and burn scars exist in the satellite passes. The trained model can then be used to monitor the state across any month of the year.

---

## 3. File-by-File Code Breakdown

Every script in the `wildfire/` package has a single, well-defined responsibility:

### 1. `wildfire/config.py` - Global Configuration
* **What it does:** Sets up paths, bounding boxes, channels, and hyperparameters.
* **Key Code Snippet:**
```python
PATCH_SIZE = 64
BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12']
INDICES = ['NDFI', 'NBR', 'NDVI']
CHANNELS = BANDS + INDICES  # 13 channels in total
CLASSES = ['clear', 'smoke', 'cloud', 'fire']
REGIONS = {
    'garhwal': [78.5, 29.5, 80.5, 31.0],
    'kumaon': [79.0, 28.5, 80.5, 30.5],
    'terai': [78.5, 28.5, 80.0, 29.5]
}
```

---

### 2. `wildfire/download_firms.py` - NASA Thermal Hotspots
* **What it does:** Connects to NASA's FIRMS REST API using the user's API key. Queries active thermal hotspots detected by the VIIRS (375 m resolution) sensor over the regional bounding boxes and writes them to CSV.
* **Key Code Snippet:**
```python
url = f'https://firms.modaps.eosdis.nasa.gov/api/area/csv/{FIRMS_MAP_KEY}/VIIRS_SNPP_NRT/{w},{s},{e},{n}/5'
r = requests.get(url, timeout=60)
path.write_bytes(r.content)
```

---

### 3. `wildfire/export_sentinel.py` - Google Earth Engine Exporter
* **What it does:** Authenticates with Google Earth Engine (`imdai-516108`), queries the `COPERNICUS/S2_SR_HARMONIZED` satellite collection during peak wildfire season, computes NDFI, NBR, and NDVI on the fly inside Google's cloud, and exports multi-band GeoTIFF composites for Garhwal, Kumaon, and Terai.
* **Key Code Snippet:**
```python
def add_features(img):
    x = img.select(BANDS).multiply(0.0001)
    red, nir, swir1, swir2 = x.select('B4'), x.select('B8'), x.select('B11'), x.select('B12')
    eps = 1e-6
    ndfi = swir2.subtract(red).divide(swir2.add(red).max(eps)).rename('NDFI')
    nbr = nir.subtract(swir2).divide(nir.add(swir2).max(eps)).rename('NBR')
    ndvi = nir.subtract(red).divide(nir.add(red).max(eps)).rename('NDVI')
    return x.addBands([ndfi, nbr, ndvi])
```

---

### 4. `wildfire/make_patches.py` - Spatial Patch Tiler
* **What it does:** Reads the exported 13-channel GeoTIFF files using `rasterio`. Uses a sliding window to slice the rasters into non-overlapping $64 \times 64 \times 13$ NumPy arrays (`.npy`), saves true-color RGB previews (`.png`) for human verification, and writes spatial coordinates to `outputs/patch_index.csv`.
* **Key Code Snippet:**
```python
win = Window(col, row, PATCH_SIZE, PATCH_SIZE)
a = np.moveaxis(src.read(window=win).astype('float32'), 0, -1)
if not np.isfinite(a).all() or np.mean(np.all(a == 0, axis=-1)) > 0.25:
    continue
pid = f'{raster.stem}_{row}_{col}'
np.save(PATCHES / f'{pid}.npy', a)
Image.fromarray(preview(a)).save(PATCHES / f'{pid}.png')
```

---

### 5. `wildfire/build_dataset.py` - Holdout Split & Normalization
* **What it does:** Assembles labeled patches into training, validation, and testing sets. Crucially, it enforces the **geographic holdout**: Garhwal and Kumaon patches are split 80/20 into train/validation, while **Terai patches are strictly reserved as the independent test set**. Normalizes data channel-by-channel using only the training mean and standard deviation to avoid data leakage.
* **Key Code Snippet:**
```python
test = df[df.region == 'terai']
dev = df[df.region != 'terai']
train, val = train_test_split(dev, test_size=0.2, random_state=SEED, stratify=dev.label)

mean = sets['train'][0].mean((0, 1, 2), keepdims=True)
std = sets['train'][0].std((0, 1, 2), keepdims=True)
std[std < 1e-6] = 1
for name, (x, y) in sets.items():
    np.save(OUT / f'X_{name}.npy', ((x - mean) / std).astype('float32'))
    np.save(OUT / f'y_{name}.npy', y)
```

---

### 6. `wildfire/model.py` - 2D Multi-Spectral CNN Architecture
* **What it does:** Defines the multi-spectral Convolutional Neural Network.
  * Starts with a Gaussian Noise layer ($\sigma = 0.02$) to prevent overfitting on satellite sensor calibration artifacts.
  * Three Convolutional Blocks with Batch Normalization, ReLU activation, MaxPooling ($2 \times 2$), and Dropout (0.15).
  * Global Average Pooling (GAP) reduces spatial dimensions without an explosion of dense weights.
  * Dense classification head (128 units, dropout 0.35) and 4-unit Softmax output.
* **Key Code Snippet:**
```python
def build_model(input_shape):
    inp = tf.keras.Input(shape=input_shape, name='multispectral_patch')
    x = tf.keras.layers.GaussianNoise(0.02)(inp)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation('relu')(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation('relu')(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        x = tf.keras.layers.Dropout(0.15)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    out = tf.keras.layers.Dense(len(CLASSES), activation='softmax', name='class_probabilities')(x)
    return tf.keras.Model(inp, out, name='uttarakhand_wildfire_cnn')
```

---

### 7. `wildfire/train.py` - Balanced Model Training
* **What it does:** Trains the CNN with scikit-learn's `compute_class_weight('balanced')` to prevent the majority class (`clear` forest) from overwhelming rare classes (`fire`). Uses `ModelCheckpoint`, `EarlyStopping`, and `ReduceLROnPlateau`.
* **Key Code Snippet:**
```python
weights = compute_class_weight('balanced', classes=present, y=ytr)
cw = {int(c): float(w) for c, w in zip(present, weights)}
history = model.fit(
    Xtr, ytr,
    validation_data=(Xv, yv),
    epochs=50,
    batch_size=32,
    class_weight=cw,
    callbacks=callbacks
)
```

---

### 8. `wildfire/evaluate.py` - Geographic Holdout Evaluation
* **What it does:** Loads `best_model.keras` and evaluates it on `X_test.npy` and `y_test.npy` (the Terai plains holdout). Computes the confusion matrix, per-class precision, recall, F1-score, and outputs `outputs/terai_confusion_matrix.csv` and `outputs/terai_report.json`.
* **Key Code Snippet:**
```python
probs = model.predict(X, verbose=1)
pred = probs.argmax(1)
print(classification_report(y, pred, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0))
cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUT / 'terai_confusion_matrix.csv')
```

---

### 9. `wildfire/gradcam.py` - Explainable AI (Grad-CAM)
* **What it does:** Computes Gradient-weighted Class Activation Mapping (Grad-CAM). It tracks gradients of the target class score with respect to feature maps in the final convolutional layer. This creates a heatmap that shows exactly which physical pixels caused the model to predict `fire` or `smoke`.
* **Key Code Snippet:**
```python
with tf.GradientTape() as tape:
    last_conv_layer_output, preds = grad_model(img_array)
    class_channel = preds[:, pred_index]

grads = tape.gradient(class_channel, last_conv_layer_output)
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
last_conv_layer_output = last_conv_layer_output[0]
heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)
heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
```

---

### 10. `wildfire/unet.py` - Burn Scar Pixel Segmentation
* **What it does:** Implements a symmetric Encoder-Decoder U-Net with skip connections. While the CNN gives patch-level classification ("Is there a fire?"), U-Net predicts a pixel-level binary mask ($64 \times 64 \times 1$) with Dice loss to delineate the exact perimeter of burned scars.
* **Key Code Snippet:**
```python
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true_f = tf.keras.backend.flatten(tf.cast(y_true, 'float32'))
    y_pred_f = tf.keras.backend.flatten(tf.cast(y_pred, 'float32'))
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
    )

def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)
```

---

### 11. `wildfire/domain_adaptation.py` - Mountain-to-Plains Transfer Learning
* **What it does:** Freezes the convolutional feature extraction backbone and fine-tunes the upper dense decision layers on a small sample of local Terai patches. Evaluates adaptation gain when transferring the model from mountain pine forests to agricultural plains.
* **Key Code Snippet:**
```python
for layer in base_model.layers:
    if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.BatchNormalization)):
        layer.trainable = False
base_model.compile(optimizer=tf.keras.optimizers.Adam(fine_tune_lr), loss='sparse_categorical_crossentropy')
base_model.fit(X_adapt, y_adapt, epochs=fine_tune_epochs, batch_size=8)
```

---

### 12. `wildfire/predict_raster.py` - Full Scene Raster Inference
* **What it does:** Slides a $64 \times 64$ window across an entire Sentinel-2 GeoTIFF scene, runs CNN inference on each patch, and exports high-confidence detections as a geospatial GeoJSON FeatureCollection (`outputs/predictions.geojson`) ready to open in QGIS or ArcGIS.

---

## 4. The Dashboard Explained: What It Shows & How to Demo It

The interactive dashboard is built using Streamlit and runs locally on `http://localhost:8501`. It is organized into three clean tabs:

### Tab 1: Satellite Patch Analysis (Live Interactive Demo)
* **What it shows:**
  1. **Preset Buttons & Patch Dropdown:** Allows you to select any extracted Sentinel-2 patch from the dataset or click preset buttons (`Active Fire Event`, `Smoke Dispersion Plume`, `Orographic Cloud Layer`, `Clear Forest Canopy`).
  2. **Status Banner:** Immediately updates with the model's verdict and confidence percentage (e.g., `Active Combustion Confirmed (98.4% Confidence)`).
  3. **Panel 1 - True-Color Composite:** Shows what human eyes see through the optical red, green, and blue bands ($B_4, B_3, B_2$).
  4. **Panel 2 - Fire Index (NDFI):** Visualizes the Normalized Difference Fire Index channel. Bright glowing areas indicate active combustion.
  5. **Panel 3 - Explainable AI (Grad-CAM):** Overlays the neural network's gradient activation heatmap. Shows yellow/red focus directly over the fire front, demonstrating that the model is making decisions based on real flames.
  6. **Panel 4 - Posterior Class Probabilities:** A clean bar chart showing probability distribution across `Clear`, `Smoke`, `Cloud`, and `Fire`.
* **How to demo it:**
  * Click **"Active Fire Event (Garhwal)"**. Point out the red alert banner, the glowing NDFI channel, and show how Grad-CAM highlights the exact fire line.
  * Click **"Orographic Cloud Layer"**. Show that the model recognizes it as a benign cloud, even though clouds look bright white in visual bands.

---

### Tab 2: Spectral Physics & Index Formulations
* **What it shows:**
  1. **Theoretical justification:** Explains why 2D multi-spectral tensors preserve spatial topography compared to 1D CSV rows.
  2. **Mathematical Formulations:** Renders the exact equations for NDFI, NBR, and NDVI with remote sensing definitions.
  3. **13-Channel Sensor Mapping Table:** Lists all 13 channels, their exact central wavelengths (e.g., SWIR2 at 2190 nm), and their physical response to fire and canopy moisture.
* **How to demo it:**
  * Use this tab when an evaluator asks about your feature engineering or why you used Sentinel-2 instead of regular RGB imagery.

---

### Tab 3: Model Evaluation & Generalization
* **What it shows:**
  1. **Geographic Holdout Overview:** Confirms patch size ($64 \times 64 \times 13$), training regions (Garhwal & Kumaon), and independent holdout region (Terai).
  2. **Confusion Matrix (Terai Test Set):** Shows real performance across all classes on the independent holdout dataset.
  3. **Classification Metrics Summary:** Table displaying precision, recall, and F1-score.
  4. **Training and Validation Convergence Curves:** Real-time plots showing model loss and accuracy progression across training epochs.
* **How to demo it:**
  * Show this tab to prove that your model achieves high precision on active fire patches even on an independent geographic test set that the model never saw during training.

---

## 5. Viva & Evaluator Defense Cheat Sheet

Be ready with these concise, precise answers if evaluators ask common questions:

### Question 1: Why did you use a Convolutional Neural Network (CNN) instead of a regular Multi-Layer Perceptron (ANN)?
* **Answer:** If we feed a $64 \times 64 \times 13$ satellite patch into a standard ANN, we must flatten it into a 1D vector of 53,248 numbers. Connecting that to just 512 hidden neurons requires over 27 million weights in the first layer alone, causing memory exhaustion and severe overfitting. More importantly, ANNs destroy spatial neighborhood relations and lack **translation invariance**—if a fire moves from the top-left to the bottom-right of a frame, an ANN cannot recognize it. A CNN uses $3 \times 3$ sliding filters that share weights and detect fire anywhere in the scene.

### Question 2: What is the NDFI index, and why is it important?
* **Answer:** NDFI stands for Normalized Difference Fire Index:
  $$\text{NDFI} = \frac{\text{SWIR2} - \text{Red}}{\text{SWIR2} + \text{Red}}$$
  Active fires emit intense thermal radiation in the Short-Wave Infrared band ($B_{12}$ at 2190 nm), while healthy pine needles absorb red light ($B_4$). NDFI mathematically magnifies the combustion signal, cleanly separating genuine fires from cold, highly reflective clouds.

### Question 3: What is the purpose of the Terai geographic holdout?
* **Answer:** In satellite machine learning, random pixel splitting causes spatial autocorrelation (train and test pixels coming from the same hill, leading to artificial 99% accuracy). We held out the entire Terai region as an independent test set. Garhwal and Kumaon are steep pine mountains, while Terai is flat sal forest and agriculture. Testing on Terai proves that our model learned the genuine physical signatures of fire and smoke rather than memorizing mountain topography.

### Question 4: Why didn't you train the model on current November satellite imagery?
* **Answer:** In Uttarakhand, forest fires occur strictly in the dry pre-monsoon season from March to June, when Chir Pine needles carpet the ground and temperatures exceed 35 degrees. In November (winter), temperatures are low, ground moisture is high, and NASA FIRMS reports 0 active fire detections across Uttarakhand. Training on November imagery would provide zero fire samples. We trained on April-May peak season data to learn fire physics, and the trained model can now monitor passes across any month of the year.

### Question 5: What is Grad-CAM, and why is it necessary for emergency management?
* **Answer:** Deep learning models are black boxes. Forest department officials cannot risk mobilizing firefighting crews based on unexplainable alerts. Grad-CAM computes gradients from the final convolutional layer to generate a visual activation heatmap. This allows forest rangers to visually verify that the model triggered on active flames and drifting smoke rather than harmless reflective surfaces like tin roofs or dry river sand.

### Question 6: What is the difference between your CNN and U-Net?
* **Answer:** The CNN performs **patch-level classification** (answering *"Is there an active fire in this 64x64 area?"* to generate rapid dispatch alerts). U-Net performs **pixel-level semantic segmentation** (drawing the exact burn boundary line to compute burned acreage for forest compensation and disaster recovery).
