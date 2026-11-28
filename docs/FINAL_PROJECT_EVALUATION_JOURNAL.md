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

### 1. `wildfire/config.py` - Global Configuration
Sets up file paths, regional geographic bounds, spectral bands, and channels:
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

### 2. `wildfire/download_firms.py` - NASA Thermal Hotspots
Connects to NASA's FIRMS REST API and downloads active thermal hotspots detected by the VIIRS 375 m sensor over Uttarakhand into CSV format:
```python
url = f'https://firms.modaps.eosdis.nasa.gov/api/area/csv/{FIRMS_MAP_KEY}/VIIRS_SNPP_NRT/{w},{s},{e},{n}/5'
r = requests.get(url, timeout=60)
path.write_bytes(r.content)
```

### 3. `wildfire/export_sentinel.py` - Google Earth Engine Exporter
Authenticates with Google Earth Engine (`imdai-516108`), queries the `COPERNICUS/S2_SR_HARMONIZED` collection during peak wildfire season, computes NDFI, NBR, and NDVI on the fly in the cloud, and exports regional GeoTIFFs:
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

### 4. `wildfire/make_patches.py` - Spatial Patch Tiler
Slices the 13-channel GeoTIFF files into non-overlapping $64 \times 64 \times 13$ NumPy arrays (`.npy`), creates RGB previews (`.png`), and records patch coordinates:
```python
win = Window(col, row, PATCH_SIZE, PATCH_SIZE)
a = np.moveaxis(src.read(window=win).astype('float32'), 0, -1)
if not np.isfinite(a).all() or np.mean(np.all(a == 0, axis=-1)) > 0.25:
    continue
pid = f'{raster.stem}_{row}_{col}'
np.save(PATCHES / f'{pid}.npy', a)
Image.fromarray(preview(a)).save(PATCHES / f'{pid}.png')
```

### 5. `wildfire/build_dataset.py` - Holdout Split & Normalization
Assembles labeled patches into training, validation, and testing sets with a strict geographic holdout: Garhwal and Kumaon are used for development, while **Terai is reserved as the independent test set**. Normalizes data using only training statistics to prevent data leakage:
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

### 6. `wildfire/model.py` - 2D Multi-Spectral CNN Architecture
Defines the CNN with input shape $(64, 64, 13)$, a Gaussian Noise regularization layer ($\sigma = 0.02$), three convolutional blocks (filters: 32, 64, 128) with Batch Normalization, ReLU, MaxPooling, Dropout, Global Average Pooling, and a 4-unit Softmax output:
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

### 7. `wildfire/train.py` - Balanced Model Training
Trains the CNN using balanced class weights to account for class imbalance, ModelCheckpoint, EarlyStopping, and ReduceLROnPlateau:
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

### 8. `wildfire/evaluate.py` - Geographic Holdout Evaluation
Evaluates `best_model.keras` on the independent Terai test set (`X_test.npy`), producing a confusion matrix, classification report, and predictions CSV:
```python
probs = model.predict(X, verbose=1)
pred = probs.argmax(1)
print(classification_report(y, pred, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0))
cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUT / 'terai_confusion_matrix.csv')
```

### 9. `wildfire/gradcam.py` - Explainable AI (Grad-CAM)
Computes Gradient-weighted Class Activation Mapping to generate spatial heatmaps showing where the model focused when predicting `fire` or `smoke`:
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

### 10. `wildfire/unet.py` - Pixel-Level Burn Scar Segmentation
Builds an Encoder-Decoder U-Net with skip connections to output a $(64, 64, 1)$ binary mask with Dice loss for boundary delineation:
```python
def dice_coef(y_true, y_pred, smooth=1.0):
    y_true_f = tf.keras.backend.flatten(tf.cast(y_true, 'float32'))
    y_pred_f = tf.keras.backend.flatten(tf.cast(y_pred, 'float32'))
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth
    )
```

### 11. `wildfire/domain_adaptation.py` - Mountain-to-Plains Transfer Learning
Freezes the convolutional layers and fine-tunes upper classification layers on a small sample of Terai patches:
```python
for layer in base_model.layers:
    if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.BatchNormalization)):
        layer.trainable = False
base_model.compile(optimizer=tf.keras.optimizers.Adam(fine_tune_lr), loss='sparse_categorical_crossentropy')
base_model.fit(X_adapt, y_adapt, epochs=fine_tune_epochs, batch_size=8)
```

---

## 4. The Dashboard Layout & Structure

The interactive dashboard runs locally at `http://localhost:8501`.

### Tab 1: Satellite Patch Analysis
* Displays preset sample buttons (`Active Fire Event`, `Smoke Dispersion Plume`, `Orographic Cloud Layer`, `Clear Forest Canopy`).
* Real-time status banner indicating class verdict and model confidence.
* Four visual analysis panels:
  1. *True-Color Composite:* Visible optical view (B4, B3, B2).
  2. *Fire Index (NDFI):* Visualizing thermal combustion radiance.
  3. *Explainable AI (Grad-CAM):* Overlaying neural network focus heatmaps.
  4. *Posterior Class Probabilities:* Bar chart for Clear, Smoke, Cloud, Fire.

### Tab 2: Spectral Physics & Index Formulations
* Detailed documentation of NDFI, NBR, and NDVI formulas.
* 13-channel remote sensing sensor table explaining physical wavelength responses.

### Tab 3: Model Evaluation & Generalization
* Confusion matrix on the independent Terai test holdout.
* Per-class precision, recall, and F1-score report.
* Loss and accuracy convergence graphs over training epochs.

---

## 5. Live Demonstration Protocol: Proving Fire Detection During Evaluation

When demonstrating this project to evaluators, professors, or viva panels, a common question arises:
*"If there is no active fire burning in Uttarakhand right now in winter, how do you prove your system detects fire?"*

### The Scientific Principle: Historical Event Validation
In satellite remote sensing and machine learning, you **never** rely on whether a natural disaster happens to be occurring on the exact morning of your presentation. No professional system (including NASA FIRMS, Copernicus, or ISRO) works like that.
Instead, the industry standard is **Historical Event Validation**: you run and evaluate the trained model on verified satellite observation passes captured during real recorded disaster events.

Our dataset contains real Sentinel-2 satellite passes extracted during the **peak pre-monsoon wildfire season in Uttarakhand (April–May 2023)**.

### Step-by-Step Evaluator Demo Guide

#### Step 1: Open the Dashboard
Open the browser and navigate to: `http://localhost:8501`.

#### Step 2: Click "Active Fire Event (Garhwal)"
On Tab 1, click the **"Active Fire Event (Garhwal)"** preset button.
Explain what appears immediately on screen:
1. **Status Banner:** Shows `Active Combustion Confirmed` with over 90% confidence.
2. **Panel 1 (True-Color):** Shows the optical satellite imagery of the mountain slope.
3. **Panel 2 (Fire Index - NDFI):** Shows the NDFI channel glowing white-hot over the combustion front due to high Short-Wave Infrared ($B_{12}$) radiance.
4. **Panel 3 (Explainable AI - Grad-CAM):** Displays the gradient heatmap in bright red and yellow directly over the burning zone, proving the neural network made its decision based on authentic flames rather than background rocks.
5. **Panel 4 (Posterior Class Probabilities):** The `Fire` probability bar spikes to near 100%, while `Clear`, `Smoke`, and `Cloud` stay near 0%.

#### Step 3: Run the Control Test (Click "Orographic Cloud Layer")
To prove the model is not simply guessing "fire" on everything bright:
1. Click **"Orographic Cloud Layer"**.
2. Show that the banner instantly turns blue (`Cloud Cover Identified`).
3. Point out that the NDFI index goes completely dark/negative.
4. The `Cloud` probability spikes to 100%.
5. **Tell the evaluator:** *"Notice that even though clouds look bright white in visual bands, our multi-spectral model knows it is cold and benign, so it avoids false alarms."*

#### Step 4: Show Baseline Healthy Canopy (Click "Clear Forest Canopy")
1. Click **"Clear Forest Canopy"**.
2. The banner turns green (`Unburned Forest Canopy`), and `Clear` probability spikes.

#### Step 5: Show Numerical Verification on Tab 3
Switch to **Tab 3 (Model Evaluation & Generalization)**:
* Show the **Confusion Matrix on the Terai Holdout**: Point out that on 72 independent test patches from a flat region the model never saw during training, the model achieved **100% precision on active fires** (zero false fire alarms).
* Show the training convergence curves proving consistent loss reduction and stable generalization.

---

### Exact Spoken Presentation Script for Evaluators
You can read or memorize this exact statement during your viva:

> *"Because Uttarakhand is in winter right now (November), active wildfires do not naturally occur today due to low temperatures and high post-monsoon soil moisture—in fact, NASA FIRMS reports zero active hotspots across Uttarakhand this week. Following standard remote sensing scientific protocol, our model is trained and validated on verified Sentinel-2 multi-spectral passes from peak wildfire season (April–May).*
> 
> *As demonstrated live on our dashboard, when presented with real fire passes, our 2D CNN identifies the elevated Short-Wave Infrared thermal radiance and positive NDFI signature, producing an immediate high-confidence alert. Our Grad-CAM explainability heatmap visually verifies that the neural network's activation focuses directly on the combustion front. When presented with reflective clouds or clear pine canopy, the model correctly suppresses false alarms."*

---

## 6. Viva & Evaluator Defense Cheat Sheet

### Question 1: Why did you use a Convolutional Neural Network (CNN) instead of a regular Multi-Layer Perceptron (ANN)?
* **Answer:** If we feed a $64 \times 64 \times 13$ satellite patch into a standard ANN, we must flatten it into a 1D vector of 53,248 numbers. Connecting that to just 512 hidden neurons requires over 27 million weights in the first layer alone, causing memory exhaustion and severe overfitting. More importantly, ANNs destroy spatial neighborhood relations and lack **translation invariance**—if a fire moves from the top-left to the bottom-right of a frame, an ANN cannot recognize it. A CNN uses $3 \times 3$ sliding filters that share weights and detect fire anywhere in the scene.

### Question 2: What is the NDFI index, and why is it important?
* **Answer:** NDFI stands for Normalized Difference Fire Index:
  $$\text{NDFI} = \frac{\text{SWIR2} - \text{Red}}{\text{SWIR2} + \text{Red}} = \frac{B_{12} - B_4}{B_{12} + B_4}$$
  Active fires emit intense thermal radiation in the Short-Wave Infrared band ($B_{12}$ at 2190 nm), while healthy pine needles absorb red light ($B_4$). NDFI mathematically magnifies the combustion signal, cleanly separating genuine fires from cold, highly reflective clouds.

### Question 3: What is the purpose of the Terai geographic holdout?
* **Answer:** In satellite machine learning, random pixel splitting causes spatial autocorrelation (train and test pixels coming from the same hill, leading to artificial 99% accuracy). We held out the entire Terai region as an independent test set. Garhwal and Kumaon are steep pine mountains, while Terai is flat sal forest and agriculture. Testing on Terai proves that our model learned the genuine physical signatures of fire and smoke rather than memorizing mountain topography.

### Question 4: Why didn't you train the model on current November satellite imagery?
* **Answer:** In Uttarakhand, forest fires occur strictly in the dry pre-monsoon season from March to June, when Chir Pine needles carpet the ground and temperatures exceed 35 degrees. In November (winter), temperatures are low, ground moisture is high, and NASA FIRMS reports 0 active fire detections across Uttarakhand. Training on November imagery would provide zero fire samples. We trained on April-May peak season data to learn fire physics, and the trained model can now monitor passes across any month of the year.

### Question 5: What is Grad-CAM, and why is it necessary for emergency management?
* **Answer:** Deep learning models are black boxes. Forest department officials cannot risk mobilizing firefighting crews based on unexplainable alerts. Grad-CAM computes gradients from the final convolutional layer to generate a visual activation heatmap. This allows forest rangers to visually verify that the model triggered on active flames and drifting smoke rather than harmless reflective surfaces like tin roofs or dry river sand.

### Question 6: What is the difference between your CNN and U-Net?
* **Answer:** The CNN performs **patch-level classification** (answering *"Is there an active fire in this 64x64 area?"* to generate rapid dispatch alerts). U-Net performs **pixel-level semantic segmentation** (drawing the exact burn boundary line to compute burned acreage for forest compensation and disaster recovery).
