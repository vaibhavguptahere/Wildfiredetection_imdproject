# Labeling instructions
Open `outputs/patch_index.csv` and the corresponding preview `data/patches/<patch_id>.png`. Fill `outputs/labels.csv` so every patch ID has one of these exact labels:
- `fire`: credible visible/active fire evidence matched closely in time to the scene.
- `smoke`: a visible smoke plume, manually verified or supported by another verified label source.
- `cloud`: genuinely cloud-dominated patch; do not automatically label snow or haze as cloud.
- `clear`: usable patch with no fire, smoke, or cloud contamination.
- `exclude`: ambiguous, mixed, invalid, or uncertain patch. The dataset builder ignores it.

FIRMS is a candidate fire reference, not a reliable label for every pixel or all four classes. Record the reason in `review_notes`. Keep the Terai test region independent from training/model selection. For a publishable evaluation, also group train/validation by event or scene to avoid near-duplicate patches crossing splits.
