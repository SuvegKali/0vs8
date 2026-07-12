# 🔢 Handwritten Digit Classifier: 0 vs 8

A scikit-learn model that classifies handwritten digits as **0** or **8**, served through an interactive Streamlit app with a drawing canvas.

## How it works

- **Preprocess** each image: grayscale → resize 128×128 → contrast/sharpen/blur → OTSU threshold → flatten to 16,384 pixel features.
- **Add 8 shape features** (edge density, centroid, contour area, circularity, etc.) → 16,392 total.
- **Model:** `StandardScaler → SelectKBest(10k) → RandomForest`.
- **Data:** 400 balanced samples (200 each), extracted from the PDF sheets in this repo.
- **Accuracy:** ~99.75% cross-validation, 100% on the test set.

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install streamlit streamlit-drawable-canvas numpy pillow opencv-python scikit-learn matplotlib jupyter PyMuPDF

streamlit run app.py
```

Draw a **0** or **8** on the canvas and click **Predict**.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit web app |
| `machine.ipynb` | Training pipeline |
| `digit_classifier_model.pkl` | Trained model |
| `*Training*/*Validation*/*Test*.pdf` | Dataset |
