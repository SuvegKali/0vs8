# 🔢 Handwritten Digit Classifier: 0 vs 8

A scikit-learn model that classifies handwritten digits as **0** or **8**, served through an interactive Streamlit app with a drawing canvas.

## How it works

- **Preprocess** each image: grayscale → resize 128×128 → contrast/sharpen/blur → OTSU threshold → flatten to 16,384 pixel features.
- **Add 8 shape features** (edge density, centroid, contour area, circularity, etc.) → 16,392 total.
- **Model:** `StandardScaler → SelectKBest(10k) → RandomForest`.
- **Data:** 400 balanced samples (200 each), hand-drawn by me one instance at a time and compiled into the PDF sheets in this repo.
- **Accuracy:** ~99.75% cross-validation, 100% on the test set.

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open it, draw a **0** or **8** on the canvas, and click **Predict**.

> Uses `scikit-learn==1.7.2` (pinned) — the model was trained with this version, and loading the `.pkl` with a different one may fail.

## Deploy (free hosting)

### Streamlit Community Cloud
1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, pick this repo, set the main file to `app.py`, and deploy.
4. You get a public `https://<name>.streamlit.app` URL to share. It reads `requirements.txt` automatically and redeploys on every push.

### Hugging Face Spaces
1. Create a new **Space** → SDK: **Streamlit**.
2. Upload the repo files (or link the GitHub repo), keeping `app.py`, `requirements.txt`, and `digit_classifier_model.pkl` at the root.
3. The Space builds and serves it at a public URL automatically.

> Both give a **publicly reachable app URL** even if the source repo is private — the running app is not gated by repo visibility.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit web app |
| `machine.ipynb` | Training pipeline |
| `digit_classifier_model.pkl` | Trained model |
| `*Training*/*Validation*/*Test*.pdf` | Dataset |
