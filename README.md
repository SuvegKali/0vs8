# 🔢 Handwritten Digit Classifier: 0 vs 8

A machine learning project that classifies handwritten digits as either **0** or **8**. It includes the full pipeline — from raw PDF scans of handwritten digits, through image preprocessing and feature engineering, to a trained scikit-learn model served in an interactive Streamlit web app with a drawing canvas.

---

## ✨ Features

- **Interactive web app** — draw a digit on a canvas and get an instant prediction with confidence scores.
- **End-to-end pipeline** — PDF ingestion → preprocessing → feature extraction → model training → deployment.
- **Robust preprocessing** — contrast enhancement, sharpening, Gaussian blur, and OTSU thresholding for consistent binarized inputs.
- **Hybrid feature set** — 16,384 raw pixel features combined with 8 engineered shape/statistical features.
- **Model comparison** — the notebook trains and evaluates multiple classifiers (Random Forest, SVM, Logistic Regression, KNN, MLP) before selecting the best.

---

## 📁 Project Structure

```
0vs8
├─ app.py                                   # Streamlit web app (drawing canvas + live prediction)
├─ machine.ipynb                            # Training notebook (data prep, feature engineering, model training)
├─ digit_classifier_model.pkl              # Trained model pipeline (used by app.py)
├─ models/
│  ├─ load_model_template.py               # Snippet for loading the model + metadata
│  └─ robust_digit_classifier_metadata.json # Model config, performance metrics, preprocessing steps
├─ ZeroTraining140.pdf / EightTraining140.pdf   # Training data (handwritten digits, 140 each)
├─ ZeroValidation30.pdf / EightValidation30.pdf # Validation data (30 each)
├─ ZeroTest30.pdf / EightTest30.pdf         # Test data (30 each)
└─ practice/                                # Python virtual environment (local)
```

---

## 🧠 How It Works

### 1. Data
Handwritten digits are stored as PDF sheets — one set each for training, validation, and testing. The notebook extracts individual digit images from these PDFs.

- **Classes:** Zero (0) and Eight (8)
- **Total samples:** 400 (balanced — 200 zeros, 200 eights)
- **Split:** 340 training / 60 test

### 2. Preprocessing
Every image (drawn or extracted) is normalized through the same pipeline so training and inference match:

1. Convert to grayscale
2. Resize to **128×128** pixels
3. Contrast enhancement (factor 2.0)
4. Sharpening filter
5. Gaussian blur (3×3 kernel)
6. **OTSU thresholding** (binarization)
7. Flatten to **16,384** pixel features
8. Normalize to the 0–1 range

### 3. Feature Engineering
In addition to raw pixels, **8 shape/statistical features** are extracted with OpenCV:

`Mean Intensity`, `Std Intensity`, `Edge Density`, `Centroid X`, `Centroid Y`, `Number of Contours`, `Contour Area`, `Circularity`

This gives a total of **16,392** input features.

### 4. Model
The final model is a scikit-learn `Pipeline`:

```
StandardScaler → SelectKBest (top 10,000 features) → RandomForestClassifier
```

**Random Forest parameters:** `n_estimators=100`, `max_depth=10`, `min_samples_split=10`, `min_samples_leaf=5`, `random_state=42`

### 5. Performance
| Metric | Value |
| --- | --- |
| Cross-validation accuracy | **99.75%** (±0.5%) |
| Test accuracy | **100%** |
| Generalization gap | 0.0 |

> Note: metrics are on a small, clean dataset (400 samples) — expect more variation on real-world handwriting.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.13 (the model was trained with scikit-learn 1.7.2)

### Installation

```bash
# Clone / open the project
cd 0vs8

# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install streamlit streamlit-drawable-canvas numpy pillow opencv-python \
            scikit-learn==1.7.2 matplotlib seaborn jupyter PyMuPDF
```

### Run the Web App

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`), draw a **0** or **8** on the canvas, and click **🔍 Predict Digit**.

### Explore / Retrain

Open `machine.ipynb` in Jupyter to walk through data extraction, preprocessing, feature engineering, model comparison, and model export.

```bash
jupyter notebook machine.ipynb
```

---

## 💡 Drawing Tips

- **Zeros:** draw complete, closed circles/ovals, centered on the canvas.
- **Eights:** draw two connected circles with a clear connection point.
- Use a stroke width around **15px** and avoid extra strokes for best results.

---

## 🛠️ Tech Stack

- **Python** · **scikit-learn** — modeling
- **OpenCV** · **Pillow** · **NumPy** — image processing & feature extraction
- **Streamlit** · **streamlit-drawable-canvas** — interactive web UI
- **Jupyter** — training & experimentation
- **PyMuPDF** — extracting digit images from PDFs

---

## 📌 Notes

- `app.py` looks for the model at `digit_classifier_model.pkl` (with a few fallback names). If no model file is found, it falls back to a dummy model that returns random predictions for demonstration.
- The preprocessing in `app.py` mirrors the notebook exactly — keeping them in sync is essential for accurate predictions.
