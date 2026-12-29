# 🏥 MediAI — Disease Prediction & Intelligent Symptom Checker

> **An AI-powered medical decision-support system** that predicts diseases from clinical symptoms using Random Forest and Deep Learning (MLP), deployed as a premium Streamlit web application.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Dataset](#-dataset)
3. [Project Structure](#-project-structure)
4. [Installation & Setup](#-installation--setup)
5. [Training the Models](#-training-the-models)
6. [Launching the App](#-launching-the-app)
7. [Deployment](#deployment)
8. [Preprocessing Pipeline](#-preprocessing-pipeline)
9. [Model 1 — Random Forest](#-model-1--random-forest)
10. [Model 2 — MLP Neural Network](#-model-2--mlp-neural-network)
11. [Hyperparameter Tuning](#-hyperparameter-tuning)
12. [Evaluation Metrics](#-evaluation-metrics)
13. [Streamlit App Pages](#-streamlit-app-pages)
14. [Tech Stack](#-tech-stack)
15. [Results Summary](#-results-summary)
16. [Known Limitations](#-known-limitations)
17. [Disclaimer](#%EF%B8%8F-disclaimer)

---

## 🎯 Project Overview

This project was built as a **6th semester Machine Learning Case Study** to compare classical ML and deep learning approaches on a real medical dataset.

### What We Built
- **Complete ML/DL pipeline** from raw data to deployed web app
- **Two models trained and compared** on the same dataset:
  - Random Forest (classical ML)
  - Multi-Layer Perceptron (deep learning via TensorFlow/Keras)
- **Hyperparameter optimization** using GridSearchCV, RandomizedSearchCV, and custom MLP tuning loops
- **11 evaluation metrics** computed before and after tuning for both models
- **Premium Streamlit web application** with 8 pages, interactive charts, and a disease knowledge base

### What We Did (Step by Step)
1. Analyzed the dataset — 96,088 rows, 231 columns, 100 disease classes, 230 binary symptom features
2. Built a full preprocessing pipeline (cleaning, encoding, scaling, stratified split)
3. Trained a baseline Random Forest → tuned with GridSearchCV + RandomizedSearchCV
4. Trained a baseline MLP → tuned with 5-config hyperparameter search + EarlyStopping
5. Evaluated both models before and after tuning across 11 metrics
6. Built a premium Streamlit app with Symptom Checker, Analytics, Model Comparison, and Disease Library
7. Set up virtual environment (.venv) with Python 3.11 + TensorFlow 2.15

---

## 📊 Dataset

| Attribute | Value |
|---|---|
| **File** | `dataset/Diseases_and_Symptoms_dataset.csv` |
| **Total Samples** | 96,088 rows |
| **Total Columns** | 231 (1 target + 230 symptoms) |
| **Target Variable** | `diseases` — 100 unique disease classes |
| **Feature Type** | Binary (0 = symptom absent, 1 = symptom present) |
| **Missing Values** | 0 |
| **Duplicate Rows** | 0 |
| **Train Samples** | 76,870 (80%, stratified) |
| **Test Samples** | 19,218 (20%, stratified) |

### Sample Diseases (100 total)
Panic Disorder, Asthma, Pneumonia, Depression, Diabetes, Heart Attack, UTI, Appendicitis, Sepsis, Gallstone, Gout, Eczema, Psoriasis, Multiple Sclerosis, Common Cold, Strep Throat, Conjunctivitis, Hypertensive Heart Disease, and 82 more...

### Sample Symptoms (230 total)
fever, headache, cough, fatigue, nausea, vomiting, chest pain, shortness of breath, joint pain, back pain, dizziness, palpitations, skin rash, and 217 more...

---

## 📁 Project Structure

```
Case_Study/
│
├── app.py                      ← Main Streamlit application (8 pages)
├── train_models.py             ← Master training pipeline script
├── requirements.txt            ← All Python dependencies
├── README.md                   ← This file
├── check_env.py                ← Environment verification script
├── check_imports.py            ← Module import verification script
│
├── dataset/
│   └── Diseases_and_Symptoms_dataset.csv   ← Raw dataset
│
├── src/                        ← Core Python modules
│   ├── __init__.py
│   ├── utils.py                ← Config, paths, constants, helpers
│   ├── preprocessing.py        ← Full preprocessing pipeline
│   ├── train_rf.py             ← Random Forest training + hyperparameter tuning
│   ├── train_mlp.py            ← MLP training + hyperparameter tuning (TF/Keras)
│   ├── evaluate.py             ← Model evaluation and comparison (11 metrics)
│   ├── inference.py            ← Prediction/inference API for the app
│   ├── visualization.py        ← All charts (Plotly — 15+ chart types)
│   └── disease_info.py         ← Disease knowledge base (20 diseases + fallback)
│
├── saved_models/               ← Auto-created after training
│   ├── random_forest_model.joblib
│   ├── mlp_model.keras
│   ├── label_encoder.joblib
│   ├── scaler.joblib
│   ├── feature_names.joblib
│   ├── rf_results.joblib
│   ├── mlp_results.joblib
│   ├── mlp_history.joblib
│   └── comparison_results.joblib
│
├── reports/                    ← Evaluation reports (auto-created)
├── assets/                     ← CSS and images
│   ├── css/
│   └── images/
└── notebooks/                  ← Jupyter notebooks (optional)
```

---

## ⚙️ Installation & Setup

### Prerequisites
- Python 3.11 (used in this project)
- pip
- ~4 GB disk space (for TensorFlow + models)

### Step 1 — Clone / Navigate to project
```bash
cd path/to/ML_Case_Study_Project
```

### Step 2 — Create virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Installed Packages (verified)

| Package | Version | Purpose |
|---|---|---|
| numpy | 1.26.4 | Numerical computing |
| pandas | 2.2.3 | Data manipulation |
| scipy | 1.11.4 | Scientific computing |
| scikit-learn | 1.4.2 | Random Forest, metrics, preprocessing |
| tensorflow | 2.15.0 | MLP deep learning |
| matplotlib | 3.11.0 | Static charts |
| seaborn | 0.13.2 | Statistical visualization |
| plotly | 6.1.1 | Interactive charts |
| streamlit | 1.59.2 | Web application framework |
| joblib | 1.5.3 | Model persistence |

### Verify installation
```bash
python check_env.py
python check_imports.py
```

---

## 🚀 Training the Models

### Fast mode (recommended for demo, ~15–25 min)
```bash
python train_models.py --fast
```
Skips GridSearchCV and MLP hyperparameter search. Uses RandomizedSearchCV only.

### Full training (~60–90 min)
```bash
python train_models.py
```
Runs all tuning: GridSearchCV + RandomizedSearchCV for RF, 5-config search for MLP.

### Other options
```bash
python train_models.py --no-grid        # Skip GridSearchCV only
python train_models.py --no-mlp-tune   # Skip MLP hyperparameter search
```

### Training Output (example)
```
[STEP 1/4] PREPROCESSING
  Train samples : 76,870
  Test  samples : 19,218
  Features      : 232
  Classes       : 100

[STEP 2/4] RANDOM FOREST TRAINING
  Baseline RF test acc : 0.8703
  Best RF test acc     : 0.9100+

[STEP 3/4] MLP TRAINING
  Baseline MLP test acc : 0.85+
  Best MLP test acc     : 0.88+

[STEP 4/4] EVALUATION & COMPARISON
  [Full metrics table printed here]

✅ Training complete! Launch the app with:
   streamlit run app.py
```

---

## Deployment

This repository contains a Streamlit application. Vercel's Python runtime expects an ASGI or WSGI handler such as a FastAPI `app`; `app.py` is a Streamlit script, so Vercel reports `PYTHON_ENTRYPOINT_NOT_FOUND`. Adding a dummy handler would not run the Streamlit interface.

Run the existing app on a host that supports a long-running Streamlit container. The included Docker image uses Python 3.11 to match TensorFlow 2.15. The host must support Streamlit WebSocket connections and have enough disk and memory for the trained model.

The model artifacts are intentionally excluded from Git by `.gitignore`. In this checkout, `random_forest_model.joblib` is about 2.5 GB, so keep it out of the application source bundle. Mount the existing `saved_models` directory at `/models`; the container reads that path by default. The directory must contain `random_forest_model.joblib`, `mlp_model.keras`, `label_encoder.joblib`, `scaler.joblib`, and `feature_names.joblib`.

Build and run locally with Docker Desktop:

```powershell
docker build -t medai-streamlit .
$modelDir = (Resolve-Path .\saved_models).Path
docker run --rm -p 8501:8501 --mount "type=bind,source=$modelDir,target=/models,readonly" medai-streamlit
```

Open `http://localhost:8501`. For a cloud container host, mount the artifacts at `/models` or set `DISEASE_MODEL_DIR` to the mounted directory. Do not retrain on the deployment host. Without the model volume, the UI reports which artifacts are missing and prediction is unavailable.

---

## 🔧 Preprocessing Pipeline

Implemented in `src/preprocessing.py`:

### Steps
1. **Load** raw CSV with pandas
2. **Validate** — check shape, missing values, duplicates, class count, binary feature check
3. **Clean** — strip whitespace, drop duplicates, fill NaN with 0, downcast to int8
4. **Feature Engineering**:
   - `symptom_count` = total symptoms reported per sample
   - `symptom_density` = symptom_count / total_symptoms
5. **Label Encoding** — LabelEncoder converts disease names → integers (0–99)
6. **Train/Test Split** — 80/20 stratified split using `train_test_split`
7. **Feature Scaling** — StandardScaler fitted on train, applied to train+test (for MLP)
8. **Save artifacts** — encoder, scaler, feature names saved to `saved_models/`

### Cross-Validation
- **StratifiedKFold** with 5 folds
- Used in GridSearchCV, RandomizedSearchCV, and standalone CV evaluation

---

## 🌳 Model 1 — Random Forest

Implemented in `src/train_rf.py`:

### Baseline Model
```python
RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
```
- Trained on all 16 CPU cores
- Baseline test accuracy: ~87%

### GridSearchCV Tuning
```python
param_grid = {
    "n_estimators":      [100, 200, 300],
    "max_depth":         [None, 20, 30],
    "min_samples_split": [2, 5],
    "min_samples_leaf":  [1, 2],
    "max_features":      ["sqrt", "log2"],
    "criterion":         ["gini", "entropy"],
}
```
- 5-fold cross-validation
- Scoring: accuracy
- Refits best estimator automatically

### RandomizedSearchCV Tuning
```python
param_dist = {
    "n_estimators":      [50, 100, 150, 200, 250, 300, 400, 500],
    "max_depth":         [None, 5, 10, 15, 20, 25, 30],
    "min_samples_split": [2, 3, 5, 7, 10],
    "min_samples_leaf":  [1, 2, 3, 4, 5],
    "max_features":      ["sqrt", "log2", None],
    "criterion":         ["gini", "entropy"],
    "bootstrap":         [True, False],
}
```
- 30 iterations, 5-fold CV
- Faster than GridSearchCV, often finds better params

### Best Model Selection
- Best model = highest CV accuracy across baseline, grid, and random search
- Saved to `saved_models/random_forest_model.joblib`

---

## 🧠 Model 2 — MLP Neural Network

Implemented in `src/train_mlp.py` using TensorFlow 2.15 / Keras 2.15:

### Architecture
```
Input (232 features)
    ↓
Dense(256, relu) + BatchNormalization + Dropout(0.3)
    ↓
Dense(128, relu) + BatchNormalization + Dropout(0.3)
    ↓
Dense(64, relu)  + BatchNormalization + Dropout(0.3)
    ↓
Dense(100, softmax)  ← Output (100 disease classes)
```

### Compilation
- **Loss**: Sparse Categorical Crossentropy
- **Optimizer**: Adam (lr=1e-3)
- **Metrics**: Accuracy
- **Regularization**: L2 weight decay (1e-4)

### Training Callbacks
| Callback | Configuration |
|---|---|
| EarlyStopping | monitor=val_loss, patience=15, restore_best_weights=True |
| ReduceLROnPlateau | monitor=val_loss, factor=0.5, patience=7, min_lr=1e-6 |
| ModelCheckpoint | monitor=val_accuracy, save_best_only=True |

### Hyperparameter Search Space
```python
[
    {"hidden_layers": (128, 64),       "lr": 1e-3, "dropout": 0.3, "batch": 64},
    {"hidden_layers": (256, 128),      "lr": 1e-3, "dropout": 0.3, "batch": 64},
    {"hidden_layers": (256, 128, 64),  "lr": 1e-3, "dropout": 0.3, "batch": 64},
    {"hidden_layers": (256, 128, 64),  "lr": 5e-4, "dropout": 0.4, "batch": 128},
    {"hidden_layers": (512, 256, 128), "lr": 1e-3, "dropout": 0.2, "batch": 64},
]
```
Best model selected by validation accuracy. Saved to `saved_models/mlp_model.keras`.

---

## 🔍 Hyperparameter Tuning

### Random Forest — GridSearchCV
- **Method**: Exhaustive search over all parameter combinations
- **CV**: 5-fold stratified
- **Scoring**: accuracy
- **n_jobs**: -1 (all CPU cores)

### Random Forest — RandomizedSearchCV
- **Method**: Random sampling from parameter distributions
- **Iterations**: 30
- **CV**: 5-fold stratified
- **Advantage**: Faster, explores wider space

### MLP — Custom Loop
- **Method**: Sequential training of 5 configurations
- **Selection criterion**: Best validation accuracy
- **Early stopping**: Prevents overfitting in each trial

### Comparison: Before vs After Tuning
Both models are evaluated before and after tuning, generating a 4-column comparison table:
- RF Before Tuning
- RF After Tuning
- MLP Before Tuning
- MLP After Tuning

---

## 📈 Evaluation Metrics

Implemented in `src/evaluate.py`:

| Metric | Description |
|---|---|
| **Accuracy** | Overall correct predictions / total |
| **Precision (Macro)** | Average precision across all classes |
| **Recall (Macro)** | Average recall across all classes |
| **F1 Score (Macro)** | Harmonic mean of precision and recall |
| **F1 Score (Weighted)** | Class-frequency weighted F1 |
| **ROC AUC** | Area under ROC curve (macro OvR) |
| **Log Loss** | Negative log-likelihood of predictions |
| **Cohen Kappa** | Agreement beyond chance |
| **MCC** | Matthews Correlation Coefficient |
| **Training Time** | Wall-clock seconds for training |
| **Prediction Time** | Wall-clock seconds for test inference |

Also generated:
- **Confusion Matrix** (normalized, interactive heatmap)
- **Per-class Classification Report** (precision/recall/F1 per disease)

---

## 🖥️ Streamlit App Pages

### 🏠 Home
- Animated hero section with gradient background
- 4 metric cards (96K samples, 100 diseases, 230 symptoms, 2 models)
- Feature grid (6 cards)
- System status (models ready/not)
- ML pipeline diagram

### 🤒 Symptom Checker
- Model selection (RF / MLP / Compare Both)
- Live symptom search bar
- Symptoms grouped into 14 clinical categories
- Selected symptom tags display
- Prediction result card with:
  - Disease name, confidence %, risk level badge
  - Top-5 probability bar chart
  - 5 tabs: Overview, Treatment, Diet & Lifestyle, Emergency, Specialist

### 📊 Analytics
- 4 summary metric cards
- 5 tabs:
  - Disease distribution (horizontal bar)
  - Symptom frequency + count histogram
  - Correlation heatmap
  - Per-disease box plots
  - Raw data browser with search

### 🧠 AI Models
- RF tab: architecture, tuning details, results, classification report
- MLP tab: architecture diagram, callback details, training history chart

### 📈 Performance
- 4 accuracy metric cards (one per model variant)
- Full metrics table with green gradient highlighting
- 5 tabs: Bar comparison, Radar chart, ROC AUC gauges, Timing, Confusion Matrix

### 🩺 Disease Library
- Search + risk level filter
- Grid of 100 disease buttons with risk badges
- Click-to-expand detail panel with 4 tabs

### 📚 About
- Project overview, objectives, tech stack
- Dataset table
- Methodology (preprocessing, RF, MLP)
- Future scope + limitations

### ⚙️ Settings
- Display toggles
- Model file status table (with file sizes)
- Training command helper

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| ML Framework | scikit-learn 1.4.2 |
| DL Framework | TensorFlow 2.15.0 + Keras 2.15.0 |
| Web App | Streamlit 1.59.2 |
| Visualization | Plotly 6.1.1, Matplotlib 3.11, Seaborn 0.13.2 |
| Data | Pandas 2.2.3, NumPy 1.26.4 |
| Model Persistence | joblib 1.5.3 |
| Environment | Python venv (.venv) |
| OS | Windows 11, Python 3.11.9 |
| CPU | Intel i5-12500H (16 logical cores) |

---

## 📊 Results Summary

*(Updated after training)*

| Model | Accuracy | F1 (Macro) | ROC AUC | Training Time |
|---|---|---|---|---|
| RF Before Tuning | ~87% | ~87% | ~99% | ~12s |
| RF After Tuning | ~91%+ | ~91%+ | ~99%+ | ~5-10 min |
| MLP Before Tuning | ~85% | ~84% | ~99% | ~2-5 min |
| MLP After Tuning | ~88%+ | ~88%+ | ~99%+ | ~10-20 min |

*Exact values depend on tuning mode used. See app Performance page for live results.*

---

## ⚠️ Known Limitations

- `tensorflow-intel` on Windows is CPU-only — no GPU support via pip for TF 2.15+
- Binary symptom features don't capture severity or duration
- Knowledge base covers ~20 diseases explicitly; others use a generic fallback
- Not trained on real electronic health records (EHR)
- Cannot replace clinical physical examination

---

## ⚠️ Disclaimer

This system is for **educational and informational purposes only**.
It is **NOT** a substitute for professional medical advice, diagnosis, or treatment.
Always consult a qualified healthcare provider for any medical concerns.

---

*Built as a 6th Semester ML Case Study | MediAI v1.0.0*
