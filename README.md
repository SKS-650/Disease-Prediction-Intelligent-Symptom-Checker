<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Inter&weight=900&size=42&duration=3000&pause=800&color=7C3AED&center=true&vCenter=true&width=800&lines=🏥+MediAI+Disease+Prediction;🤖+AI+%2B+Machine+Learning+%2B+Medicine;🧬+Intelligent+Symptom+Checker" alt="Typing SVG" />

<br/>

# 🏥 MediAI — AI-Powered Disease Prediction Platform

<p align="center">
  <strong>An intelligent symptom-to-disease prediction system built with Random Forest &amp; Deep Learning (MLP),<br/>deployed as a premium Streamlit web application.</strong>
</p>

<br/>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.15.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Streamlit-1.59.2-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Plotly-6.1.1-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly"/>
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Samples-96%2C088-7C3AED?style=for-the-badge" alt="Samples"/>
  <img src="https://img.shields.io/badge/Diseases-100_Classes-6D28D9?style=for-the-badge" alt="Diseases"/>
  <img src="https://img.shields.io/badge/Symptoms-230_Features-5B21B6?style=for-the-badge" alt="Symptoms"/>
  <img src="https://img.shields.io/badge/Models-2_AI_Models-4C1D95?style=for-the-badge" alt="Models"/>
  <img src="https://img.shields.io/badge/Metrics-11_Evaluated-3B0764?style=for-the-badge" alt="Metrics"/>
</p>

<br/>

> 🎓 **Built as a 6th Semester Machine Learning Case Study** — comparing classical ML vs. deep learning on a real medical symptom dataset.

</div>

---

## 📌 Table of Contents

<details>
<summary><b>Click to expand full contents</b></summary>

1. [🎯 Project Overview](#-project-overview)
2. [✨ Key Features](#-key-features)
3. [📊 Dataset](#-dataset)
4. [🗂️ Project Structure](#️-project-structure)
5. [🔄 ML Pipeline Diagram](#-ml-pipeline-diagram)
6. [🧠 Architecture Overview](#-architecture-overview)
7. [⚙️ Installation & Setup](#️-installation--setup)
8. [🚀 Training the Models](#-training-the-models)
9. [🌐 Launching the App](#-launching-the-app)
10. [🐳 Docker Deployment](#-docker-deployment)
11. [🔧 Preprocessing Pipeline](#-preprocessing-pipeline)
12. [🌳 Model 1 — Random Forest](#-model-1--random-forest)
13. [🧠 Model 2 — MLP Neural Network](#-model-2--mlp-neural-network)
14. [🔍 Hyperparameter Tuning](#-hyperparameter-tuning)
15. [📈 Evaluation Metrics](#-evaluation-metrics)
16. [🖥️ Streamlit App Pages](#️-streamlit-app-pages)
17. [🛠️ Tech Stack](#️-tech-stack)
18. [📊 Results Summary](#-results-summary)
19. [📁 Saved Model Artifacts](#-saved-model-artifacts)
20. [⚠️ Known Limitations](#️-known-limitations)
21. [⚠️ Disclaimer](#️-disclaimer)

</details>

---

## 🎯 Project Overview

**MediAI** is an end-to-end machine learning project that predicts diseases from binary symptom inputs. It combines the interpretability of a **Random Forest** classifier with the representational power of a **Multi-Layer Perceptron (MLP)** neural network, then serves both models through a sleek Streamlit web UI with interactive charts and a full disease knowledge base.

### 🏆 What We Built

| Component | Description |
|:---|:---|
| 🔄 **Full ML Pipeline** | Raw CSV → Cleaned → Engineered → Encoded → Scaled → Split → Trained → Evaluated → Deployed |
| 🌳 **Random Forest** | Baseline + GridSearchCV + RandomizedSearchCV tuning |
| 🧠 **MLP Neural Network** | 3-layer deep network with BatchNorm, Dropout, EarlyStopping, LR scheduling |
| 🔀 **Ensemble Mode** | Averages RF + MLP probability vectors for consensus predictions |
| 📊 **11 Evaluation Metrics** | Accuracy, F1, ROC AUC, Cohen Kappa, MCC, Log Loss, and more |
| 🖥️ **8-Page Streamlit App** | Symptom Checker, Analytics, Model Comparison, Disease Library |
| 🩺 **Disease Knowledge Base** | 100 diseases with causes, treatment, diet, emergency signs |
| 🐳 **Docker Container** | Production-ready Dockerfile with non-root user and mounted model volume |

---

## ✨ Key Features

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        🌟 MEDIAI FEATURES                               │
├──────────────────────┬──────────────────────────────────────────────────┤
│  🎯 Intelligent       │  Select symptoms → instant AI disease prediction │
│     Diagnosis         │  with Top-5 probability bar chart                │
├──────────────────────┼──────────────────────────────────────────────────┤
│  🔀 Dual Model        │  Compare RF and MLP predictions side-by-side     │
│     Comparison        │  with ensemble consensus averaging               │
├──────────────────────┼──────────────────────────────────────────────────┤
│  📋 14 Symptom        │  All 230 symptoms organized into clinical        │
│     Categories        │  categories with live search                     │
├──────────────────────┼──────────────────────────────────────────────────┤
│  📊 Rich Analytics    │  Disease distribution, symptom frequency,        │
│                       │  correlation heatmap, box plots, raw browser     │
├──────────────────────┼──────────────────────────────────────────────────┤
│  🩺 Disease Library   │  100 diseases with risk badges, description,     │
│                       │  causes, treatment, diet & emergency signs       │
├──────────────────────┼──────────────────────────────────────────────────┤
│  📈 Performance       │  Radar chart, ROC gauges, confusion matrix,      │
│     Dashboard         │  timing charts, before/after tuning comparison   │
└──────────────────────┴──────────────────────────────────────────────────┘
```

---

## 📊 Dataset

> 📁 `dataset/Diseases_and_Symptoms_dataset.csv`

### 📐 Dataset Statistics

| Attribute | Value |
|:---|:---:|
| 📏 **Total Samples** | 96,088 rows |
| 📐 **Total Columns** | 231 (1 target + 230 features) |
| 🧬 **Target Variable** | `diseases` — 100 unique disease classes |
| 🔢 **Feature Type** | Binary (0 = absent, 1 = present) |
| ❌ **Missing Values** | **0** ✅ |
| 🔁 **Duplicate Rows** | **0** ✅ |
| 🏋️ **Train Split** | 76,870 samples (80%, stratified) |
| 🧪 **Test Split** | 19,218 samples (20%, stratified) |

### 🧬 Sample Disease Classes (100 total)

```
Panic Disorder     • Asthma              • Pneumonia          • Depression
Diabetes           • Heart Attack        • UTI                • Appendicitis
Sepsis             • Gallstone           • Gout               • Eczema
Psoriasis          • Multiple Sclerosis  • Common Cold        • Strep Throat
Conjunctivitis     • Hypertensive Heart  • Migraine           • Epilepsy
... and 80 more diseases across all major medical categories
```

### 🤒 Sample Symptom Features (230 total)

```
fever • headache • cough • fatigue • nausea • vomiting • chest pain
shortness of breath • joint pain • back pain • dizziness • palpitations
skin rash • abdominal pain • loss of appetite • weight loss • sweating
blurred vision • memory loss • confusion • swelling • numbness ...
```

### 📊 Data Split Visualization

```
Total Dataset: 96,088 samples
├── 🏋️ Training Set ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 80%  (76,870)
│   ├── Training Proper ─────────────────────────────── 90%  (69,183)
│   └── MLP Internal Validation ─────────────────────── 10%  (7,687)
└── 🧪 Test Set ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 20%  (19,218)
```

---

## 🗂️ Project Structure

```
📁 ML_Case_Study_Project/
│
├── 🐍 app.py                         ← Main Streamlit app (8 pages, premium UI)
├── 🐍 train_models.py                ← Master training pipeline entry point
├── 📄 requirements.txt               ← Pinned Python dependencies
├── 📄 README.md                      ← This file
├── 🐳 Dockerfile                     ← Production container definition
├── 🐍 check_env.py                   ← Environment verification
├── 🐍 check_imports.py               ← Import verification
│
├── 📁 dataset/
│   └── 📊 Diseases_and_Symptoms_dataset.csv
│
├── 📁 src/                           ← Core module package
│   ├── 🐍 __init__.py
│   ├── 🐍 utils.py                   ← Config, paths, constants, helpers
│   ├── 🐍 preprocessing.py           ← Full preprocessing pipeline (10 steps)
│   ├── 🐍 train_rf.py                ← RF baseline + Grid + Random search
│   ├── 🐍 train_mlp.py               ← MLP baseline + 3-config HP search
│   ├── 🐍 evaluate.py                ← 11 metrics + comparison table
│   ├── 🐍 inference.py               ← Unified predict() API for the app
│   ├── 🐍 visualization.py           ← 15+ Plotly chart functions
│   └── 🐍 disease_info.py            ← Disease knowledge base (100 diseases)
│
├── 📁 saved_models/                  ← Auto-created after training
│   ├── 💾 random_forest_model.joblib (~2.5 GB)
│   ├── 💾 mlp_model.keras
│   ├── 💾 mlp_baseline_checkpoint.keras
│   ├── 💾 label_encoder.joblib
│   ├── 💾 scaler.joblib
│   ├── 💾 feature_names.joblib
│   ├── 💾 rf_results.joblib
│   ├── 💾 mlp_results.joblib
│   ├── 💾 mlp_history.joblib
│   └── 💾 comparison_results.joblib
│
├── 📁 assets/
│   ├── 📁 css/
│   └── 📁 images/
│       ├── 🖼️ rf_confusion_pneumonia.png
│       ├── 🖼️ rf_feature_importances_top25.png
│       └── 🖼️ logo.svg
│
├── 📁 notebooks/
│   └── 📓 rf_feature_importance.ipynb
│
└── 📁 reports/                       ← Evaluation reports (auto-generated)
```

---

## 🔄 ML Pipeline Diagram

```
                     ┌─────────────────────────────────────────────────────────┐
                     │                  🔄 MEDIAI ML PIPELINE                   │
                     └─────────────────────────────────────────────────────────┘

   📂 Raw CSV            🧹 Clean           🔧 Feature           ✂️ Stratified
  96,088 rows      ──►  & Validate    ──►  Engineering    ──►   Train/Test
  231 columns           (validate,        (symptom_count,       Split 80/20
                         dedupe, NaN)      density feat.)

        │                                                              │
        ▼                                                              ▼
  🏷️ Label               📐 Standard                        🌳 Random          🧠 MLP
  Encoding          ──►  Scaler         ──────────────►    Forest         +  Neural Net
  (100 classes)          (MLP only)                        Training           Training
                                                                │                 │
        ┌───────────────────────────────────────────────────────┘                 │
        │                                                                          │
        ▼                                                                          ▼
  🔍 GridSearch +         📋 5-Config                      📊 11 Metrics    🔀 Ensemble
  RandomSearch      ──►  HP Search     ──────────────►    Evaluation  ──► Consensus
  Hyperparameter         (val_acc                         (before &         (avg proba)
  Tuning                  selection)                       after tuning)

        │
        ▼
  💾 Save Best           🚀 Streamlit                      🩺 Disease       🌐 Web App
  Models          ──►   App Deploy     ──────────────►    Library     ──►  Live Demo
  (joblib + keras)       8 Pages                           100 diseases
```

---

## 🧠 Architecture Overview

### 🌳 Random Forest Architecture

```
     INPUT (232 features)
          │
          ▼
   ┌──────────────────────────────────────────────────────┐
   │               RANDOM FOREST ENSEMBLE                  │
   │                                                        │
   │  🌲 Tree 1  🌲 Tree 2  🌲 Tree 3  ...  🌲 Tree N      │
   │  (each trained on bootstrap sample with sqrt features) │
   │                                                        │
   │   Each tree: Gini/Entropy splits, max_depth control   │
   └──────────────────────────────────────────────────────┘
          │
          ▼
   📊 Majority Vote → Soft Probabilities
          │
          ▼
   🧬 Predicted Disease (100 classes)
```

### 🧠 MLP Neural Network Architecture

```
   INPUT LAYER
   232 features ──────────────────────────────────────────► [232]
                                                              │
                                                           Dense(256, relu)
                                                           BatchNorm + Dropout(0.3)
                                                              │
                                                           Dense(128, relu)
                                                           BatchNorm + Dropout(0.3)
                                                              │
                                                           Dense(64, relu)
                                                           BatchNorm + Dropout(0.3)
                                                              │
                                                           Dense(100, softmax)
                                                              │
   OUTPUT LAYER                                               ▼
   100 disease classes ◄─────────────────────────────── [100 probabilities]

   Loss:      Sparse Categorical Crossentropy
   Optimizer: Adam (lr=1e-3, L2=1e-4)
   Metrics:   Accuracy
```

---

## ⚙️ Installation & Setup

### 📋 Prerequisites

| Requirement | Minimum | Used |
|:---|:---:|:---:|
| 🐍 Python | 3.9+ | **3.11** |
| 💾 Disk Space | 4 GB | ~6 GB (with TF + models) |
| 🧠 RAM | 8 GB | 16 GB recommended |
| 💻 CPU | 4 cores | 16 logical cores (i5-12500H) |

### 🛠️ Step-by-Step Setup

**Step 1 — Navigate to project**
```bash
cd path/to/ML_Case_Study_Project
```

**Step 2 — Create virtual environment**
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows PowerShell
# source .venv/bin/activate   # macOS / Linux
```

**Step 3 — Install all dependencies**
```bash
pip install -r requirements.txt
```

**Step 4 — Verify installation**
```bash
python check_env.py
python check_imports.py
```

### 📦 Core Dependencies

| Package | Version | Purpose |
|:---|:---:|:---|
| 🔢 **numpy** | 1.26.4 | Numerical arrays |
| 🐼 **pandas** | 2.2.3 | Data manipulation |
| 🔬 **scipy** | 1.11.4 | Scientific computing |
| 🌳 **scikit-learn** | 1.4.2 | RF, metrics, preprocessing, CV |
| 🧠 **tensorflow** | 2.15.0 | MLP deep learning |
| 📊 **matplotlib** | 3.11.0 | Static visualization |
| 🎨 **seaborn** | 0.13.2 | Statistical plots |
| 📈 **plotly** | 6.1.1 | Interactive charts (15+ types) |
| 🌐 **streamlit** | 1.59.2 | Web application framework |
| 💾 **joblib** | 1.5.3 | Model persistence & parallelism |

---

## 🚀 Training the Models

### ⚡ Fast Mode (Recommended for Demo)

```bash
python train_models.py --fast
```
> Skips GridSearchCV, runs only RandomizedSearchCV for RF + 3-config MLP search.
> Approximate time: **15–25 minutes** on 16-core CPU.

### 🔬 Full Training (All Tuning)

```bash
python train_models.py
```
> Runs GridSearchCV + RandomizedSearchCV for RF, full 3-config search for MLP.
> Approximate time: **60–90 minutes**.

### 🎛️ Granular Options

```bash
python train_models.py --no-grid        # Skip GridSearchCV only
python train_models.py --no-mlp-tune    # Skip MLP hyperparameter search
python train_models.py --fast           # Quickest path to trained models
```

### 📋 Training Output (Example)

```
════════════════════════════════════════════════════
  MEDIAI TRAINING PIPELINE
════════════════════════════════════════════════════

[STEP 1/4] PREPROCESSING
  ✅ Dataset loaded     : 96,088 rows × 231 columns
  ✅ Cleaned            : 0 duplicates, 0 missing
  ✅ Features engineered: +symptom_count, +symptom_density
  ✅ Labels encoded     : 100 disease classes
  ✅ Train/Test split   : 76,870 / 19,218 (stratified)
  ✅ Scaler fitted      : StandardScaler on train set

[STEP 2/4] RANDOM FOREST TRAINING
  Baseline RF test acc  : 0.8703
  GridSearchCV best acc : 0.8950+
  RandomSearch best acc : 0.9100+
  ✅ Best RF saved → saved_models/random_forest_model.joblib

[STEP 3/4] MLP TRAINING
  Baseline MLP test acc : 0.85+
  Trial 1/3 best val    : 0.86+
  Trial 2/3 best val    : 0.87+
  Trial 3/3 best val    : 0.88+
  ✅ Best MLP saved → saved_models/mlp_model.keras

[STEP 4/4] EVALUATION & COMPARISON
  ┌─────────────────────┬──────────┬─────────┬─────────┬─────────┐
  │ Metric              │ RF Before│ RF After│MLP Before│MLP After│
  ├─────────────────────┼──────────┼─────────┼──────────┼─────────┤
  │ Accuracy            │  0.8703  │  0.9100+│  0.8500+ │  0.8800+│
  │ F1 Macro            │  0.8703  │  0.9100+│  0.8400+ │  0.8800+│
  │ ROC AUC             │  0.9900+ │  0.9900+│  0.9900+ │  0.9900+│
  └─────────────────────┴──────────┴─────────┴──────────┴─────────┘

✅ Training complete! Launch with: streamlit run app.py
```

---

## 🌐 Launching the App

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** with the full 8-page interface.

---

## 🐳 Docker Deployment

The included Dockerfile builds a Python 3.11 container and listens on `PORT` (port 80 by default for Vercel). It copies the Streamlit theme config and the MLP/evaluation artifacts from `deployment_artifacts/` into `/models`; a mounted `saved_models/` volume can provide the full model set.

Use the **Dark mode** switch beside the page navigation to change between Bright and Dark themes. The selected theme applies to Streamlit controls, tables, charts, and content panels.

Vercel is explicitly configured to use its Container framework in `vercel.json`; this prevents framework detection from treating the Streamlit script as a Python function entrypoint.

### ⚙️ Model artifact layout

`deployment_artifacts/` contains the original trained MLP, shared preprocessing files, and saved evaluation results. These files are small enough to ship with the image, so Vercel can run MLP predictions and show the Performance page. The original `random_forest_model.joblib` is about 2.5 GB and remains in the ignored local `saved_models/` directory.

The app loads whichever trained model files are present. With the checked-in deployment artifacts, MLP inference is available. Mount the complete `saved_models/` directory at `/models` on a host with enough memory to enable Random Forest and model comparison.

### 🔨 Build & Run

```powershell
# Build the image
docker build -t medai-streamlit .

# Run with model artifacts mounted
$modelDir = (Resolve-Path .\saved_models).Path
docker run --rm -p 8501:80 `
  --mount "type=bind,source=$modelDir,target=/models,readonly" `
  medai-streamlit
```

Open **http://localhost:8501**.

### ☁️ Vercel Container deployment

Commit and push `vercel.json` and `Dockerfile`, then redeploy. The Container framework setting is required because Vercel otherwise detects `app.py` as a Python function candidate. The container listens on port 80 unless Vercel supplies a different `PORT` value.

The image now includes the MLP and evaluation artifacts, so the symptom checker and Performance page have data after redeployment. The Random Forest weights are omitted from the image: they are about 2.5 GB, and Vercel Functions provide at most 2 GB on Hobby or 4 GB on Pro/Enterprise. See [Vercel function limits](https://vercel.com/docs/functions/limitations). For both models, use the Docker deployment above on a host with persistent mounted storage and enough RAM; Vercel does not provide a persistent container volume.

After retraining locally, refresh the small deployable artifacts before committing:

```powershell
python sync_deployment_artifacts.py
```

This script copies only the MLP, preprocessing, and report files. It never copies or modifies the Random Forest weights.

### 📦 Required Artifacts in Volume

```
/models/
├── random_forest_model.joblib   (~2.5 GB)
├── mlp_model.keras
├── label_encoder.joblib
├── scaler.joblib
└── feature_names.joblib
```

### ☁️ Cloud Deployment

Mount the complete `saved_models` directory at `/models`, or set the `DISEASE_MODEL_DIR` environment variable to its mounted path. The default Vercel image has MLP inference and evaluation reporting; a full mounted directory enables Random Forest and comparison on a suitable container host.

---

## 🔧 Preprocessing Pipeline

> Implemented in `src/preprocessing.py` — 10 sequential steps.

```
Step 1: 📂 Load Raw CSV
        └── pandas.read_csv() → 96,088 × 231 DataFrame

Step 2: 🔍 Validate Data
        └── Check shape, missing values (0), duplicates (0),
            class count (100), binary feature verification

Step 3: 🧹 Clean Data
        ├── Strip whitespace from disease names
        ├── Drop exact duplicate rows
        ├── Fill any NaN with 0 (defensive)
        └── Downcast features to int8 (memory saving)

Step 4: 🔧 Feature Engineering
        ├── symptom_count  = sum of all symptom columns per row
        └── symptom_density = symptom_count / 230 (normalized 0–1)

Step 5: 🏷️ Label Encoding
        └── LabelEncoder: 100 disease names → integers 0–99

Step 6: ✂️ Train/Test Split
        └── train_test_split (80/20, stratified, random_state=42)
            → 76,870 train / 19,218 test

Step 7: 📐 Feature Scaling
        └── StandardScaler fitted on X_train only,
            applied to both train and test (leak-free)

Step 8: 🔁 Cross-Validation Setup
        └── StratifiedKFold(n_splits=5, shuffle=True)

Step 9: 💾 Save Artifacts
        └── label_encoder.joblib, scaler.joblib, feature_names.joblib

Step 10: 📋 Validation Report
         └── Full quality report dict returned to caller
```

---

## 🌳 Model 1 — Random Forest

> Implemented in `src/train_rf.py`

### 🏁 Baseline Model

```python
RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1          # Uses all CPU cores
)
```

| Baseline Metric | Value |
|:---|:---:|
| 🎯 Test Accuracy | ~87% |
| ⏱️ Training Time | ~12 seconds |

### 🔍 GridSearchCV Hyperparameter Space

```python
param_grid = {
    "n_estimators":      [100, 200, 300],          # 3 choices
    "max_depth":         [None, 20, 30],            # 3 choices
    "min_samples_split": [2, 5],                    # 2 choices
    "min_samples_leaf":  [1, 2],                    # 2 choices
    "max_features":      ["sqrt", "log2"],          # 2 choices
    "criterion":         ["gini", "entropy"],       # 2 choices
}
# Total combinations: 288
# CV folds: 3
# Total fits: 864
```

### 🎲 RandomizedSearchCV Hyperparameter Space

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
# Iterations: 10 (fast) or 30 (full)
# CV folds: 3
```

### 🏆 Best Model Selection

```
                    ┌─────────────────────┐
                    │  Baseline RF Model  │
                    │   (test acc: ~87%)  │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                ▼
      GridSearchCV      RandomizedSearch    Compare CV
      best estimator    best estimator      Accuracy
              │                │
              └────────────────┘
                       │
                       ▼
              🏆 Highest CV Score Wins
              Saved → random_forest_model.joblib
```

---

## 🧠 Model 2 — MLP Neural Network

> Implemented in `src/train_mlp.py` using TensorFlow 2.15 / Keras 2.15

### 🏗️ Network Architecture

```
  Input Shape: (232,)
       │
       ▼
  ┌─────────────────────────────────────────────────┐
  │  Dense(256, activation='relu')                  │
  │  + L2 regularization (λ=1e-4)                  │
  │  → BatchNormalization                           │
  │  → Dropout(0.3)                                 │
  └────────────────────┬────────────────────────────┘
                       │
  ┌────────────────────▼────────────────────────────┐
  │  Dense(128, activation='relu')                  │
  │  + L2 regularization (λ=1e-4)                  │
  │  → BatchNormalization                           │
  │  → Dropout(0.3)                                 │
  └────────────────────┬────────────────────────────┘
                       │
  ┌────────────────────▼────────────────────────────┐
  │  Dense(64, activation='relu')                   │
  │  + L2 regularization (λ=1e-4)                  │
  │  → BatchNormalization                           │
  │  → Dropout(0.3)                                 │
  └────────────────────┬────────────────────────────┘
                       │
  ┌────────────────────▼────────────────────────────┐
  │  Dense(100, activation='softmax')               │
  │  → 100-class probability distribution           │
  └─────────────────────────────────────────────────┘

  Total trainable parameters: ~100K–400K (depends on HP config)
```

### ⚙️ Training Configuration

| Setting | Value |
|:---|:---|
| 🎯 **Loss Function** | Sparse Categorical Crossentropy |
| ⚡ **Optimizer** | Adam (lr=1e-3) |
| 📊 **Metrics** | Accuracy |
| 🛡️ **Regularization** | L2 weight decay (λ=1e-4) |
| 📦 **Batch Size** | 64 |
| 🔄 **Max Epochs** | 20 (EarlyStopping may terminate earlier) |
| 📐 **Validation Split** | 10% of training set (stratified) |

### 🎛️ Training Callbacks

| Callback | Monitor | Configuration |
|:---|:---:|:---|
| 🛑 **EarlyStopping** | `val_loss` | patience=8, restore_best_weights=True |
| 📉 **ReduceLROnPlateau** | `val_loss` | factor=0.5, patience=4, min_lr=1e-6 |
| 💾 **ModelCheckpoint** | `val_accuracy` | save_best_only=True |

### 🔬 Hyperparameter Search Space

```python
HP_SEARCH_SPACE = [
    # Config 1: Small network
    {"hidden_layers": (128, 64),      "lr": 1e-3, "dropout": 0.3, "batch": 64},

    # Config 2: Medium network  
    {"hidden_layers": (256, 128),     "lr": 1e-3, "dropout": 0.3, "batch": 64},

    # Config 3: Deeper network with lower LR
    {"hidden_layers": (256, 128, 64), "lr": 5e-4, "dropout": 0.2, "batch": 64},
]
# Selection criterion: best validation accuracy across all trials
```

---

## 🔍 Hyperparameter Tuning

### 📊 Tuning Strategy Comparison

| Strategy | Method | Configurations | CV Folds | Advantage |
|:---|:---|:---:|:---:|:---|
| 🌳 **RF GridSearchCV** | Exhaustive | 288 | 3 | Finds global optimum |
| 🎲 **RF RandomizedSearch** | Sampling | 10–30 | 3 | Wider search space, faster |
| 🧠 **MLP Custom Loop** | Sequential | 3 | — | Tailored to neural nets |

### 📈 Before vs After Tuning (Both Models)

```
                   BEFORE TUNING          AFTER TUNING
                   ─────────────         ─────────────
  Random Forest    ~87% accuracy    →    ~91%+ accuracy
  MLP              ~85% accuracy    →    ~88%+ accuracy
```

> *Exact values depend on training mode and hardware. See the Performance page in the app for live results.*

### 🏆 Model Selection Logic

```python
# RF: Select best model across all three variants
best_model = max(
    baseline_model,       # scored by test accuracy
    grid_search.best_estimator_,
    rand_search.best_estimator_
)  # → winner saved to random_forest_model.joblib

# MLP: Select best config by validation accuracy
best_mlp = max(
    trial_1_model,
    trial_2_model,
    trial_3_model
)  # → winner saved to mlp_model.keras
```

---

## 📈 Evaluation Metrics

> Implemented in `src/evaluate.py` — 11 metrics computed for all 4 model variants.

### 📊 Metrics Table

| # | Metric | Description | Higher = Better? |
|:---:|:---|:---|:---:|
| 1 | 🎯 **Accuracy** | Correct predictions / total samples | ✅ |
| 2 | 🎯 **Precision (Macro)** | Average precision across all 100 classes | ✅ |
| 3 | 📡 **Recall (Macro)** | Average recall across all 100 classes | ✅ |
| 4 | ⚖️ **F1 Score (Macro)** | Harmonic mean of precision and recall | ✅ |
| 5 | ⚖️ **F1 Score (Weighted)** | Frequency-weighted F1 across classes | ✅ |
| 6 | 📈 **ROC AUC** | Area under ROC curve (macro OvR, 100 classes) | ✅ |
| 7 | 📉 **Log Loss** | Negative log-likelihood of probability predictions | ❌ lower |
| 8 | 🤝 **Cohen Kappa** | Agreement beyond chance (0=random, 1=perfect) | ✅ |
| 9 | 🧮 **MCC** | Matthews Correlation Coefficient (balanced) | ✅ |
| 10 | ⏱️ **Training Time** | Wall-clock seconds to train | ❌ lower |
| 11 | ⚡ **Prediction Time** | Wall-clock seconds to predict test set | ❌ lower |

### 📊 Also Generated

- **Confusion Matrix** — 100×100 normalized heatmap (interactive Plotly)
- **Per-class Classification Report** — precision, recall, F1, support for each disease
- **Feature Importances** — Top-25 RF feature importance chart
- **Training History** — MLP loss & accuracy curves per epoch

---

## 🖥️ Streamlit App Pages

> 8 pages, premium purple gradient theme, sticky top navigation bar.

### 🏠 Page 1 — Home

```
┌─────────────────────────────────────────────────────────┐
│  🏥 MediAI Hero Banner (gradient background)             │
│  ⚡ 96K Samples  🧬 100 Diseases  🤒 230 Symptoms         │
├─────────────────────────────────────────────────────────┤
│  📊 4 Metric Cards   │  ✨ 6 Feature Cards               │
├─────────────────────────────────────────────────────────┤
│  🔧 System Status (models ready / missing artifacts)    │
├─────────────────────────────────────────────────────────┤
│  🔄 10-Step ML Pipeline Diagram                         │
└─────────────────────────────────────────────────────────┘
```

### 🤒 Page 2 — Symptom Checker

```
┌─────────────────────────────────────────────────────────┐
│  🤖 Model Selection: RF | MLP | Compare Both            │
├─────────────────────────────────────────────────────────┤
│  🔍 Live Symptom Search Bar                             │
├─────────────────────────────────────────────────────────┤
│  📋 14 Clinical Category Browser (expandable)           │
│     e.g. Respiratory, Neurological, Cardiovascular...  │
├─────────────────────────────────────────────────────────┤
│  ✅ Selected Symptoms (badge tags display)              │
├─────────────────────────────────────────────────────────┤
│  🎯 [Predict Disease]  🗑️ [Clear All]                   │
├─────────────────────────────────────────────────────────┤
│  RESULTS: 🧬 Disease Name | 📊 Confidence % | Risk Badge│
│  📈 Top-5 Probability Bar Chart                        │
│  📋 Overview | 💊 Treatment | 🥗 Diet | 🚨 Emergency    │
└─────────────────────────────────────────────────────────┘
```

**Prediction Result Card includes:**
- Predicted disease name + confidence percentage
- Risk level badge: 🔴 HIGH / 🟡 MEDIUM / 🟣 LOW
- Top-5 disease probability bar chart
- 5-tab detail panel: Overview, Treatment, Diet & Lifestyle, Emergency Signs, Recommended Specialist

### 📊 Page 3 — Analytics

| Tab | Chart Type | Content |
|:---|:---|:---|
| 📊 Distribution | Horizontal bar | All 100 disease frequencies |
| 🤒 Symptoms | Bar + histogram | Top symptoms + count distribution |
| 🔥 Correlations | Heatmap | Symptom-symptom correlation matrix |
| 📦 Per Disease | Box plots | Symptom count per disease class |
| 🗄️ Raw Data | Sortable table | Full dataset with search + filter |

### 🧠 Page 4 — AI Models

```
RF Tab:
  ├── Architecture details (n_estimators, max_features, etc.)
  ├── Tuning method comparison (Grid vs Random)
  ├── Best parameters found
  └── Feature importance top-25 chart

MLP Tab:
  ├── Layer-by-layer architecture diagram
  ├── Callback configuration (EarlyStopping, ReduceLR)
  ├── Hyperparameter trial comparison table
  └── Training history chart (loss + accuracy curves)
```

### 📈 Page 5 — Performance

```
4 Accuracy cards:  RF Before | RF After | MLP Before | MLP After

Tab 1: 📊 Bar Comparison    — Side-by-side metric bars
Tab 2: 🕸️ Radar Chart       — Multi-metric polygon comparison
Tab 3: 📡 ROC AUC Gauges    — Gauge chart per model variant
Tab 4: ⏱️ Timing Charts     — Training vs prediction time
Tab 5: 🔥 Confusion Matrix  — 100×100 normalized heatmap
```

### 🩺 Page 6 — Disease Library

```
🔍 Search bar + Risk Level filter (All / High / Medium / Low)

Grid of 100 disease cards with:
  ├── Disease name
  └── Risk badge (🔴 HIGH / 🟡 MEDIUM / 🟣 LOW)

Click any disease → Expandable detail panel:
  ├── 📖 Description
  ├── 🔍 Causes
  ├── 🤒 Key Symptoms
  ├── 💊 General Medicines
  ├── 🛡️ Precautions
  ├── 🥗 Diet & Lifestyle
  ├── 🚨 Emergency Signs
  └── 👨‍⚕️ Recommended Specialist
```

### 📚 Page 7 — About

Project overview, 6th-semester academic context, tech stack, dataset summary, preprocessing methodology, model architecture, future scope, and known limitations.

### ⚙️ Page 8 — Settings

Model artifact status table (file name, size, exists), display toggles, and training command helper with mode selection.

---

## 🛠️ Tech Stack

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        🛠️ TECH STACK                                    │
├──────────────────────┬──────────────────────────────────────────────────┤
│  LAYER               │  TECHNOLOGY                                      │
├──────────────────────┼──────────────────────────────────────────────────┤
│  🐍 Language          │  Python 3.11                                     │
│  🌳 Classical ML      │  scikit-learn 1.4.2                              │
│  🧠 Deep Learning     │  TensorFlow 2.15.0 + Keras 2.15.0               │
│  🌐 Web Framework     │  Streamlit 1.59.2                                │
│  📈 Visualization     │  Plotly 6.1.1 + Matplotlib 3.11 + Seaborn 0.13  │
│  🐼 Data Processing   │  Pandas 2.2.3 + NumPy 1.26.4                    │
│  💾 Model Persistence │  joblib 1.5.3 (RF) + .keras format (MLP)        │
│  🐳 Containerization  │  Docker (python:3.11-slim base image)            │
│  🔬 Scientific Ops    │  SciPy 1.11.4                                    │
│  🖥️ OS / Hardware     │  Windows 11, Intel i5-12500H (16 logical cores)  │
└──────────────────────┴──────────────────────────────────────────────────┘
```

---

## 📊 Results Summary

> ⚠️ Approximate values — exact numbers vary by training mode. Check the **Performance** page in the app for live results from your trained models.

| Model Variant | Accuracy | F1 (Macro) | ROC AUC | Training Time |
|:---|:---:|:---:|:---:|:---:|
| 🌳 RF — Before Tuning | ~87% | ~87% | ~99% | ~12s |
| 🌳 RF — After Tuning | ~91%+ | ~91%+ | ~99%+ | ~5–10 min |
| 🧠 MLP — Before Tuning | ~85% | ~84% | ~99% | ~2–5 min |
| 🧠 MLP — After Tuning | ~88%+ | ~88%+ | ~99%+ | ~10–20 min |

### 🏆 Key Findings

```
✅ Random Forest outperforms MLP on this dataset
   (binary features suit tree-based splitting well)

✅ Both models achieve >99% ROC AUC
   (excellent class discrimination even before tuning)

✅ GridSearchCV + RandomizedSearch improve RF by ~4 percentage points

✅ MLP benefits from BatchNorm + Dropout + EarlyStopping
   (prevents overfitting on binary features)

✅ Ensemble consensus (avg probabilities) often more reliable
   than either model alone
```

---

## 📁 Saved Model Artifacts

> All artifacts in `saved_models/` are auto-generated during training.

| File | Type | Size | Description |
|:---|:---:|:---:|:---|
| `random_forest_model.joblib` | scikit-learn | ~2.5 GB | Best trained RF classifier |
| `mlp_model.keras` | TensorFlow | ~5–20 MB | Best trained Keras MLP |
| `mlp_baseline_checkpoint.keras` | TensorFlow | ~5–20 MB | Baseline MLP checkpoint |
| `label_encoder.joblib` | scikit-learn | < 1 MB | LabelEncoder (100 classes) |
| `scaler.joblib` | scikit-learn | < 1 MB | StandardScaler (fitted on train) |
| `feature_names.joblib` | Python list | < 1 MB | 232 feature column names |
| `rf_results.joblib` | Python dict | < 10 MB | RF training metrics |
| `mlp_results.joblib` | Python dict | < 1 MB | MLP training metrics |
| `mlp_history.joblib` | Python dict | < 1 MB | MLP epoch-by-epoch history |
| `comparison_results.joblib` | Python dict | < 10 MB | 4-model comparison table |

> ⚠️ `random_forest_model.joblib` (~2.5 GB) is excluded from Git by `.gitignore`. Mount it via Docker volume or set `DISEASE_MODEL_DIR` to its directory.

---

## 🔄 Inference Pipeline

> `src/inference.py` — unified `predict()` API called by the Streamlit app.

```
User selects symptoms in UI
         │
         ▼
 symptoms_to_feature_vector()
 → binary array (1 × 232)
         │
         ├──────────────────────────────────┐
         ▼                                  ▼
  X_raw (for RF)                   StandardScaler.transform()
                                   X_scaled (for MLP)
         │                                  │
         ▼                                  ▼
  rf.predict_proba(X_raw)          mlp.predict(X_scaled)
  → (100,) probability vector      → (100,) probability vector
         │                                  │
         └──────────────┬───────────────────┘
                        │
                 Ensemble Mode?
                 ─────────────
                 avg_proba = (rf_proba + mlp_proba) / 2
                        │
                        ▼
            top_k = argsort(proba)[::-1][:5]
            → Top 5 disease predictions
                        │
                        ▼
            risk_level = get_risk_level(disease, confidence)
            → HIGH / MEDIUM / LOW
                        │
                        ▼
            Structured result dict → Streamlit UI rendering
```

---

## ⚠️ Known Limitations

| Limitation | Detail |
|:---|:---|
| 🖥️ **CPU-only TF** | `tensorflow-intel` on Windows is CPU-only — no GPU support via pip for TF 2.15 |
| 🔢 **Binary Features** | Symptoms are 0/1 — no severity, duration, or intensity information |
| 📚 **Knowledge Base** | Explicit info covers ~20 diseases; remaining 80 use a generic fallback template |
| 🏥 **No Real EHR** | Not trained on real electronic health records; uses a synthetic/curated dataset |
| 🩺 **No Clinical Exam** | Cannot replace physical examination, lab tests, or imaging |
| 🌍 **Demographics** | No age, sex, or comorbidity features — predictions are symptom-only |

---

## ⚠️ Disclaimer

> 🚨 **IMPORTANT — PLEASE READ**

This system is for **educational and informational purposes only** as part of a 6th-semester Machine Learning case study.

- It is **NOT** a substitute for professional medical advice, diagnosis, or treatment.
- **Never** use this system to self-diagnose or self-medicate.
- **Always** consult a qualified, licensed healthcare provider for any medical concerns.
- Disease predictions are probabilistic approximations — not clinical diagnoses.
- In case of a medical emergency, call your local emergency services immediately.

---

<div align="center">

## 👥 Project Info

| Field | Detail |
|:---|:---|
| 📚 **Academic Context** | 6th Semester ML Case Study |
| 🏷️ **Version** | MediAI v2.0.0 |
| 🐍 **Python** | 3.11.9 |
| 🧠 **TensorFlow** | 2.15.0 |
| 🌳 **scikit-learn** | 1.4.2 |
| 🌐 **Streamlit** | 1.59.2 |

<br/>

**Built with ❤️ by Disease-AI Team**

<br/>

<img src="https://img.shields.io/badge/Made_with-Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Powered_by-TensorFlow_2.15-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
<img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>

</div>
