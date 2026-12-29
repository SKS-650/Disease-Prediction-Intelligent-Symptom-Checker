"""
utils.py
========
Utility functions, configuration constants, and shared helpers for the
Disease Prediction & Intelligent Symptom Checker project.

Author : Disease-AI Team
Version: 1.0.0
"""

from __future__ import annotations

import logging
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

RANDOM_STATE: int = 42

# ─────────────────────────────────────────────────────────────────────────────
# PATH CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Resolve the project root (one level above this file)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATASET_PATH: Path = PROJECT_ROOT / "dataset" / "Diseases_and_Symptoms_dataset.csv"
_configured_model_dir = os.getenv("DISEASE_MODEL_DIR")
if _configured_model_dir:
    _model_dir = Path(_configured_model_dir).expanduser()
    SAVED_MODELS_DIR: Path = (
        _model_dir.resolve()
        if _model_dir.is_absolute()
        else (PROJECT_ROOT / _model_dir).resolve()
    )
else:
    SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"

# Ensure directories exist at import time
SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL FILE NAMES
# ─────────────────────────────────────────────────────────────────────────────

RF_MODEL_PATH: Path = SAVED_MODELS_DIR / "random_forest_model.joblib"
MLP_MODEL_PATH: Path = SAVED_MODELS_DIR / "mlp_model.keras"
LABEL_ENCODER_PATH: Path = SAVED_MODELS_DIR / "label_encoder.joblib"
SCALER_PATH: Path = SAVED_MODELS_DIR / "scaler.joblib"
FEATURE_NAMES_PATH: Path = SAVED_MODELS_DIR / "feature_names.joblib"
RF_RESULTS_PATH: Path = SAVED_MODELS_DIR / "rf_results.joblib"
MLP_RESULTS_PATH: Path = SAVED_MODELS_DIR / "mlp_results.joblib"
COMPARISON_PATH: Path = SAVED_MODELS_DIR / "comparison_results.joblib"
MLP_HISTORY_PATH: Path = SAVED_MODELS_DIR / "mlp_history.joblib"

# ─────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETER SEARCH SPACES
# ─────────────────────────────────────────────────────────────────────────────

RF_PARAM_GRID: Dict[str, List[Any]] = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
    "criterion": ["gini", "entropy"],
    "bootstrap": [True, False],
}

RF_RANDOM_PARAM_DIST: Dict[str, Any] = {
    "n_estimators": [50, 100, 150, 200, 250, 300, 400, 500],
    "max_depth": [None, 5, 10, 15, 20, 25, 30],
    "min_samples_split": [2, 3, 5, 7, 10],
    "min_samples_leaf": [1, 2, 3, 4, 5],
    "max_features": ["sqrt", "log2", None],
    "criterion": ["gini", "entropy"],
    "bootstrap": [True, False],
}

MLP_PARAM_SPACE: Dict[str, Any] = {
    "hidden_layers": [(128, 64), (256, 128), (256, 128, 64), (512, 256, 128)],
    "learning_rate": [1e-3, 5e-4, 1e-4],
    "batch_size": [32, 64, 128],
    "epochs": [50, 100],
    "dropout_rate": [0.2, 0.3, 0.4],
    "activation": ["relu", "elu"],
    "optimizer": ["adam", "rmsprop"],
}

# ─────────────────────────────────────────────────────────────────────────────
# SYMPTOM CATEGORIES (for grouped UI display)
# ─────────────────────────────────────────────────────────────────────────────

SYMPTOM_CATEGORIES: Dict[str, List[str]] = {
    "🧠 Neurological & Mental": [
        "anxiety and nervousness", "depression", "insomnia",
        "abnormal involuntary movements", "dizziness", "fainting",
        "seizures", "delusions or hallucinations", "disturbance of memory",
        "paresthesia", "focal weakness", "loss of sensation",
        "obsessions and compulsions", "fears and phobias", "low self-esteem",
        "antisocial behavior", "hysterical behavior", "temper problems",
        "hostile behavior", "restlessness", "excessive anger",
        "depressive or psychotic symptoms",
    ],
    "❤️ Cardiovascular": [
        "palpitations", "irregular heartbeat", "sharp chest pain",
        "chest tightness", "increased heart rate", "decreased heart rate",
        "burning chest pain", "back cramps or spasms",
    ],
    "🫁 Respiratory": [
        "shortness of breath", "cough", "wheezing", "breathing fast",
        "hoarse voice", "nasal congestion", "throat swelling",
        "difficulty breathing", "congestion in chest", "apnea",
        "abnormal breathing sounds", "coughing up sputum", "hemoptysis",
        "sneezing", "hurts to breath",
    ],
    "🤢 Digestive & Abdominal": [
        "vomiting", "nausea", "diarrhea", "constipation",
        "sharp abdominal pain", "upper abdominal pain", "lower abdominal pain",
        "stomach bloating", "heartburn", "regurgitation",
        "burning abdominal pain", "blood in stool", "rectal bleeding",
        "changes in stool appearance", "melena", "vomiting blood",
        "pain of the anus", "mass or swelling around the anus",
    ],
    "🚿 Urinary & Reproductive": [
        "painful urination", "frequent urination", "involuntary urination",
        "retention of urine", "blood in urine", "low urine output",
        "excessive urination at night", "unusual color or odor to urine",
        "vaginal itching", "vaginal discharge", "vaginal pain",
        "vaginal redness", "pain during intercourse",
        "symptoms of the scrotum and testes", "swelling of scrotum",
        "pain in testicles", "impotence", "symptoms of the kidneys",
        "kidney mass", "symptoms of prostate", "symptoms of bladder",
        "suprapubic pain", "pelvic pain",
    ],
    "🦴 Musculoskeletal": [
        "back pain", "neck pain", "low back pain", "joint pain",
        "shoulder pain", "knee pain", "hip pain", "ankle pain",
        "foot or toe pain", "elbow pain", "leg pain", "arm pain",
        "wrist pain", "hand or finger pain", "bones are painful",
        "shoulder stiffness or tightness", "knee stiffness or tightness",
        "hip stiffness or tightness", "arm stiffness or tightness",
        "hand or finger stiffness or tightness", "back stiffness or tightness",
        "neck stiffness or tightness",
    ],
    "🔴 Skin & Dermatology": [
        "skin rash", "skin lesion", "acne or pimples", "abnormal appearing skin",
        "skin growth", "warts", "skin moles", "skin irritation",
        "itching of skin", "skin dryness, peeling, scaliness, or roughness",
        "itchy scalp", "irregular appearing scalp", "psoriasis",
        "diaper rash", "eyelid lesion or rash", "contact dermatitis",
        "skin pigmentation disorder", "irregular appearing nails",
    ],
    "👁️ Eyes & Vision": [
        "diminished vision", "double vision", "eye redness", "lacrimation",
        "itchiness of eye", "blindness", "eye burns or stings",
        "spots or clouds in vision", "foreign body sensation in eye",
        "abnormal movement of eyelid", "pain in eye", "symptoms of eye",
        "mass on eyelid", "swollen eye", "eyelid swelling", "bleeding from eye",
        "white discharge from eye",
    ],
    "👂 Ears & Hearing": [
        "diminished hearing", "ringing in ear", "plugged feeling in ear",
        "itchy ear(s)", "fluid in ear", "ear pain", "pus draining from ear",
        "frontal headache", "bleeding from ear", "redness in ear",
        "pulling at ears",
    ],
    "🦷 Head, Face & Throat": [
        "headache", "facial pain", "jaw swelling", "toothache",
        "mouth ulcer", "mouth pain", "sore throat", "difficulty speaking",
        "difficulty in swallowing", "neck mass", "neck swelling",
        "lip swelling", "gum pain", "bleeding gums", "pain in gums",
        "mouth dryness", "swollen or red tonsils", "coryza",
    ],
    "🌡️ General & Systemic": [
        "fever", "fatigue", "weakness", "chills", "feeling ill",
        "weight gain", "sweating", "ache all over", "lower body pain",
        "fluid retention", "peripheral edema", "jaundice",
        "decreased appetite", "flu-like syndrome", "sleepiness",
        "hot flashes", "allergic reaction",
    ],
    "🤰 Pregnancy & Women's Health": [
        "pain during pregnancy", "spotting or bleeding during pregnancy",
        "cramps and spasms", "problems during pregnancy",
        "uterine contractions", "intermenstrual bleeding",
        "long menstrual periods", "heavy menstrual flow",
        "unpredictable menstruation", "painful menstruation",
        "infertility", "frequent menstruation", "blood clots during menstrual periods",
        "recent pregnancy",
    ],
    "💪 Limbs & Extremities": [
        "arm swelling", "wrist swelling", "hand or finger swelling",
        "elbow swelling", "knee swelling", "leg swelling",
        "foot or toe swelling", "ankle swelling",
        "hand or finger lump or mass", "arm lump or mass",
        "hand or finger weakness", "arm weakness", "leg weakness",
        "problems with movement",
    ],
    "🔬 Other Symptoms": [
        "drug abuse", "abusing alcohol", "lack of growth",
        "irritable infant", "infant feeding problem",
        "developmental disability", "side pain", "rib pain",
        "groin pain", "sinus congestion", "painful sinuses",
        "back mass or lump", "nosebleed", "hesitancy",
        "symptoms of the face", "itching of the anus",
        "pain after an operation",
    ],
}

# Flat list of all symptoms (preserving order)
ALL_SYMPTOMS: List[str] = []
_seen: set = set()
for _syms in SYMPTOM_CATEGORIES.values():
    for _s in _syms:
        if _s not in _seen:
            ALL_SYMPTOMS.append(_s)
            _seen.add(_s)

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────────────────────

def setup_logger(name: str = "disease_ai", level: int = logging.INFO) -> logging.Logger:
    """Configure and return a named logger with console + file handlers."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    log_path = PROJECT_ROOT / "disease_ai.log"
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


logger = setup_logger()

# ─────────────────────────────────────────────────────────────────────────────
# MODEL I/O HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def save_object(obj: Any, path: Path, use_joblib: bool = True) -> None:
    """Persist any Python object to disk using joblib or pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if use_joblib:
        joblib.dump(obj, path)
    else:
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"Saved → {path}")


def load_object(path: Path, use_joblib: bool = True) -> Any:
    """Load a persisted Python object from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    if use_joblib:
        return joblib.load(path)
    with open(path, "rb") as f:
        return pickle.load(f)


def missing_shared_inference_artifacts() -> List[str]:
    """Return shared preprocessing artifacts required by either model."""
    required_files = (LABEL_ENCODER_PATH, SCALER_PATH, FEATURE_NAMES_PATH)
    return [path.name for path in required_files if not path.is_file()]


def available_inference_models() -> List[str]:
    """Return models whose model file and shared preprocessing files exist."""
    if missing_shared_inference_artifacts():
        return []

    available = []
    if RF_MODEL_PATH.is_file():
        available.append("rf")
    if MLP_MODEL_PATH.is_file():
        available.append("mlp")
    return available


def missing_inference_artifacts() -> List[str]:
    """Return all inference artifact filenames that are not available."""
    required_files = (
        RF_MODEL_PATH,
        MLP_MODEL_PATH,
        LABEL_ENCODER_PATH,
        SCALER_PATH,
        FEATURE_NAMES_PATH,
    )
    return [path.name for path in required_files if not path.is_file()]


def models_are_trained() -> bool:
    """Return True when at least one model can run with available artifacts."""
    return bool(available_inference_models())


# ─────────────────────────────────────────────────────────────────────────────
# TIMING HELPER
# ─────────────────────────────────────────────────────────────────────────────

class Timer:
    """Context manager for measuring wall-clock time."""

    def __init__(self, label: str = "") -> None:
        self.label = label
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        self.elapsed = time.perf_counter() - self._start
        logger.debug(f"⏱  {self.label}: {self.elapsed:.4f}s")


# ─────────────────────────────────────────────────────────────────────────────
# SYMPTOM NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def normalize_symptom(symptom: str) -> str:
    """Lower-case and strip a symptom string for consistent matching."""
    return symptom.strip().lower()


def symptoms_to_feature_vector(
    selected_symptoms: List[str],
    feature_names: List[str],
) -> np.ndarray:
    """
    Convert a list of selected symptom strings into a binary feature vector
    aligned with the model's expected feature order.

    Parameters
    ----------
    selected_symptoms : list of str
        Symptoms chosen by the user.
    feature_names : list of str
        Ordered list of all feature column names the model was trained on.

    Returns
    -------
    np.ndarray, shape (1, n_features)
    """
    vec = np.zeros(len(feature_names), dtype=np.float32)
    symptom_set = {normalize_symptom(s) for s in selected_symptoms}
    for i, feat in enumerate(feature_names):
        if normalize_symptom(feat) in symptom_set:
            vec[i] = 1.0
    return vec.reshape(1, -1)


# ─────────────────────────────────────────────────────────────────────────────
# RISK LEVEL HELPER
# ─────────────────────────────────────────────────────────────────────────────

# Diseases that are typically high-severity
HIGH_RISK_DISEASES: set = {
    "heart attack", "sepsis", "appendicitis", "acute kidney injury",
    "gastrointestinal hemorrhage", "sickle cell crisis", "multiple sclerosis",
    "heart failure", "hypertensive heart disease", "acute pancreatitis",
    "spontaneous abortion", "hyperemesis gravidarum", "angina",
    "threatened pregnancy", "pneumonia", "liver disease",
}

MEDIUM_RISK_DISEASES: set = {
    "cholecystitis", "gallstone", "diverticulitis", "pelvic inflammatory disease",
    "urinary tract infection", "acute bronchitis", "acute sinusitis",
    "cystitis", "schizophrenia", "depression", "personality disorder",
    "herniated disk", "spinal stenosis", "chronic obstructive pulmonary disease (copd)",
    "obstructive sleep apnea (osa)", "asthma", "acute bronchiolitis",
    "cornea infection", "strep throat", "gout", "psoriasis", "eczema",
}


def get_risk_level(disease: str, confidence: float) -> Tuple[str, str]:
    """
    Return (risk_label, risk_color) based on disease and confidence.

    Returns
    -------
    tuple : (label, hex_color)
    """
    disease_lower = disease.lower()
    if disease_lower in HIGH_RISK_DISEASES or confidence < 0.4:
        return "🚨 HIGH", "#FF4B4B"
    if disease_lower in MEDIUM_RISK_DISEASES or confidence < 0.65:
        return "⚠️ MEDIUM", "#FFA500"
    return "✅ LOW", "#00C851"


# ─────────────────────────────────────────────────────────────────────────────
# METRIC FORMATTING
# ─────────────────────────────────────────────────────────────────────────────

def format_metric(value: float, as_percent: bool = True, decimals: int = 2) -> str:
    """Format a float metric for display."""
    if as_percent:
        return f"{value * 100:.{decimals}f}%"
    return f"{value:.{decimals}f}"


def build_metrics_df(metrics_dict: Dict[str, float]) -> pd.DataFrame:
    """Convert a flat metrics dictionary into a display-ready DataFrame."""
    rows = []
    for k, v in metrics_dict.items():
        if isinstance(v, float):
            rows.append({"Metric": k, "Value": round(v, 4)})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# DISEASE NAME FORMATTING
# ─────────────────────────────────────────────────────────────────────────────

def pretty_disease_name(name: str) -> str:
    """Title-case a disease name for clean display."""
    return name.replace("_", " ").title()


# ─────────────────────────────────────────────────────────────────────────────
# VERSION / CONFIG INFO
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_INFO: Dict[str, str] = {
    "name": "Disease Prediction & Intelligent Symptom Checker",
    "version": "1.0.0",
    "authors": "Disease-AI Team",
    "dataset": "Diseases & Symptoms Dataset (96,088 samples, 100 diseases, 230 symptoms)",
    "models": "Random Forest + MLP (TensorFlow/Keras)",
    "framework": "Streamlit",
    "python": "3.9+",
}
