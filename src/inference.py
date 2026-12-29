"""
inference.py
============
Inference / prediction pipeline for the Disease Prediction system.
Loads trained models and provides a unified predict() API for the Streamlit app.

Author : Disease-AI Team
Version: 1.0.0
"""

from __future__ import annotations

import os
import warnings
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

from src.utils import (
    FEATURE_NAMES_PATH,
    LABEL_ENCODER_PATH,
    MLP_MODEL_PATH,
    RF_MODEL_PATH,
    SCALER_PATH,
    Timer,
    get_risk_level,
    logger,
    load_object,
    missing_shared_inference_artifacts,
    pretty_disease_name,
)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING  (cached so Streamlit only loads once per session)
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def load_artifacts() -> Dict:
    """
    Load and cache all model artifacts from disk.

    Returns
    -------
    dict with keys:
        rf_model, mlp_model, label_encoder, scaler, feature_names
    """
    logger.info("Loading inference artifacts …")

    missing = missing_shared_inference_artifacts()
    if missing:
        raise FileNotFoundError(
            "Missing shared inference artifacts in "
            f"{RF_MODEL_PATH.parent}: {', '.join(missing)}"
        )

    artifacts: Dict = {}
    model_load_errors: List[str] = []

    # Random Forest
    if RF_MODEL_PATH.is_file():
        try:
            artifacts["rf_model"] = load_object(RF_MODEL_PATH)
            logger.info("Random Forest loaded.")
        except Exception as exc:
            artifacts["rf_model"] = None
            model_load_errors.append(f"Random Forest: {type(exc).__name__}: {exc}")
            logger.exception("Could not load Random Forest: %s", exc)
    else:
        artifacts["rf_model"] = None
        logger.info("Random Forest artifact not present: %s", RF_MODEL_PATH)

    # MLP (TensorFlow)
    if MLP_MODEL_PATH.is_file():
        try:
            import tensorflow as tf
            artifacts["mlp_model"] = tf.keras.models.load_model(str(MLP_MODEL_PATH))
            logger.info("MLP model loaded.")
        except Exception as exc:
            artifacts["mlp_model"] = None
            model_load_errors.append(f"MLP: {type(exc).__name__}: {exc}")
            logger.exception("Could not load MLP model: %s", exc)
    else:
        artifacts["mlp_model"] = None
        logger.info("MLP model artifact not present: %s", MLP_MODEL_PATH)

    # Label encoder
    artifacts["label_encoder"] = load_object(LABEL_ENCODER_PATH)

    # Scaler
    artifacts["scaler"] = load_object(SCALER_PATH)

    # Feature names
    artifacts["feature_names"] = load_object(FEATURE_NAMES_PATH)

    if artifacts["rf_model"] is None and artifacts["mlp_model"] is None:
        details = "; ".join(model_load_errors) or "No trained model files were found."
        raise FileNotFoundError(
            "No trained model could be loaded from "
            f"{RF_MODEL_PATH.parent}. {details}"
        )

    logger.info("Available inference artifacts loaded successfully.")
    return artifacts


def reload_artifacts() -> Dict:
    """Force-reload artifacts by clearing the LRU cache first."""
    load_artifacts.cache_clear()
    return load_artifacts()


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE VECTOR BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_input_vector(
    selected_symptoms: List[str],
    feature_names: List[str],
    scaler,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert symptom list → (X_raw for RF, X_scaled for MLP).

    Parameters
    ----------
    selected_symptoms : list[str]
    feature_names     : list[str]
    scaler            : fitted StandardScaler

    Returns
    -------
    (X_raw, X_scaled) — shape (1, n_features) each
    """
    from src.preprocessing import preprocess_for_inference
    return preprocess_for_inference(selected_symptoms, feature_names, scaler)


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE MODEL PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

def predict_rf(
    X_raw: np.ndarray,
    rf_model,
    label_encoder,
    top_k: int = 5,
) -> Dict:
    """
    Run Random Forest prediction and return structured result.

    Parameters
    ----------
    X_raw         : shape (1, n_features)
    rf_model      : fitted RandomForestClassifier
    label_encoder : fitted LabelEncoder
    top_k         : number of top predictions to return

    Returns
    -------
    dict with prediction details
    """
    with Timer("RF Inference") as t:
        proba = rf_model.predict_proba(X_raw)[0]  # (n_classes,)

    top_indices = np.argsort(proba)[::-1][:top_k]
    top_diseases = label_encoder.inverse_transform(top_indices)
    top_probs = proba[top_indices]

    predicted_disease = top_diseases[0]
    confidence = float(top_probs[0])
    risk_label, risk_color = get_risk_level(predicted_disease, confidence)

    return {
        "model": "Random Forest",
        "predicted_disease": predicted_disease,
        "predicted_disease_pretty": pretty_disease_name(predicted_disease),
        "confidence": confidence,
        "confidence_pct": f"{confidence * 100:.1f}%",
        "risk_label": risk_label,
        "risk_color": risk_color,
        "top_k_diseases": [
            {
                "disease": d,
                "disease_pretty": pretty_disease_name(d),
                "probability": float(p),
                "probability_pct": f"{float(p) * 100:.1f}%",
            }
            for d, p in zip(top_diseases, top_probs)
        ],
        "prediction_time": t.elapsed,
        "all_probabilities": proba.tolist(),
    }


def predict_mlp(
    X_scaled: np.ndarray,
    mlp_model,
    label_encoder,
    top_k: int = 5,
) -> Dict:
    """
    Run MLP prediction and return structured result.

    Parameters
    ----------
    X_scaled      : shape (1, n_features) — scaled
    mlp_model     : fitted Keras model
    label_encoder : fitted LabelEncoder
    top_k         : number of top predictions to return

    Returns
    -------
    dict with prediction details
    """
    with Timer("MLP Inference") as t:
        proba = mlp_model.predict(X_scaled, verbose=0)[0]  # (n_classes,)

    top_indices = np.argsort(proba)[::-1][:top_k]
    top_diseases = label_encoder.inverse_transform(top_indices)
    top_probs = proba[top_indices]

    predicted_disease = top_diseases[0]
    confidence = float(top_probs[0])
    risk_label, risk_color = get_risk_level(predicted_disease, confidence)

    return {
        "model": "MLP (Neural Network)",
        "predicted_disease": predicted_disease,
        "predicted_disease_pretty": pretty_disease_name(predicted_disease),
        "confidence": confidence,
        "confidence_pct": f"{confidence * 100:.1f}%",
        "risk_label": risk_label,
        "risk_color": risk_color,
        "top_k_diseases": [
            {
                "disease": d,
                "disease_pretty": pretty_disease_name(d),
                "probability": float(p),
                "probability_pct": f"{float(p) * 100:.1f}%",
            }
            for d, p in zip(top_diseases, top_probs)
        ],
        "prediction_time": t.elapsed,
        "all_probabilities": proba.tolist(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# UNIFIED PREDICTION API
# ─────────────────────────────────────────────────────────────────────────────

def predict(
    selected_symptoms: List[str],
    model_choice: str = "both",
    top_k: int = 5,
    artifacts: Optional[Dict] = None,
) -> Dict:
    """
    Unified prediction entry point for the Streamlit app.

    Parameters
    ----------
    selected_symptoms : list[str]
        Symptom names selected by the user.
    model_choice : str
        'rf', 'mlp', or 'both'
    top_k : int
        Number of top diseases to return per model.
    artifacts : dict, optional
        Pre-loaded artifacts dict; loaded from disk if None.

    Returns
    -------
    dict with 'rf', 'mlp', or both sub-dicts plus a 'combined' field.
    """
    if not selected_symptoms:
        return {"error": "No symptoms selected. Please select at least one symptom."}

    if artifacts is None:
        artifacts = load_artifacts()

    feature_names = artifacts["feature_names"]
    scaler = artifacts["scaler"]
    label_encoder = artifacts["label_encoder"]

    X_raw, X_scaled = build_input_vector(selected_symptoms, feature_names, scaler)

    result: Dict = {
        "selected_symptoms": selected_symptoms,
        "n_symptoms": len(selected_symptoms),
    }

    if model_choice in ("rf", "both"):
        rf_model = artifacts.get("rf_model")
        if rf_model is None:
            result["rf"] = {"error": "The Random Forest artifact is unavailable in this deployment."}
        else:
            result["rf"] = predict_rf(X_raw, rf_model, label_encoder, top_k=top_k)

    if model_choice in ("mlp", "both"):
        mlp_model = artifacts.get("mlp_model")
        if mlp_model is None:
            result["mlp"] = {"error": "The MLP model artifact is unavailable in this deployment."}
        else:
            result["mlp"] = predict_mlp(X_scaled, mlp_model, label_encoder, top_k=top_k)

    # Build a combined / consensus result when both models ran
    if model_choice == "both" and "rf" in result and "mlp" in result:
        if "error" not in result["rf"] and "error" not in result["mlp"]:
            result["combined"] = _build_consensus(result["rf"], result["mlp"], label_encoder)
        else:
            result["combined"] = None
    else:
        result["combined"] = None

    return result


# ─────────────────────────────────────────────────────────────────────────────
# CONSENSUS (average probabilities across both models)
# ─────────────────────────────────────────────────────────────────────────────

def _build_consensus(rf_result: Dict, mlp_result: Dict, label_encoder) -> Dict:
    """
    Average RF and MLP probability vectors and build a consensus prediction.

    Parameters
    ----------
    rf_result, mlp_result : prediction dicts from predict_rf / predict_mlp
    label_encoder         : LabelEncoder

    Returns
    -------
    consensus dict
    """
    rf_proba  = np.array(rf_result["all_probabilities"])
    mlp_proba = np.array(mlp_result["all_probabilities"])

    # Ensure same length
    n = min(len(rf_proba), len(mlp_proba))
    avg_proba = (rf_proba[:n] + mlp_proba[:n]) / 2.0

    top_idx = np.argsort(avg_proba)[::-1][:5]
    top_diseases = label_encoder.inverse_transform(top_idx)
    top_probs = avg_proba[top_idx]

    predicted_disease = top_diseases[0]
    confidence = float(top_probs[0])
    risk_label, risk_color = get_risk_level(predicted_disease, confidence)

    agreement = (
        rf_result["predicted_disease"] == mlp_result["predicted_disease"]
    )

    return {
        "model": "Ensemble (RF + MLP)",
        "predicted_disease": predicted_disease,
        "predicted_disease_pretty": pretty_disease_name(predicted_disease),
        "confidence": confidence,
        "confidence_pct": f"{confidence * 100:.1f}%",
        "risk_label": risk_label,
        "risk_color": risk_color,
        "models_agree": agreement,
        "top_k_diseases": [
            {
                "disease": d,
                "disease_pretty": pretty_disease_name(d),
                "probability": float(p),
                "probability_pct": f"{float(p) * 100:.1f}%",
            }
            for d, p in zip(top_diseases, top_probs)
        ],
    }
