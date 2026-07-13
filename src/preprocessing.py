"""
preprocessing.py
================
Complete preprocessing pipeline for the Disease Prediction project.

Steps covered
-------------
1.  Load raw CSV
2.  Basic data validation
3.  Missing value handling
4.  Duplicate removal
5.  Feature / label extraction
6.  Label encoding  (disease names → integers)
7.  Feature scaling (StandardScaler for MLP)
8.  Train / Test split with stratification
9.  Cross-validation fold generator
10. Preprocessing report

Author : Disease-AI Team
Version: 1.0.0
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import (
    DATASET_PATH,
    FEATURE_NAMES_PATH,
    LABEL_ENCODER_PATH,
    SCALER_PATH,
    load_object,
    logger,
    save_object,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

TARGET_COLUMN: str = "diseases"
TEST_SIZE: float = 0.20
RANDOM_STATE: int = 42
N_CV_FOLDS: int = 5


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_raw_data(path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the raw CSV dataset from disk.

    Parameters
    ----------
    path : Path, optional
        Override the default dataset path from utils.

    Returns
    -------
    pd.DataFrame
        Raw dataframe as loaded from CSV.
    """
    data_path = Path(path) if path else DATASET_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    logger.info(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Raw shape: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# DATA VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def validate_data(df: pd.DataFrame) -> Dict[str, object]:
    """
    Run a battery of data quality checks and return a summary dict.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    dict with validation report fields.
    """
    report: Dict[str, object] = {}

    report["total_rows"] = len(df)
    report["total_columns"] = len(df.columns)
    report["missing_values"] = int(df.isnull().sum().sum())
    report["duplicate_rows"] = int(df.duplicated().sum())
    report["has_target"] = TARGET_COLUMN in df.columns
    report["n_classes"] = int(df[TARGET_COLUMN].nunique()) if report["has_target"] else 0
    report["class_list"] = sorted(df[TARGET_COLUMN].unique().tolist()) if report["has_target"] else []

    # Check all feature columns are binary (0/1)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    unique_vals = set(df[feature_cols].values.ravel())
    report["feature_unique_values"] = sorted(unique_vals)
    report["all_binary_features"] = unique_vals.issubset({0, 1, 0.0, 1.0})

    # Class distribution
    report["class_distribution"] = df[TARGET_COLUMN].value_counts().to_dict()
    report["min_class_samples"] = int(df[TARGET_COLUMN].value_counts().min())
    report["max_class_samples"] = int(df[TARGET_COLUMN].value_counts().max())

    logger.info(f"Validation — rows: {report['total_rows']}, "
                f"cols: {report['total_columns']}, "
                f"classes: {report['n_classes']}, "
                f"missing: {report['missing_values']}, "
                f"duplicates: {report['duplicate_rows']}")
    return report


# ─────────────────────────────────────────────────────────────────────────────
# CLEANING
# ─────────────────────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply cleaning steps to the dataframe.

    Steps
    -----
    - Drop exact duplicate rows
    - Fill any remaining NaN with 0 (defensive)
    - Strip whitespace from disease names
    - Cast feature columns to int8 to save memory

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame (cleaned copy)
    """
    df = df.copy()
    initial_rows = len(df)

    # Strip whitespace in disease name
    df[TARGET_COLUMN] = df[TARGET_COLUMN].str.strip().str.lower()

    # Remove duplicates
    df.drop_duplicates(inplace=True)
    dropped = initial_rows - len(df)
    if dropped:
        logger.info(f"Removed {dropped} duplicate rows")

    # Fill missing values with 0 (symptoms absent by default)
    missing = df.isnull().sum().sum()
    if missing:
        logger.info(f"Filling {missing} missing values with 0")
        df.fillna(0, inplace=True)

    # Downcast feature columns to int8
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    df[feature_cols] = df[feature_cols].astype(np.int8)

    logger.info(f"Cleaned shape: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features to improve model signal.

    Derived features
    ----------------
    - symptom_count : total number of reported symptoms per sample
    - symptom_density : symptom_count / total_symptoms  (normalised)

    Parameters
    ----------
    df : pd.DataFrame (cleaned)

    Returns
    -------
    pd.DataFrame with extra columns.
    """
    df = df.copy()
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    df["symptom_count"] = df[feature_cols].sum(axis=1).astype(np.int16)
    total_symptoms = len(feature_cols)
    df["symptom_density"] = (df["symptom_count"] / total_symptoms).astype(np.float32)

    logger.info(f"Feature engineering done → shape: {df.shape}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ENCODING & SCALING
# ─────────────────────────────────────────────────────────────────────────────

def encode_labels(
    y: pd.Series,
    le: Optional[LabelEncoder] = None,
    fit: bool = True,
) -> Tuple[np.ndarray, LabelEncoder]:
    """
    Encode disease labels to integer indices.

    Parameters
    ----------
    y : pd.Series
        Raw disease name series.
    le : LabelEncoder, optional
        Pre-fitted encoder; if None a new one is created.
    fit : bool
        Whether to fit the encoder on `y`.

    Returns
    -------
    (encoded_array, fitted_encoder)
    """
    if le is None:
        le = LabelEncoder()
    if fit:
        y_enc = le.fit_transform(y)
        logger.info(f"LabelEncoder fitted on {len(le.classes_)} classes")
    else:
        y_enc = le.transform(y)
    return y_enc.astype(np.int32), le


def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    scaler: Optional[StandardScaler] = None,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit a StandardScaler on X_train and transform both splits.

    Parameters
    ----------
    X_train, X_test : np.ndarray
    scaler : StandardScaler, optional  (fitted; skip re-fit if provided)

    Returns
    -------
    (X_train_scaled, X_test_scaled, fitted_scaler)
    """
    if scaler is None:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        logger.info("StandardScaler fitted on training data")
    else:
        X_train_s = scaler.transform(X_train)

    X_test_s = scaler.transform(X_test)
    return X_train_s.astype(np.float32), X_test_s.astype(np.float32), scaler


# ─────────────────────────────────────────────────────────────────────────────
# TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Stratified train/test split.

    Parameters
    ----------
    X : np.ndarray
    y : np.ndarray (encoded integer labels)
    test_size : float
    random_state : int

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info(
        f"Split → train: {X_train.shape[0]:,} | test: {X_test.shape[0]:,}"
    )
    return X_train, X_test, y_train, y_test


def get_cv_folds(
    n_splits: int = N_CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    """Return a configured StratifiedKFold cross-validator."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def run_preprocessing(
    dataset_path: Optional[Path] = None,
    save_artifacts: bool = True,
) -> Dict[str, object]:
    """
    Execute the complete preprocessing pipeline end-to-end.

    Parameters
    ----------
    dataset_path : Path, optional
    save_artifacts : bool
        If True, persist encoder, scaler, and feature names to disk.

    Returns
    -------
    dict containing:
        X_train, X_test, y_train, y_test      (raw feature splits)
        X_train_sc, X_test_sc                  (scaled splits for MLP)
        label_encoder, scaler, feature_names
        validation_report, df_clean
    """
    t0 = time.perf_counter()
    logger.info("=" * 60)
    logger.info("PREPROCESSING PIPELINE STARTED")
    logger.info("=" * 60)

    # 1. Load
    df_raw = load_raw_data(dataset_path)

    # 2. Validate
    val_report = validate_data(df_raw)

    # 3. Clean
    df_clean = clean_data(df_raw)

    # 4. Feature engineering
    df_clean = engineer_features(df_clean)

    # 5. Extract X, y
    feature_cols = [c for c in df_clean.columns if c != TARGET_COLUMN]
    X = df_clean[feature_cols].values.astype(np.float32)
    y_raw = df_clean[TARGET_COLUMN]

    logger.info(f"Feature matrix shape: {X.shape}")

    # 6. Encode labels
    y_enc, le = encode_labels(y_raw)

    # 7. Train/test split
    X_train, X_test, y_train, y_test = split_data(X, y_enc)

    # 8. Scale features (for MLP)
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    # 9. Save artifacts
    if save_artifacts:
        save_object(le, LABEL_ENCODER_PATH)
        save_object(scaler, SCALER_PATH)
        save_object(feature_cols, FEATURE_NAMES_PATH)
        logger.info("Preprocessing artifacts saved.")

    elapsed = time.perf_counter() - t0
    logger.info(f"Preprocessing complete in {elapsed:.2f}s")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_sc": X_train_sc,
        "X_test_sc": X_test_sc,
        "label_encoder": le,
        "scaler": scaler,
        "feature_names": feature_cols,
        "validation_report": val_report,
        "df_clean": df_clean,
        "n_classes": len(le.classes_),
        "class_names": list(le.classes_),
    }


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE-TIME PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_for_inference(
    selected_symptoms: List[str],
    feature_names: List[str],
    scaler: StandardScaler,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a list of user-selected symptom strings into model-ready arrays.

    Parameters
    ----------
    selected_symptoms : list[str]
    feature_names : list[str]
    scaler : StandardScaler

    Returns
    -------
    (X_raw, X_scaled) — both shape (1, n_features)
        X_raw   → for Random Forest
        X_scaled → for MLP
    """
    from src.utils import symptoms_to_feature_vector

    X_raw = symptoms_to_feature_vector(selected_symptoms, feature_names)
    X_scaled = scaler.transform(X_raw).astype(np.float32)
    return X_raw.astype(np.float32), X_scaled
