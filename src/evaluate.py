"""
evaluate.py
===========
Comprehensive model evaluation for both Random Forest and MLP models.

Metrics computed
----------------
- Accuracy
- Precision (macro / weighted)
- Recall (macro / weighted)
- F1 Score (macro / weighted)
- ROC AUC (macro OvR)
- Log Loss
- Cohen Kappa
- Matthews Correlation Coefficient (MCC)
- Confusion Matrix
- Per-class Report
- Training / Prediction Time

Author : Disease-AI Team
Version: 1.0.0
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from src.utils import COMPARISON_PATH, logger, save_object

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CORE METRIC COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    training_time: float = 0.0,
    prediction_time: float = 0.0,
    model_name: str = "Model",
) -> Dict[str, Any]:
    """
    Compute a comprehensive set of classification metrics.

    Parameters
    ----------
    y_true        : ground-truth integer labels
    y_pred        : predicted integer labels
    y_proba       : predicted class probabilities (n_samples, n_classes)
    class_names   : list of string class names (for report)
    training_time : seconds
    prediction_time: seconds
    model_name    : string label

    Returns
    -------
    dict of metric name → value
    """
    metrics: Dict[str, Any] = {"model_name": model_name}

    # Basic classification metrics
    metrics["accuracy"]            = float(accuracy_score(y_true, y_pred))
    metrics["precision_macro"]     = float(precision_score(y_true, y_pred, average="macro",    zero_division=0))
    metrics["precision_weighted"]  = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics["recall_macro"]        = float(recall_score(y_true, y_pred, average="macro",    zero_division=0))
    metrics["recall_weighted"]     = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics["f1_macro"]            = float(f1_score(y_true, y_pred, average="macro",    zero_division=0))
    metrics["f1_weighted"]         = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    metrics["cohen_kappa"]         = float(cohen_kappa_score(y_true, y_pred))
    metrics["mcc"]                 = float(matthews_corrcoef(y_true, y_pred))

    # Confusion matrix
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()

    # Per-class classification report
    if class_names is not None:
        target_names = class_names
    else:
        target_names = None
    report_dict = classification_report(
        y_true, y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    metrics["classification_report"] = report_dict

    # ROC AUC (requires probabilities)
    if y_proba is not None:
        n_classes = y_proba.shape[1]
        try:
            if n_classes == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                y_bin = label_binarize(y_true, classes=list(range(n_classes)))
                metrics["roc_auc"] = float(
                    roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
                )
        except Exception as e:
            logger.warning(f"ROC AUC calculation failed: {e}")
            metrics["roc_auc"] = np.nan

        # Log Loss
        try:
            metrics["log_loss"] = float(log_loss(y_true, y_proba))
        except Exception as e:
            logger.warning(f"Log loss calculation failed: {e}")
            metrics["log_loss"] = np.nan
    else:
        metrics["roc_auc"] = np.nan
        metrics["log_loss"] = np.nan

    # Timing
    metrics["training_time"]   = round(training_time, 4)
    metrics["prediction_time"] = round(prediction_time, 6)

    logger.info(
        f"{model_name} → acc: {metrics['accuracy']:.4f} | "
        f"f1_macro: {metrics['f1_macro']:.4f} | "
        f"kappa: {metrics['cohen_kappa']:.4f}"
    )
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# RANDOM FOREST EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_rf(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Optional[List[str]] = None,
    training_time: float = 0.0,
    before_tuning: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate a Random Forest model on train and test sets.

    Parameters
    ----------
    model         : fitted RandomForestClassifier
    X_train, y_train, X_test, y_test : arrays
    class_names   : list[str]
    training_time : float
    before_tuning : bool  (used only for labelling)

    Returns
    -------
    dict with 'train' and 'test' sub-dicts
    """
    import time

    label = "RF (Before Tuning)" if before_tuning else "RF (After Tuning)"

    # Predict on test
    t0 = time.perf_counter()
    y_pred_test = model.predict(X_test)
    pred_time_test = time.perf_counter() - t0

    # Probabilities for test
    y_proba_test = model.predict_proba(X_test)

    # Predict on train
    y_pred_train = model.predict(X_train)

    test_metrics = compute_metrics(
        y_true=y_test,
        y_pred=y_pred_test,
        y_proba=y_proba_test,
        class_names=class_names,
        training_time=training_time,
        prediction_time=pred_time_test,
        model_name=label,
    )

    train_metrics = compute_metrics(
        y_true=y_train,
        y_pred=y_pred_train,
        y_proba=model.predict_proba(X_train),
        class_names=class_names,
        model_name=f"{label} [train]",
    )

    return {
        "test": test_metrics,
        "train": train_metrics,
        "label": label,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MLP EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_mlp(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Optional[List[str]] = None,
    training_time: float = 0.0,
    before_tuning: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate a Keras MLP model on train and test sets.

    Parameters
    ----------
    model         : fitted Keras model
    X_train, y_train, X_test, y_test : arrays  (X must be scaled)
    class_names   : list[str]
    training_time : float
    before_tuning : bool

    Returns
    -------
    dict with 'train' and 'test' sub-dicts
    """
    import time

    label = "MLP (Before Tuning)" if before_tuning else "MLP (After Tuning)"

    # Predict on test
    t0 = time.perf_counter()
    y_proba_test = model.predict(X_test, verbose=0)
    pred_time_test = time.perf_counter() - t0
    y_pred_test = np.argmax(y_proba_test, axis=1)

    # Predict on train
    y_proba_train = model.predict(X_train, verbose=0)
    y_pred_train = np.argmax(y_proba_train, axis=1)

    test_metrics = compute_metrics(
        y_true=y_test,
        y_pred=y_pred_test,
        y_proba=y_proba_test,
        class_names=class_names,
        training_time=training_time,
        prediction_time=pred_time_test,
        model_name=label,
    )

    train_metrics = compute_metrics(
        y_true=y_train,
        y_pred=y_pred_train,
        y_proba=y_proba_train,
        class_names=class_names,
        model_name=f"{label} [train]",
    )

    return {
        "test": test_metrics,
        "train": train_metrics,
        "label": label,
    }


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON TABLE
# ─────────────────────────────────────────────────────────────────────────────

COMPARISON_METRICS: List[str] = [
    "accuracy", "precision_macro", "recall_macro", "f1_macro",
    "f1_weighted", "roc_auc", "log_loss", "cohen_kappa", "mcc",
    "training_time", "prediction_time",
]

COMPARISON_LABELS: Dict[str, str] = {
    "accuracy":           "Accuracy",
    "precision_macro":    "Precision (Macro)",
    "recall_macro":       "Recall (Macro)",
    "f1_macro":           "F1 Score (Macro)",
    "f1_weighted":        "F1 Score (Weighted)",
    "roc_auc":            "ROC AUC",
    "log_loss":           "Log Loss",
    "cohen_kappa":        "Cohen Kappa",
    "mcc":                "MCC",
    "training_time":      "Training Time (s)",
    "prediction_time":    "Prediction Time (s)",
}


def build_comparison_table(
    rf_before: Dict,
    rf_after: Dict,
    mlp_before: Dict,
    mlp_after: Dict,
) -> pd.DataFrame:
    """
    Build a DataFrame comparing all four model variants across metrics.

    Parameters
    ----------
    rf_before, rf_after, mlp_before, mlp_after : dicts with 'test' sub-dict

    Returns
    -------
    pd.DataFrame  (metrics as rows, models as columns)
    """
    columns = {
        "RF Before Tuning":  rf_before["test"],
        "RF After Tuning":   rf_after["test"],
        "MLP Before Tuning": mlp_before["test"],
        "MLP After Tuning":  mlp_after["test"],
    }

    rows = []
    for metric_key in COMPARISON_METRICS:
        row = {"Metric": COMPARISON_LABELS.get(metric_key, metric_key)}
        for col_name, mdict in columns.items():
            val = mdict.get(metric_key, np.nan)
            row[col_name] = round(float(val), 4) if not np.isnan(float(val) if isinstance(val, (int, float)) else 0) else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# MASTER EVALUATION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def run_full_evaluation(
    rf_baseline,
    rf_tuned,
    rf_best,
    mlp_baseline,
    mlp_tuned,
    mlp_best,
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    X_train_sc: np.ndarray,
    X_test_sc: np.ndarray,
    class_names: Optional[List[str]] = None,
    rf_baseline_time: float = 0.0,
    rf_tuned_time: float = 0.0,
    rf_best_time: float = 0.0,
    mlp_baseline_time: float = 0.0,
    mlp_tuned_time: float = 0.0,
    mlp_best_time: float = 0.0,
    save: bool = True,
) -> Dict[str, Any]:
    """
    Run full evaluation for all four model variants and build comparison.

    Parameters
    ----------
    rf_baseline, rf_best     : RandomForestClassifier instances
    mlp_baseline, mlp_best   : Keras Model instances
    X_train_raw, X_test_raw  : unscaled arrays (for RF)
    X_train_sc, X_test_sc    : scaled arrays (for MLP)
    y_train, y_test           : label arrays
    class_names               : list[str]
    *_time                    : training times in seconds
    save                      : bool

    Returns
    -------
    dict with all evaluation results and comparison table
    """
    logger.info("=" * 60)
    logger.info("MODEL EVALUATION")
    logger.info("=" * 60)

    rf_b = evaluate_rf(
        rf_baseline, X_train_raw, y_train, X_test_raw, y_test,
        class_names=class_names,
        training_time=rf_baseline_time,
        before_tuning=True,
    )
    rf_a = evaluate_rf(
        rf_tuned, X_train_raw, y_train, X_test_raw, y_test,
        class_names=class_names,
        training_time=rf_tuned_time,
        before_tuning=False,
    )
    mlp_b = evaluate_mlp(
        mlp_baseline, X_train_sc, y_train, X_test_sc, y_test,
        class_names=class_names,
        training_time=mlp_baseline_time,
        before_tuning=True,
    )
    mlp_a = evaluate_mlp(
        mlp_tuned, X_train_sc, y_train, X_test_sc, y_test,
        class_names=class_names,
        training_time=mlp_tuned_time,
        before_tuning=False,
    )

    comparison_df = build_comparison_table(rf_b, rf_a, mlp_b, mlp_a)

    full_results = {
        "rf_before": rf_b,
        "rf_after":  rf_a,
        "mlp_before": mlp_b,
        "mlp_after":  mlp_a,
        "comparison_df": comparison_df,
    }

    if save:
        # Save without heavy model objects
        to_save = {
            k: v for k, v in full_results.items()
            if k != "comparison_df"
        }
        to_save["comparison_df"] = comparison_df.to_dict()
        save_object(to_save, COMPARISON_PATH)
        logger.info("Evaluation results saved.")

    # Print summary
    logger.info("\nCOMPARISON TABLE:")
    logger.info(comparison_df.to_string(index=False))

    return full_results
