"""
train_rf.py
===========
Random Forest training pipeline with:
  - Baseline model
  - GridSearchCV tuning
  - RandomizedSearchCV tuning
  - Best model selection & persistence
  - Full evaluation metrics

Author : Disease-AI Team
Version: 1.0.0
"""

from __future__ import annotations

import time
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score

from src.utils import (
    RF_MODEL_PATH,
    RF_PARAM_GRID,
    RF_RANDOM_PARAM_DIST,
    RF_RESULTS_PATH,
    RANDOM_STATE,
    Timer,
    logger,
    save_object,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

CV_FOLDS: int = 3
N_ITER_RANDOM: int = 10        # RandomizedSearchCV iterations
SCORING: str = "accuracy"
N_JOBS: int = -1               # use all CPU cores


# ─────────────────────────────────────────────────────────────────────────────
# BASELINE MODEL
# ─────────────────────────────────────────────────────────────────────────────

def train_baseline_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[RandomForestClassifier, float]:
    """
    Train a default Random Forest as a baseline.

    Parameters
    ----------
    X_train : np.ndarray
    y_train : np.ndarray

    Returns
    -------
    (baseline_model, training_time_seconds)
    """
    logger.info("Training baseline Random Forest …")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbose=0,
    )
    with Timer("RF Baseline Training") as t:
        model.fit(X_train, y_train)

    logger.info(f"Baseline RF trained in {t.elapsed:.2f}s")
    return model, t.elapsed


# ─────────────────────────────────────────────────────────────────────────────
# GRID SEARCH CV
# ─────────────────────────────────────────────────────────────────────────────

def run_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: Optional[Dict] = None,
    cv: int = CV_FOLDS,
) -> Tuple[GridSearchCV, float]:
    """
    Run GridSearchCV over the RF parameter grid.

    Parameters
    ----------
    X_train, y_train : arrays
    param_grid : dict, optional  (uses default from utils if None)
    cv : int

    Returns
    -------
    (fitted_grid_search, elapsed_seconds)
    """
    if param_grid is None:
        # Use a reduced grid to keep runtime reasonable on large datasets
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 20, 30],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", "log2"],
            "criterion": ["gini", "entropy"],
        }

    logger.info(f"GridSearchCV — {len(param_grid)} params, {cv} folds")

    base_rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS)
    grid_search = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        cv=cv,
        scoring=SCORING,
        n_jobs=N_JOBS,
        verbose=1,
        refit=True,
        return_train_score=True,
    )

    with Timer("GridSearchCV") as t:
        grid_search.fit(X_train, y_train)

    logger.info(f"GridSearchCV best params : {grid_search.best_params_}")
    logger.info(f"GridSearchCV best CV acc : {grid_search.best_score_:.4f}")
    logger.info(f"GridSearchCV time        : {t.elapsed:.2f}s")
    return grid_search, t.elapsed


# ─────────────────────────────────────────────────────────────────────────────
# RANDOMIZED SEARCH CV
# ─────────────────────────────────────────────────────────────────────────────

def run_randomized_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_dist: Optional[Dict] = None,
    n_iter: int = N_ITER_RANDOM,
    cv: int = CV_FOLDS,
) -> Tuple[RandomizedSearchCV, float]:
    """
    Run RandomizedSearchCV over the RF parameter distribution.

    Parameters
    ----------
    X_train, y_train : arrays
    param_dist : dict, optional
    n_iter : int
    cv : int

    Returns
    -------
    (fitted_random_search, elapsed_seconds)
    """
    if param_dist is None:
        param_dist = RF_RANDOM_PARAM_DIST

    logger.info(f"RandomizedSearchCV — n_iter={n_iter}, cv={cv}")

    base_rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS)
    rand_search = RandomizedSearchCV(
        estimator=base_rf,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring=SCORING,
        n_jobs=N_JOBS,
        verbose=1,
        random_state=RANDOM_STATE,
        refit=True,
        return_train_score=True,
    )

    with Timer("RandomizedSearchCV") as t:
        rand_search.fit(X_train, y_train)

    logger.info(f"RandomizedSearchCV best params : {rand_search.best_params_}")
    logger.info(f"RandomizedSearchCV best CV acc : {rand_search.best_score_:.4f}")
    logger.info(f"RandomizedSearchCV time        : {t.elapsed:.2f}s")
    return rand_search, t.elapsed


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-VALIDATION OF BEST MODEL
# ─────────────────────────────────────────────────────────────────────────────

def cross_validate_rf(
    model: RandomForestClassifier,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = CV_FOLDS,
) -> Dict[str, float]:
    """
    Run k-fold cross-validation on a fitted/configured RF model.

    Parameters
    ----------
    model : RandomForestClassifier
    X, y  : arrays (full training set)
    cv    : int

    Returns
    -------
    dict with mean / std accuracy.
    """
    logger.info(f"Running {cv}-fold cross-validation …")
    scores = cross_val_score(model, X, y, cv=cv, scoring=SCORING, n_jobs=N_JOBS)
    result = {
        "cv_scores": scores.tolist(),
        "cv_mean": float(scores.mean()),
        "cv_std": float(scores.std()),
    }
    logger.info(f"CV accuracy: {result['cv_mean']:.4f} ± {result['cv_std']:.4f}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# MASTER TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    run_grid: bool = True,
    run_random: bool = True,
    save: bool = True,
    cv_folds: int = CV_FOLDS,
    n_iter_random: int = N_ITER_RANDOM,
) -> Dict:
    """
    Full Random Forest training pipeline.

    1. Baseline model
    2. GridSearchCV tuning   (if run_grid=True)
    3. RandomizedSearchCV    (if run_random=True)
    4. Select best model by CV accuracy
    5. Cross-validate best model
    6. Save best model + results dict

    Parameters
    ----------
    X_train, y_train, X_test, y_test : arrays
    run_grid   : bool
    run_random : bool
    save       : bool

    Returns
    -------
    results dict with all metrics and models
    """
    logger.info("=" * 60)
    logger.info("RANDOM FOREST TRAINING PIPELINE")
    logger.info("=" * 60)

    results: Dict = {}

    # ── Baseline ──────────────────────────────────────────────────────────────
    baseline_model, baseline_time = train_baseline_rf(X_train, y_train)

    baseline_train_acc = baseline_model.score(X_train, y_train)
    baseline_test_acc  = baseline_model.score(X_test, y_test)
    logger.info(f"Baseline → train acc: {baseline_train_acc:.4f} | test acc: {baseline_test_acc:.4f}")

    results["baseline"] = {
        "model": baseline_model,
        "train_accuracy": baseline_train_acc,
        "test_accuracy": baseline_test_acc,
        "training_time": baseline_time,
        "params": baseline_model.get_params(),
    }

    best_model = baseline_model
    best_cv_score = baseline_test_acc

    tuned_model = None
    tuned_training_time = 0.0
    tuned_source = None
    tuned_cv_score = float("-inf")

    # ── GridSearchCV ──────────────────────────────────────────────────────────
    if run_grid:
        grid_search, grid_time = run_grid_search(X_train, y_train, cv=cv_folds)
        grid_test_acc = grid_search.best_estimator_.score(X_test, y_test)
        logger.info(f"GridSearchCV test acc: {grid_test_acc:.4f}")

        results["grid_search"] = {
            "best_params": grid_search.best_params_,
            "best_cv_score": grid_search.best_score_,
            "test_accuracy": grid_test_acc,
            "training_time": grid_time,
            "model": grid_search.best_estimator_,
            "cv_results": grid_search.cv_results_,
        }

        tuned_model = grid_search.best_estimator_
        tuned_training_time = grid_time
        tuned_source = "grid_search"
        tuned_cv_score = grid_search.best_score_

        if grid_search.best_score_ > best_cv_score:
            best_model = grid_search.best_estimator_
            best_cv_score = grid_search.best_score_

    # ── RandomizedSearchCV ────────────────────────────────────────────────────
    if run_random:
        rand_search, rand_time = run_randomized_search(
            X_train,
            y_train,
            n_iter=n_iter_random,
            cv=cv_folds,
        )
        rand_test_acc = rand_search.best_estimator_.score(X_test, y_test)
        logger.info(f"RandomizedSearchCV test acc: {rand_test_acc:.4f}")

        results["random_search"] = {
            "best_params": rand_search.best_params_,
            "best_cv_score": rand_search.best_score_,
            "test_accuracy": rand_test_acc,
            "training_time": rand_time,
            "model": rand_search.best_estimator_,
            "cv_results": rand_search.cv_results_,
        }

        if tuned_model is None or rand_search.best_score_ > tuned_cv_score:
            tuned_model = rand_search.best_estimator_
            tuned_training_time = rand_time
            tuned_source = "random_search"
            tuned_cv_score = rand_search.best_score_

        if rand_search.best_score_ > best_cv_score:
            best_model = rand_search.best_estimator_
            best_cv_score = rand_search.best_score_

    # ── Cross-validate best model ─────────────────────────────────────────────
    cv_result = cross_validate_rf(best_model, X_train, y_train, cv=cv_folds)

    # ── Measure prediction time ───────────────────────────────────────────────
    with Timer("RF Predict") as pred_t:
        y_pred = best_model.predict(X_test)

    best_test_acc = best_model.score(X_test, y_test)
    best_train_acc = best_model.score(X_train, y_train)

    # Feature importances
    feature_importances = best_model.feature_importances_.tolist()

    best_training_time = baseline_time
    if best_model is not baseline_model and tuned_model is not None:
        best_training_time = tuned_training_time

    if tuned_model is not None:
        results["tuned"] = {
            "model": tuned_model,
            "best_cv_score": tuned_cv_score,
            "training_time": tuned_training_time,
            "source": tuned_source,
        }

    results["best"] = {
        "model": best_model,
        "train_accuracy": best_train_acc,
        "test_accuracy": best_test_acc,
        "cv_mean": cv_result["cv_mean"],
        "cv_std": cv_result["cv_std"],
        "cv_scores": cv_result["cv_scores"],
        "prediction_time": pred_t.elapsed,
        "training_time": best_training_time,
        "feature_importances": feature_importances,
        "best_params": best_model.get_params(),
    }

    logger.info(f"Best RF test accuracy: {best_test_acc:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    if save:
        # Only save the best model (not the full results dict — too large)
        save_object(best_model, RF_MODEL_PATH)

        # Save a results dict without the raw model objects (for reporting)
        save_results = {
            k: {kk: vv for kk, vv in v.items() if kk not in ("model", "cv_results")}
            for k, v in results.items()
        }
        save_object(save_results, RF_RESULTS_PATH)
        logger.info("RF model and results saved.")

    return results
