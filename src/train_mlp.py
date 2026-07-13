"""
train_mlp.py
============
Multi-Layer Perceptron (MLP) training pipeline using TensorFlow / Keras with:
  - Baseline architecture
  - Hyperparameter tuning (grid-style loop)
  - EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
  - Training history persistence
  - Best model selection & persistence

Author : Disease-AI Team
Version: 1.0.0
"""

from __future__ import annotations

import os
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

# Suppress TF info/warning logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow import keras

# ── GPU Memory Growth (prevents OOM on 4GB VRAM) ─────────────────────────────
def _configure_gpu() -> None:
    """Enable memory growth on all available GPUs."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        import logging
        logging.getLogger("disease_ai").info(
            f"GPU enabled: {[g.name for g in gpus]}"
        )

_configure_gpu()
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)

from src.utils import (
    MLP_HISTORY_PATH,
    MLP_MODEL_PATH,
    MLP_RESULTS_PATH,
    RANDOM_STATE,
    SAVED_MODELS_DIR,
    Timer,
    logger,
    save_object,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────────────────────

tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# ─────────────────────────────────────────────────────────────────────────────
# DEFAULT HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_HP: Dict = {
    "hidden_layers": (256, 128, 64),
    "learning_rate": 1e-3,
    "batch_size": 64,
    "epochs": 20,
    "dropout_rate": 0.3,
    "activation": "relu",
    "optimizer": "adam",
    "l2_reg": 1e-4,
}

# Reduced hyperparameter space for the tuning loop
HP_SEARCH_SPACE: List[Dict] = [
    {"hidden_layers": (128, 64),      "lr": 1e-3, "dropout": 0.3, "batch": 64, "epochs": 20},
    {"hidden_layers": (256, 128),     "lr": 1e-3, "dropout": 0.3, "batch": 64, "epochs": 20},
    {"hidden_layers": (256, 128, 64), "lr": 5e-4, "dropout": 0.2, "batch": 64, "epochs": 20},
]

# ─────────────────────────────────────────────────────────────────────────────
# MODEL BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_mlp(
    input_dim: int,
    n_classes: int,
    hidden_layers: Tuple[int, ...] = (256, 128, 64),
    dropout_rate: float = 0.3,
    activation: str = "relu",
    learning_rate: float = 1e-3,
    optimizer: str = "adam",
    l2_reg: float = 1e-4,
) -> keras.Model:
    """
    Build and compile the MLP model.

    Architecture
    ------------
    Input → [Dense → BatchNorm → Dropout] × N → Dense(n_classes, softmax)

    Parameters
    ----------
    input_dim     : number of input features
    n_classes     : number of output disease classes
    hidden_layers : tuple of neuron counts per hidden layer
    dropout_rate  : fraction of neurons to drop
    activation    : hidden layer activation function
    learning_rate : optimizer learning rate
    optimizer     : 'adam' | 'rmsprop' | 'sgd'
    l2_reg        : L2 weight decay

    Returns
    -------
    compiled keras.Model
    """
    inputs = keras.Input(shape=(input_dim,), name="symptoms_input")
    x = inputs

    for i, units in enumerate(hidden_layers):
        x = layers.Dense(
            units,
            activation=activation,
            kernel_regularizer=regularizers.l2(l2_reg),
            name=f"dense_{i+1}",
        )(x)
        x = layers.BatchNormalization(name=f"bn_{i+1}")(x)
        x = layers.Dropout(dropout_rate, name=f"dropout_{i+1}")(x)

    outputs = layers.Dense(n_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="MLP_Disease_Predictor")

    # Select optimizer
    if optimizer.lower() == "adam":
        opt = keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer.lower() == "rmsprop":
        opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        opt = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)

    model.compile(
        optimizer=opt,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS
# ─────────────────────────────────────────────────────────────────────────────

def get_callbacks(
    model_save_path: str,
    patience_early: int = 8,
    patience_lr: int = 4,
    min_lr: float = 1e-6,
    tensorboard: bool = False,
) -> List:
    """
    Build the list of Keras callbacks.

    Includes
    --------
    - EarlyStopping    : stop when val_loss stops improving
    - ReduceLROnPlateau: halve LR when val_loss plateaus
    - ModelCheckpoint  : save best model weights automatically

    Parameters
    ----------
    model_save_path : str
    patience_early  : int
    patience_lr     : int
    min_lr          : float
    tensorboard     : bool

    Returns
    -------
    list of callback instances
    """
    cbs = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience_early,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=min_lr,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=model_save_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    if tensorboard:
        log_dir = str(SAVED_MODELS_DIR / "tb_logs")
        cbs.append(TensorBoard(log_dir=log_dir, histogram_freq=1))

    return cbs


# ─────────────────────────────────────────────────────────────────────────────
# BASELINE MLP
# ─────────────────────────────────────────────────────────────────────────────

def train_baseline_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    epochs: int = 20,
    batch_size: int = 64,
) -> Tuple[keras.Model, Dict, float]:
    """
    Train a default MLP as a baseline (no tuning).

    Returns
    -------
    (model, history_dict, elapsed_seconds)
    """
    logger.info("Training baseline MLP …")
    input_dim = X_train.shape[1]

    model = build_mlp(
        input_dim=input_dim,
        n_classes=n_classes,
        hidden_layers=(128, 64),
        dropout_rate=0.3,
        learning_rate=1e-3,
    )

    checkpoint_path = str(SAVED_MODELS_DIR / "mlp_baseline_checkpoint.keras")
    cbs = get_callbacks(checkpoint_path, patience_early=10, patience_lr=5)

    with Timer("MLP Baseline Training") as t:
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=cbs,
            verbose=0,
        )

    logger.info(f"Baseline MLP trained in {t.elapsed:.2f}s")
    return model, history.history, t.elapsed


# ─────────────────────────────────────────────────────────────────────────────
# HYPERPARAMETER TUNING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_mlp_hyperparam_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    search_space: Optional[List[Dict]] = None,
    epochs: int = 20,
) -> Tuple[keras.Model, Dict, Dict, float]:
    """
    Iterate over a predefined hyperparameter space and select the best
    model by validation accuracy.

    Parameters
    ----------
    X_train, y_train, X_val, y_val : arrays
    n_classes : int
    search_space : list of hyperparameter dicts
    epochs : int (max epochs per trial)

    Returns
    -------
    (best_model, best_history, best_hparams, total_elapsed_seconds)
    """
    if search_space is None:
        search_space = HP_SEARCH_SPACE

    logger.info(f"MLP Hyperparameter search over {len(search_space)} configs …")

    best_val_acc = 0.0
    best_model = None
    best_history = None
    best_hparams = None
    input_dim = X_train.shape[1]
    all_results = []

    t_total_start = time.perf_counter()

    for idx, hp in enumerate(search_space):
        logger.info(f"  Trial {idx+1}/{len(search_space)}: {hp}")

        model = build_mlp(
            input_dim=input_dim,
            n_classes=n_classes,
            hidden_layers=hp["hidden_layers"],
            dropout_rate=hp.get("dropout", 0.3),
            learning_rate=hp.get("lr", 1e-3),
        )

        checkpoint_path = str(SAVED_MODELS_DIR / f"mlp_trial_{idx+1}.keras")
        cbs = get_callbacks(checkpoint_path, patience_early=12, patience_lr=6)

        t_trial_start = time.perf_counter()
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=hp.get("epochs", epochs),
            batch_size=hp.get("batch", 64),
            callbacks=cbs,
            verbose=0,
        )
        trial_time = time.perf_counter() - t_trial_start

        val_acc = max(history.history["val_accuracy"])
        logger.info(f"  Trial {idx+1} best val_acc: {val_acc:.4f} ({trial_time:.1f}s)")

        all_results.append({
            "trial": idx + 1,
            "hparams": hp,
            "val_accuracy": val_acc,
            "time": trial_time,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model
            best_history = history.history
            best_hparams = hp

    total_elapsed = time.perf_counter() - t_total_start
    logger.info(f"Best MLP val_acc: {best_val_acc:.4f} | hparams: {best_hparams}")
    logger.info(f"Total search time: {total_elapsed:.2f}s")

    # Attach all_results to best_history for reporting
    if best_history is not None:
        best_history["all_trial_results"] = all_results

    return best_model, best_history, best_hparams, total_elapsed


# ─────────────────────────────────────────────────────────────────────────────
# MASTER TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    run_tuning: bool = True,
    save: bool = True,
) -> Dict:
    """
    Full MLP training pipeline.

    1. Baseline model
    2. Hyperparameter search (if run_tuning=True)
    3. Select best model
    4. Final evaluation on test set
    5. Save best model + history

    Parameters
    ----------
    X_train, y_train, X_test, y_test : arrays (X should be scaled)
    n_classes  : int
    run_tuning : bool
    save       : bool

    Returns
    -------
    results dict
    """
    logger.info("=" * 60)
    logger.info("MLP TRAINING PIPELINE")
    logger.info("=" * 60)

    results: Dict = {}

    # ── Use 10% of training for internal validation ────────────────────────
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=0.1,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    # ── Baseline ──────────────────────────────────────────────────────────────
    base_model, base_history, base_time = train_baseline_mlp(
        X_tr, y_tr, X_val, y_val, n_classes=n_classes
    )

    with Timer("MLP Baseline Predict") as pred_t_base:
        y_pred_base = np.argmax(base_model.predict(X_test, verbose=0), axis=1)

    base_test_acc = float(np.mean(y_pred_base == y_test))
    logger.info(f"Baseline MLP test acc: {base_test_acc:.4f}")

    results["baseline"] = {
        "test_accuracy": base_test_acc,
        "training_time": base_time,
        "history": base_history,
        "prediction_time": pred_t_base.elapsed,
    }

    best_model = base_model
    best_history = base_history
    best_hparams = DEFAULT_HP.copy()
    best_hparams["hidden_layers"] = (128, 64)

    # ── Hyperparameter tuning ─────────────────────────────────────────────────
    if run_tuning:
        tuned_model, tuned_history, tuned_hparams, tuning_time = (
            run_mlp_hyperparam_search(X_tr, y_tr, X_val, y_val, n_classes=n_classes)
        )

        with Timer("MLP Tuned Predict") as pred_t_tuned:
            y_pred_tuned = np.argmax(tuned_model.predict(X_test, verbose=0), axis=1)

        tuned_test_acc = float(np.mean(y_pred_tuned == y_test))
        logger.info(f"Tuned MLP test acc: {tuned_test_acc:.4f}")

        results["tuned"] = {
            "test_accuracy": tuned_test_acc,
            "training_time": tuning_time,
            "history": tuned_history,
            "hparams": tuned_hparams,
            "prediction_time": pred_t_tuned.elapsed,
        }

        if tuned_test_acc > base_test_acc:
            best_model = tuned_model
            best_history = tuned_history
            best_hparams = tuned_hparams

    # ── Final evaluation ─────────────────────────────────────────────────────
    with Timer("MLP Final Predict") as pred_t_final:
        y_pred_final_proba = best_model.predict(X_test, verbose=0)
        y_pred_final = np.argmax(y_pred_final_proba, axis=1)

    final_test_acc = float(np.mean(y_pred_final == y_test))
    final_train_acc = float(
        np.mean(np.argmax(best_model.predict(X_train, verbose=0), axis=1) == y_train)
    )

    results["best"] = {
        "model": best_model,
        "train_accuracy": final_train_acc,
        "test_accuracy": final_test_acc,
        "history": best_history,
        "hparams": best_hparams,
        "prediction_time": pred_t_final.elapsed,
        "n_classes": n_classes,
    }

    logger.info(f"Best MLP → train: {final_train_acc:.4f} | test: {final_test_acc:.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    if save:
        best_model.save(str(MLP_MODEL_PATH))
        logger.info(f"MLP model saved → {MLP_MODEL_PATH}")

        # Save training history (without model object)
        history_to_save = {k: v for k, v in best_history.items()
                           if k != "all_trial_results"}
        save_object(history_to_save, MLP_HISTORY_PATH)

        # Save results without model
        save_results = {k: {kk: vv for kk, vv in v.items() if kk not in ("model", "history")}
                        for k, v in results.items()}
        save_object(save_results, MLP_RESULTS_PATH)

    return results
