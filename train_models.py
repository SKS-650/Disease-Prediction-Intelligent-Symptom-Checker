"""
train_models.py
===============
Master training script — runs the complete ML pipeline end-to-end:
  1. Preprocessing
  2. Random Forest training + tuning
  3. MLP training + tuning
  4. Full evaluation + comparison
  5. Saves all artifacts

Run this once before launching the Streamlit app.

Usage
-----
    python train_models.py [--fast] [--no-grid] [--no-mlp-tune]

    --fast         : skip grid search and MLP hyperparameter tuning (for quick demo)
    --no-grid      : skip GridSearchCV for RF
    --no-mlp-tune  : skip MLP hyperparameter search

Author : Disease-AI Team
Version: 1.0.0
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Add project root to Python path (needed when running from any directory)
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import logger
from src.preprocessing import run_preprocessing
from src.train_rf import train_random_forest
from src.train_mlp import train_mlp
from src.evaluate import run_full_evaluation


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Disease Prediction — Master Training Script"
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Fast mode: skip all tuning (quick demo run)"
    )
    parser.add_argument(
        "--no-grid", action="store_true",
        help="Skip GridSearchCV for Random Forest"
    )
    parser.add_argument(
        "--no-mlp-tune", action="store_true",
        help="Skip MLP hyperparameter search"
    )
    return parser.parse_args()


def resolve_training_flags(args: argparse.Namespace) -> dict[str, bool]:
    """Return the training flags for the selected run mode."""
    return {
        "run_grid": not (args.fast or args.no_grid),
        "run_random": not args.fast,
        "run_mlp_tune": not (args.fast or args.no_mlp_tune),
    }


def main() -> None:
    """Execute the complete training pipeline."""
    args = parse_args()

    # Determine modes
    flags = resolve_training_flags(args)
    run_grid = flags["run_grid"]
    run_random = flags["run_random"]
    run_mlp_tune = flags["run_mlp_tune"]

    logger.info("=" * 70)
    logger.info("  DISEASE PREDICTION & INTELLIGENT SYMPTOM CHECKER")
    logger.info("  Master Training Pipeline")
    logger.info("=" * 70)
    logger.info(f"  Mode       : {'FAST (no tuning)' if args.fast else 'FULL'}")
    logger.info(f"  RF Grid    : {'YES' if run_grid else 'NO'}")
    logger.info(f"  RF Random  : YES")
    logger.info(f"  MLP Tuning : {'YES' if run_mlp_tune else 'NO'}")
    logger.info("=" * 70)

    pipeline_start = time.perf_counter()

    # ── STEP 1: Preprocessing ─────────────────────────────────────────────────
    logger.info("\n[STEP 1/4] PREPROCESSING")
    prep = run_preprocessing(save_artifacts=True)

    X_train     = prep["X_train"]
    X_test      = prep["X_test"]
    y_train     = prep["y_train"]
    y_test      = prep["y_test"]
    X_train_sc  = prep["X_train_sc"]
    X_test_sc   = prep["X_test_sc"]
    le          = prep["label_encoder"]
    n_classes   = prep["n_classes"]
    class_names = prep["class_names"]

    logger.info(f"  Train samples : {len(X_train):,}")
    logger.info(f"  Test  samples : {len(X_test):,}")
    logger.info(f"  Features      : {X_train.shape[1]}")
    logger.info(f"  Classes       : {n_classes}")

    # ── STEP 2: Random Forest ─────────────────────────────────────────────────
    logger.info("\n[STEP 2/4] RANDOM FOREST TRAINING")
    rf_results = train_random_forest(
        X_train, y_train,
        X_test,  y_test,
        run_grid=run_grid,
        run_random=run_random,
        save=True,
        cv_folds=3 if args.fast else 4,
        n_iter_random=8 if args.fast else 12,
    )

    rf_baseline_model  = rf_results["baseline"]["model"]
    rf_tuned_model     = rf_results.get("tuned", {}).get("model", rf_baseline_model)
    rf_best_model      = rf_results["best"]["model"]
    rf_baseline_time   = rf_results["baseline"]["training_time"]
    rf_tuned_time      = rf_results.get("tuned", {}).get("training_time", rf_baseline_time)
    rf_best_time       = rf_results["best"].get("training_time", rf_baseline_time)

    logger.info(f"  Baseline RF test acc : {rf_results['baseline']['test_accuracy']:.4f}")
    logger.info(f"  Tuned RF model source : {rf_results.get('tuned', {}).get('source', 'none')}")
    logger.info(f"  Best RF test acc     : {rf_results['best']['test_accuracy']:.4f}")

    # ── STEP 3: MLP ───────────────────────────────────────────────────────────
    logger.info("\n[STEP 3/4] MLP TRAINING")
    mlp_results = train_mlp(
        X_train_sc, y_train,
        X_test_sc,  y_test,
        n_classes=n_classes,
        run_tuning=run_mlp_tune,
        save=True,
    )

    mlp_baseline_model = mlp_results["baseline"].get("model", mlp_results["best"]["model"])
    mlp_tuned_model    = mlp_results.get("tuned", {}).get("model", mlp_baseline_model)
    mlp_best_model     = mlp_results["best"]["model"]
    mlp_baseline_time  = mlp_results["baseline"]["training_time"]
    mlp_tuned_time     = mlp_results.get("tuned", {}).get("training_time", mlp_baseline_time)
    mlp_best_time      = mlp_results["best"].get("training_time", mlp_baseline_time)

    logger.info(f"  Baseline MLP test acc : {mlp_results['baseline']['test_accuracy']:.4f}")
    logger.info(f"  Best MLP test acc     : {mlp_results['best']['test_accuracy']:.4f}")

    # ── STEP 4: Evaluation & Comparison ──────────────────────────────────────
    logger.info("\n[STEP 4/4] EVALUATION & COMPARISON")
    eval_results = run_full_evaluation(
        rf_baseline=rf_baseline_model,
        rf_tuned=rf_tuned_model,
        rf_best=rf_best_model,
        mlp_baseline=mlp_baseline_model,
        mlp_tuned=mlp_tuned_model,
        mlp_best=mlp_best_model,
        X_train_raw=X_train,
        y_train=y_train,
        X_test_raw=X_test,
        y_test=y_test,
        X_train_sc=X_train_sc,
        X_test_sc=X_test_sc,
        class_names=class_names,
        rf_baseline_time=rf_baseline_time,
        rf_tuned_time=rf_tuned_time,
        rf_best_time=rf_best_time,
        mlp_baseline_time=mlp_baseline_time,
        mlp_tuned_time=mlp_tuned_time,
        mlp_best_time=mlp_best_time,
        save=True,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = time.perf_counter() - pipeline_start
    comp_df = eval_results["comparison_df"]

    logger.info("\n" + "=" * 70)
    logger.info("  FINAL COMPARISON SUMMARY")
    logger.info("=" * 70)
    logger.info(comp_df.to_string(index=False))
    logger.info(f"\n  Total pipeline time: {total_time:.1f}s ({total_time/60:.1f} min)")
    logger.info("=" * 70)
    logger.info("\n✅ Training complete! Launch the app with:")
    logger.info("   streamlit run app.py")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
