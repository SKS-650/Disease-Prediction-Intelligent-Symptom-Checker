"""Copy the small, existing inference/report artifacts into the deploy image.

The large Random Forest pickle is intentionally not copied. It can be supplied
through DISEASE_MODEL_DIR on a host with enough memory and mounted storage.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ARTIFACT_NAMES = (
    "mlp_model.keras",
    "label_encoder.joblib",
    "scaler.joblib",
    "feature_names.joblib",
    "mlp_results.joblib",
    "mlp_history.joblib",
    "rf_results.joblib",
    "comparison_results.joblib",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("saved_models"),
        help="Directory containing the existing trained artifacts (default: saved_models)",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("deployment_artifacts"),
        help="Tracked, small-artifact directory used by the Docker image",
    )
    args = parser.parse_args()

    missing = [name for name in ARTIFACT_NAMES if not (args.source / name).is_file()]
    if missing:
        parser.error(f"source directory is missing: {', '.join(missing)}")

    args.destination.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACT_NAMES:
        shutil.copy2(args.source / name, args.destination / name)
        print(f"Updated {args.destination / name}")

    print("Random Forest weights were not copied; the full model stays in saved_models/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
