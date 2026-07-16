#!/usr/bin/env python3
"""Save an interactive Plotly chart of Random Forest feature importances.

Usage:
    python show_rf_feature_importance.py --top-n 25

Saves HTML (interactive) to `assets/images/` and attempts PNG export if `kaleido` is installed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.utils import RF_MODEL_PATH, FEATURE_NAMES_PATH, ASSETS_DIR, load_object
from src.visualization import plot_feature_importance


def main(top_n: int = 25) -> None:
    if not RF_MODEL_PATH.exists():
        raise FileNotFoundError(f"RF model not found: {RF_MODEL_PATH}")
    if not FEATURE_NAMES_PATH.exists():
        raise FileNotFoundError(f"Feature names file not found: {FEATURE_NAMES_PATH}")

    model = load_object(RF_MODEL_PATH)
    feature_names = load_object(FEATURE_NAMES_PATH)

    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        raise ValueError("Loaded model does not expose `feature_importances_`.")

    fig = plot_feature_importance(importances.tolist(), feature_names, top_n=top_n)

    out_dir = ASSETS_DIR / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    html_path = out_dir / f"rf_feature_importances_top{top_n}.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    print(f"Saved interactive plot to {html_path}")

    png_path = out_dir / f"rf_feature_importances_top{top_n}.png"
    try:
        # Prefer kaleido engine for static image export and surface any errors
        import kaleido  # noqa: F401
        fig.write_image(str(png_path), width=1000, height=700, engine="kaleido")
        print(f"Saved PNG to {png_path}")
    except Exception as e:
        print("PNG export failed:", e)
        print("Ensure 'kaleido' is installed and compatible with Plotly (pip install kaleido).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Show Random Forest feature importances")
    parser.add_argument("--top-n", type=int, default=25, help="Number of top features to display")
    args = parser.parse_args()
    main(args.top_n)
