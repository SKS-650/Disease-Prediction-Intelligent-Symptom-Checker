#!/usr/bin/env python3
"""Generate 2x2 (one-vs-rest) confusion matrices for a selected class
and compare RF before/after tuning side-by-side.

Usage:
    python show_binary_confusion_comparison.py --class "Pneumonia"

Saves HTML and PNG to `assets/images/`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.utils import COMPARISON_PATH, LABEL_ENCODER_PATH, load_object


def binary_confusion_from_multi(cm: np.ndarray, class_idx: int) -> np.ndarray:
    """Return 2x2 confusion matrix (TP, FP, FN, TN) from multi-class cm for class_idx."""
    TP = int(cm[class_idx, class_idx])
    FN = int(cm[class_idx, :].sum() - TP)
    FP = int(cm[:, class_idx].sum() - TP)
    total = int(cm.sum())
    TN = int(total - TP - FN - FP)
    return np.array([[TP, FP], [FN, TN]])


def metrics_from_binary(cm2: np.ndarray) -> dict:
    TP, FP = cm2[0, 0], cm2[0, 1]
    FN, TN = cm2[1, 0], cm2[1, 1]
    total = TP + FP + FN + TN
    acc = (TP + TN) / total if total > 0 else 0.0
    prec = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    rec = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "total": total,
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "TN": TN,
    }


def find_class_index(encoder, class_name: str) -> int | None:
    classes = list(getattr(encoder, "classes_", []))
    # exact match
    if class_name in classes:
        return classes.index(class_name)
    # case-insensitive
    lowered = [c.lower() for c in classes]
    if class_name.lower() in lowered:
        return lowered.index(class_name.lower())
    # partial match
    for i, c in enumerate(classes):
        if class_name.lower() in c.lower():
            return i
    return None


def plot_binary_comparison(cm_before, cm_after, class_name: str, out_prefix: Path):
    m_before = metrics_from_binary(cm_before)
    m_after = metrics_from_binary(cm_after)

    # Prepare display matrices with counts and percentages (of total)
    total_before = int(cm_before.sum())
    total_after = int(cm_after.sum())

    def annotated_matrix(cm2, total):
        mat = []
        for i in range(2):
            row = []
            for j in range(2):
                cnt = int(cm2[i, j])
                pct = cnt / total if total > 0 else 0.0
                row.append(f"{cnt}\n{pct:.1%}")
            mat.append(row)
        return mat

    text_before = annotated_matrix(cm_before, total_before)
    text_after = annotated_matrix(cm_after, total_after)

    # Create 1x3 layout: heatmap before, heatmap after, metrics table
    fig = make_subplots(
        rows=1, cols=3,
        column_widths=[0.35, 0.35, 0.3],
        specs=[[{"type": "heatmap"}, {"type": "heatmap"}, {"type": "table"}]],
        subplot_titles=(f"Before Tuning — {class_name}", f"After Tuning — {class_name}", "Metrics")
    )

    x_labels = ["Pred +", "Pred -"]
    y_labels = ["True +", "True -"]

    # Heatmap before
    fig.add_trace(go.Heatmap(
        z=cm_before.tolist(),
        x=x_labels,
        y=y_labels,
        text=text_before,
        texttemplate="%{text}",
        colorscale=[[0, "#f7fbff"], [0.5, "#a5d6a7"], [1, "#00695c"]],
        showscale=False,
        hovertemplate="%{y} / %{x}: %{z}<extra></extra>",
    ), row=1, col=1)

    # Heatmap after
    fig.add_trace(go.Heatmap(
        z=cm_after.tolist(),
        x=x_labels,
        y=y_labels,
        text=text_after,
        texttemplate="%{text}",
        colorscale=[[0, "#f7fbff"], [0.5, "#a5d6a7"], [1, "#00695c"]],
        showscale=False,
        hovertemplate="%{y} / %{x}: %{z}<extra></extra>",
    ), row=1, col=2)

    # Metrics table
    delta_acc = m_after["accuracy"] - m_before["accuracy"]
    delta_f1 = m_after["f1"] - m_before["f1"]
    table = go.Table(
        header=dict(values=["Metric", "Before", "After", "Δ"], fill_color="#f2f2f2", align="left"),
        cells=dict(values=[
            ["Accuracy", "Precision", "Recall", "F1 Score", "Total Samples"],
            [f"{m_before['accuracy']:.3f}", f"{m_before['precision']:.3f}", f"{m_before['recall']:.3f}", f"{m_before['f1']:.3f}", f"{m_before['total']}"],
            [f"{m_after['accuracy']:.3f}", f"{m_after['precision']:.3f}", f"{m_after['recall']:.3f}", f"{m_after['f1']:.3f}", f"{m_after['total']}"],
            [f"{delta_acc:+.3f}", f"{m_after['precision']-m_before['precision']:+.3f}", f"{m_after['recall']-m_before['recall']:+.3f}", f"{delta_f1:+.3f}", "-"]
        ], fill_color=["#ffffff"]*5, align="left")
    )
    fig.add_trace(table, row=1, col=3)

    fig.update_layout(
        title_text=f"Binary Confusion Comparison — {class_name}",
        template="plotly_white",
        height=440,
        width=1000,
        margin=dict(t=80, b=40),
    )

    # Improve axis label fonts
    fig.update_xaxes(tickfont=dict(size=12), row=1, col=1)
    fig.update_xaxes(tickfont=dict(size=12), row=1, col=2)
    fig.update_yaxes(tickfont=dict(size=12), row=1, col=1)
    fig.update_yaxes(tickfont=dict(size=12), row=1, col=2)

    html_path = out_prefix.with_suffix(".html")
    png_path = out_prefix.with_suffix(".png")
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    print("Saved:", html_path)
    try:
        fig.write_image(str(png_path), engine="kaleido", width=1000, height=440)
        print("Saved:", png_path)
    except Exception as e:
        print("PNG export failed:", e)
        print("Install/upgrade kaleido and compatible plotly if needed (pip install -U plotly==6.1.1 kaleido)")


def main():
    parser = argparse.ArgumentParser(description="Show 2x2 confusion comparison for a class")
    parser.add_argument("--class", "-c", dest="class_name", type=str, required=True, help="Class name (partial match allowed)")
    parser.add_argument("--out", type=str, default=None, help="Output prefix path (default assets/images/rf_conf_<class>)")
    args = parser.parse_args()

    D = load_object(COMPARISON_PATH)

    encoder = load_object(LABEL_ENCODER_PATH)
    classes = list(getattr(encoder, "classes_", []))

    idx = find_class_index(encoder, args.class_name)
    if idx is None:
        print("Class not found. Available examples:")
        print("  ", ", ".join(classes[:30]))
        return

    cm_before = np.array(D["rf_before"]["test"]["confusion_matrix"])
    cm_after = np.array(D["rf_after"]["test"]["confusion_matrix"])

    cm2_before = binary_confusion_from_multi(cm_before, idx)
    cm2_after = binary_confusion_from_multi(cm_after, idx)

    out_dir = Path("assets") / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = classes[idx].replace(" ", "_")[:40]
    out_prefix = Path(args.out) if args.out else out_dir / f"rf_confusion_{safe_name}"

    plot_binary_comparison(cm2_before, cm2_after, classes[idx], out_prefix)


if __name__ == "__main__":
    main()
