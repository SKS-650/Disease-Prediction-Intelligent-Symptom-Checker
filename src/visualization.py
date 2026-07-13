"""
visualization.py
================
All EDA and model evaluation visualizations.
Uses Plotly (interactive), Matplotlib, and Seaborn for static charts.

Author : Disease-AI Team
Version: 1.0.0
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# THEME / PALETTE
# ─────────────────────────────────────────────────────────────────────────────

GREEN_PALETTE = [
    "#00C851", "#00897B", "#26A69A", "#4CAF50", "#81C784",
    "#A5D6A7", "#2E7D32", "#388E3C", "#43A047", "#66BB6A",
]
PLOTLY_TEMPLATE = "plotly_white"
BRAND_GREEN = "#00C851"
BRAND_TEAL  = "#00897B"
BRAND_MINT  = "#81C784"


# ─────────────────────────────────────────────────────────────────────────────
# EDA CHARTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_disease_distribution(df: pd.DataFrame, top_n: int = 30) -> go.Figure:
    """
    Horizontal bar chart of top-N disease frequencies.

    Parameters
    ----------
    df    : cleaned DataFrame with 'diseases' column
    top_n : int

    Returns
    -------
    plotly Figure
    """
    counts = df["diseases"].value_counts().head(top_n).reset_index()
    counts.columns = ["Disease", "Count"]
    counts["Disease"] = counts["Disease"].str.title()
    counts = counts.sort_values("Count", ascending=True)

    fig = px.bar(
        counts, x="Count", y="Disease",
        orientation="h",
        title=f"🏥 Top {top_n} Disease Distribution",
        color="Count",
        color_continuous_scale=["#A5D6A7", "#00C851", "#00897B"],
        template=PLOTLY_TEMPLATE,
        labels={"Count": "Number of Samples", "Disease": ""},
    )
    fig.update_layout(
        height=700,
        showlegend=False,
        coloraxis_showscale=False,
        title_font_size=18,
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_symptom_frequency(df: pd.DataFrame, top_n: int = 30) -> go.Figure:
    """
    Bar chart showing which symptoms appear most frequently.

    Parameters
    ----------
    df    : cleaned DataFrame
    top_n : int

    Returns
    -------
    plotly Figure
    """
    feature_cols = [c for c in df.columns if c not in ("diseases", "symptom_count", "symptom_density")]
    symptom_freq = df[feature_cols].sum().sort_values(ascending=False).head(top_n)
    symptom_df = pd.DataFrame({
        "Symptom": [s.title() for s in symptom_freq.index],
        "Frequency": symptom_freq.values,
    })

    fig = px.bar(
        symptom_df,
        x="Symptom",
        y="Frequency",
        title=f"🤒 Top {top_n} Most Frequent Symptoms",
        color="Frequency",
        color_continuous_scale=["#A5D6A7", "#00C851", "#004D40"],
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        height=500,
        coloraxis_showscale=False,
        title_font_size=18,
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_class_distribution_pie(df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    """
    Donut chart of class distribution for the top-N diseases.

    Parameters
    ----------
    df    : cleaned DataFrame
    top_n : int

    Returns
    -------
    plotly Figure
    """
    top_diseases = df["diseases"].value_counts().head(top_n)
    labels = [d.title() for d in top_diseases.index]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=top_diseases.values,
        hole=0.45,
        marker=dict(colors=px.colors.qualitative.Set3),
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
    ))
    fig.update_layout(
        title=f"🧬 Disease Class Distribution (Top {top_n})",
        title_font_size=18,
        height=500,
        template=PLOTLY_TEMPLATE,
    )
    return fig


def plot_symptom_count_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Histogram of symptom counts per sample.

    Parameters
    ----------
    df : cleaned DataFrame with 'symptom_count' column

    Returns
    -------
    plotly Figure
    """
    fig = px.histogram(
        df,
        x="symptom_count",
        nbins=40,
        title="📊 Distribution of Symptom Count per Sample",
        color_discrete_sequence=[BRAND_GREEN],
        template=PLOTLY_TEMPLATE,
        labels={"symptom_count": "Number of Symptoms", "count": "Frequency"},
    )
    fig.update_layout(
        height=400,
        plot_bgcolor="rgba(0,0,0,0)",
        title_font_size=18,
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 25) -> go.Figure:
    """
    Heatmap of symptom-symptom correlations (top-N by variance).

    Parameters
    ----------
    df    : cleaned DataFrame
    top_n : int

    Returns
    -------
    plotly Figure
    """
    feature_cols = [c for c in df.columns
                    if c not in ("diseases", "symptom_count", "symptom_density")]

    # Select top-N highest-variance features
    variances = df[feature_cols].var().sort_values(ascending=False)
    top_features = variances.head(top_n).index.tolist()
    corr = df[top_features].corr()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=[s.replace("_", " ").title()[:20] for s in corr.columns],
        y=[s.replace("_", " ").title()[:20] for s in corr.index],
        colorscale="RdYlGn",
        zmid=0,
        text=corr.round(2).values,
        texttemplate="%{text}",
        showscale=True,
        hoverongaps=False,
    ))
    fig.update_layout(
        title=f"🔥 Symptom Correlation Heatmap (Top {top_n})",
        height=700,
        title_font_size=18,
        template=PLOTLY_TEMPLATE,
        xaxis_tickangle=-45,
    )
    return fig


def plot_symptoms_per_disease(df: pd.DataFrame, top_n: int = 20) -> go.Figure:
    """
    Box plot of symptom count distribution per disease (top-N).

    Parameters
    ----------
    df    : cleaned DataFrame
    top_n : int

    Returns
    -------
    plotly Figure
    """
    top_diseases = df["diseases"].value_counts().head(top_n).index.tolist()
    subset = df[df["diseases"].isin(top_diseases)].copy()
    subset["diseases"] = subset["diseases"].str.title()

    fig = px.box(
        subset,
        x="diseases",
        y="symptom_count",
        title=f"📦 Symptom Count per Disease (Top {top_n})",
        color="diseases",
        color_discrete_sequence=px.colors.qualitative.Set2,
        template=PLOTLY_TEMPLATE,
        labels={"diseases": "", "symptom_count": "Symptom Count"},
    )
    fig.update_layout(
        height=500,
        showlegend=False,
        xaxis_tickangle=-45,
        title_font_size=18,
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MODEL EVALUATION CHARTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: List[List[int]],
    class_names: List[str],
    title: str = "Confusion Matrix",
    max_classes: int = 30,
) -> go.Figure:
    """
    Interactive confusion matrix heatmap.

    Parameters
    ----------
    cm          : confusion matrix as 2-D list
    class_names : list[str]
    title       : str
    max_classes : int  (clip to avoid overcrowded axes)

    Returns
    -------
    plotly Figure
    """
    cm_arr = np.array(cm)

    # Clip to top-max_classes (highest true count)
    if len(class_names) > max_classes:
        top_idx = np.argsort(cm_arr.sum(axis=1))[::-1][:max_classes]
        cm_arr = cm_arr[np.ix_(top_idx, top_idx)]
        class_names = [class_names[i] for i in top_idx]

    labels = [c.title()[:18] for c in class_names]

    # Normalise row-wise for readability
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sums, where=row_sums != 0)

    fig = go.Figure(go.Heatmap(
        z=cm_norm,
        x=labels,
        y=labels,
        colorscale=[[0, "#FFFFFF"], [0.5, "#81C784"], [1, "#00897B"]],
        text=cm_arr,
        texttemplate="%{text}",
        showscale=True,
        hoverongaps=False,
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{text}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        height=max(500, min(900, len(class_names) * 22)),
        xaxis_title="Predicted",
        yaxis_title="Actual",
        xaxis_tickangle=-45,
        title_font_size=16,
        template=PLOTLY_TEMPLATE,
    )
    return fig


def plot_metrics_comparison_bar(comparison_df: pd.DataFrame) -> go.Figure:
    """
    Grouped bar chart comparing all four model variants across core metrics.

    Parameters
    ----------
    comparison_df : pd.DataFrame  (from evaluate.build_comparison_table)

    Returns
    -------
    plotly Figure
    """
    core_metrics = [
        "Accuracy", "Precision (Macro)", "Recall (Macro)",
        "F1 Score (Macro)", "ROC AUC", "Cohen Kappa", "MCC",
    ]
    subset = comparison_df[comparison_df["Metric"].isin(core_metrics)]

    model_cols = [c for c in comparison_df.columns if c != "Metric"]
    colors = [BRAND_GREEN, BRAND_TEAL, "#FFA726", "#EF5350"]

    fig = go.Figure()
    for col, color in zip(model_cols, colors):
        fig.add_trace(go.Bar(
            name=col,
            x=subset["Metric"],
            y=subset[col],
            marker_color=color,
            text=subset[col].round(4),
            textposition="outside",
        ))

    fig.update_layout(
        barmode="group",
        title="📊 Model Performance Comparison",
        height=500,
        template=PLOTLY_TEMPLATE,
        xaxis_tickangle=-20,
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        title_font_size=18,
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_radar_chart(comparison_df: pd.DataFrame) -> go.Figure:
    """
    Radar chart for a bird's-eye comparison of the four model variants.

    Parameters
    ----------
    comparison_df : pd.DataFrame

    Returns
    -------
    plotly Figure
    """
    radar_metrics = ["Accuracy", "F1 Score (Macro)", "ROC AUC", "Cohen Kappa", "Recall (Macro)", "Precision (Macro)"]
    subset = comparison_df[comparison_df["Metric"].isin(radar_metrics)].set_index("Metric")

    model_cols = [c for c in subset.columns]
    colors = [BRAND_GREEN, BRAND_TEAL, "#FFA726", "#EF5350"]

    fig = go.Figure()
    for col, color in zip(model_cols, colors):
        values = subset[col].reindex(radar_metrics).fillna(0).tolist()
        values += [values[0]]  # close the polygon
        categories = radar_metrics + [radar_metrics[0]]

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill="toself",
            name=col,
            line_color=color,
            opacity=0.6,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="🎯 Radar Chart — Model Comparison",
        height=500,
        template=PLOTLY_TEMPLATE,
        title_font_size=18,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2),
    )
    return fig


def plot_training_history(history: Dict, title: str = "MLP Training History") -> go.Figure:
    """
    Line chart of MLP training / validation accuracy and loss over epochs.

    Parameters
    ----------
    history : dict  (Keras history.history)
    title   : str

    Returns
    -------
    plotly Figure (2×1 subplots)
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("📈 Accuracy", "📉 Loss"),
    )

    epochs = list(range(1, len(history.get("accuracy", [])) + 1))

    # Accuracy
    if "accuracy" in history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history["accuracy"],
            name="Train Acc", line=dict(color=BRAND_GREEN, width=2),
        ), row=1, col=1)
    if "val_accuracy" in history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history["val_accuracy"],
            name="Val Acc", line=dict(color=BRAND_TEAL, dash="dash", width=2),
        ), row=1, col=1)

    # Loss
    if "loss" in history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history["loss"],
            name="Train Loss", line=dict(color="#FFA726", width=2),
        ), row=1, col=2)
    if "val_loss" in history:
        fig.add_trace(go.Scatter(
            x=epochs, y=history["val_loss"],
            name="Val Loss", line=dict(color="#EF5350", dash="dash", width=2),
        ), row=1, col=2)

    fig.update_layout(
        title=title,
        height=400,
        template=PLOTLY_TEMPLATE,
        title_font_size=18,
        legend=dict(orientation="h", y=-0.15),
    )
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="Accuracy", row=1, col=1)
    fig.update_yaxes(title_text="Loss", row=1, col=2)
    return fig


def plot_feature_importance(
    feature_importances: List[float],
    feature_names: List[str],
    top_n: int = 25,
) -> go.Figure:
    """
    Horizontal bar chart of Random Forest feature importances.

    Parameters
    ----------
    feature_importances : list[float]
    feature_names       : list[str]
    top_n               : int

    Returns
    -------
    plotly Figure
    """
    fi = pd.DataFrame({
        "Feature": feature_names,
        "Importance": feature_importances,
    }).sort_values("Importance", ascending=False).head(top_n)
    fi["Feature"] = fi["Feature"].str.title()
    fi = fi.sort_values("Importance", ascending=True)

    fig = px.bar(
        fi, x="Importance", y="Feature",
        orientation="h",
        title=f"🌳 Top {top_n} Feature Importances (Random Forest)",
        color="Importance",
        color_continuous_scale=["#A5D6A7", "#00C851", "#004D40"],
        template=PLOTLY_TEMPLATE,
    )
    fig.update_layout(
        height=700,
        coloraxis_showscale=False,
        title_font_size=18,
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_probability_bar(top_k: List[Dict]) -> go.Figure:
    """
    Horizontal bar chart showing top-k disease predictions with probabilities.

    Parameters
    ----------
    top_k : list of dicts with 'disease_pretty' and 'probability' keys

    Returns
    -------
    plotly Figure
    """
    diseases = [d["disease_pretty"] for d in top_k]
    probs    = [d["probability"] for d in top_k]

    colors_list = [BRAND_GREEN if i == 0 else BRAND_MINT for i in range(len(diseases))]

    fig = go.Figure(go.Bar(
        x=probs,
        y=diseases,
        orientation="h",
        marker_color=colors_list,
        text=[f"{p*100:.1f}%" for p in probs],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Probability: %{x:.2%}<extra></extra>",
    ))
    fig.update_layout(
        title="🎯 Top Disease Predictions",
        xaxis=dict(range=[0, 1], tickformat=".0%", title="Probability"),
        yaxis=dict(title=""),
        height=300,
        template=PLOTLY_TEMPLATE,
        margin=dict(l=10, r=40, t=50, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_model_timing(comparison_df: pd.DataFrame) -> go.Figure:
    """
    Bar chart comparing training and prediction times across models.

    Parameters
    ----------
    comparison_df : pd.DataFrame

    Returns
    -------
    plotly Figure
    """
    timing_metrics = ["Training Time (s)", "Prediction Time (s)"]
    subset = comparison_df[comparison_df["Metric"].isin(timing_metrics)]
    model_cols = [c for c in comparison_df.columns if c != "Metric"]

    fig = go.Figure()
    colors = [BRAND_GREEN, BRAND_TEAL, "#FFA726", "#EF5350"]
    for col, color in zip(model_cols, colors):
        fig.add_trace(go.Bar(
            name=col,
            x=subset["Metric"],
            y=subset[col],
            marker_color=color,
            text=subset[col].round(3),
            textposition="outside",
        ))

    fig.update_layout(
        barmode="group",
        title="⏱️ Training & Prediction Time Comparison",
        height=400,
        template=PLOTLY_TEMPLATE,
        yaxis_title="Time (seconds)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        title_font_size=18,
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_roc_auc_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """
    Gauge-style indicator comparison for ROC AUC scores.

    Parameters
    ----------
    comparison_df : pd.DataFrame

    Returns
    -------
    plotly Figure
    """
    row = comparison_df[comparison_df["Metric"] == "ROC AUC"]
    model_cols = [c for c in comparison_df.columns if c != "Metric"]
    colors = [BRAND_GREEN, BRAND_TEAL, "#FFA726", "#EF5350"]

    fig = make_subplots(
        rows=1, cols=len(model_cols),
        specs=[[{"type": "indicator"}] * len(model_cols)],
    )

    for i, (col, color) in enumerate(zip(model_cols, colors)):
        val = float(row[col].values[0]) if len(row) > 0 else 0.0
        fig.add_trace(go.Indicator(
            mode="gauge+number",
            value=val * 100,
            title={"text": col, "font": {"size": 12}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 50], "color": "#FFCDD2"},
                    {"range": [50, 75], "color": "#FFF9C4"},
                    {"range": [75, 100], "color": "#C8E6C9"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 2},
                    "thickness": 0.75,
                    "value": 90,
                },
            },
            number={"suffix": "%", "font": {"size": 20}},
        ), row=1, col=i + 1)

    fig.update_layout(
        title="📊 ROC AUC Score — All Models",
        height=320,
        template=PLOTLY_TEMPLATE,
        title_font_size=18,
    )
    return fig
