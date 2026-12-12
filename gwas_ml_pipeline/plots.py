"""Figures for the pipeline stages.

Every function builds and returns a matplotlib Figure. Nothing is written to
disk unless a path is passed, so a notebook can show the figure first and
export it once it looks right.
"""

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-Score",
    "roc_auc": "ROC AUC",
}


def _style_axes(ax):
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1)
        ax.spines[side].set_color("black")
    ax.tick_params(direction="out", width=1, colors="black")
    return ax


def save_figure(figure, path, dpi=200):
    """Write a figure to ``path``, creating the folder if needed."""
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"[Plot] Saved {path}")
    return path


def plot_feature_importance(importance, title=None, top_n=20, figsize=(7.5, 6)):
    """Horizontal bar chart of the top-ranked clusters."""
    importance = pd.Series(importance).sort_values(ascending=False).head(top_n)
    ordered = importance.iloc[::-1]

    figure, ax = plt.subplots(figsize=figsize)
    colors = matplotlib.colormaps["Spectral"](np.linspace(0.05, 0.95, len(ordered)))
    ax.barh(ordered.index.astype(str), ordered.to_numpy(), color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xlabel("Relative importance")
    ax.set_ylabel("Features")
    ax.set_title(title or f"{importance.name or 'Model'} feature selection")
    _style_axes(ax)
    figure.tight_layout()
    return figure


def plot_benchmark(results, metrics=("accuracy", "precision", "recall", "f1"), as_percent=True, figsize=(13, 5)):
    """Grouped bar chart of classifier metrics, one group per model."""
    results = pd.DataFrame(results)
    metrics = [m for m in metrics if m in results.columns]
    values = results[metrics]
    if as_percent:
        values = values * 100

    models = list(values.index)
    positions = np.arange(len(models))
    width = 0.8 / len(metrics)

    figure, ax = plt.subplots(figsize=figsize)
    palette = matplotlib.colormaps["twilight_shifted"](np.linspace(0.25, 0.75, len(metrics)))
    for index, metric in enumerate(metrics):
        ax.bar(
            positions + index * width - 0.4 + width / 2,
            values[metric].to_numpy(),
            width=width,
            label=METRIC_LABELS.get(metric, metric),
            color=palette[index],
            edgecolor="black",
            linewidth=1,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([m.replace(" + ", "\n+ ") for m in models], rotation=0)
    ax.set_xlabel("\nClassifiers\n")
    ax.set_ylabel("Metrics (%)" if as_percent else "Metric")
    finite = values.to_numpy()[np.isfinite(values.to_numpy())]
    if as_percent and finite.size:
        ax.set_ylim(max(0, float(finite.min()) - 10), min(100, float(finite.max()) + 5))
    ax.legend(frameon=False, ncol=len(metrics), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    _style_axes(ax)
    figure.tight_layout()
    return figure


def plot_feature_sweep(sweep, metrics=("f1", "accuracy"), figsize=(7.5, 4.5)):
    """Score against the number of top-ranked clusters kept."""
    sweep = pd.DataFrame(sweep)
    figure, ax = plt.subplots(figsize=figsize)
    for metric in metrics:
        if metric in sweep.columns:
            ax.plot(
                sweep.index,
                sweep[metric].to_numpy(),
                marker="o",
                linewidth=1.5,
                label=METRIC_LABELS.get(metric, metric),
            )
    ax.set_xlabel("Number of top-ranked gene clusters")
    ax.set_ylabel("Out-of-fold score")
    ax.set_xticks(list(sweep.index))
    ax.legend(frameon=False)
    _style_axes(ax)
    figure.tight_layout()
    return figure


def plot_shap_group_means(group_means, top_n=15, figsize=(11, 5)):
    """Mean signed SHAP contribution per cluster, grouped by phenotype class."""
    group_means = pd.DataFrame(group_means).head(top_n)
    groups = list(group_means.columns)
    positions = np.arange(len(group_means))
    width = 0.8 / len(groups)

    figure, ax = plt.subplots(figsize=figsize)
    palette = ["#006d77", "#e29578", "#6b705c", "#9a8c98"]
    for index, group in enumerate(groups):
        ax.bar(
            positions + index * width - 0.4 + width / 2,
            group_means[group].to_numpy(),
            width=width,
            label=str(group),
            color=palette[index % len(palette)],
            edgecolor="black",
            linewidth=0.5,
        )

    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(positions)
    ax.set_xticklabels(group_means.index.astype(str), rotation=45, ha="right")
    ax.set_ylabel("Mean SHAP contribution\nto predicted probability")
    ax.set_xlabel("")
    ax.legend(frameon=False)
    _style_axes(ax)
    figure.tight_layout()
    return figure
