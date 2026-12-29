"""Region-by-gene heatmaps."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from ..data import REGIONS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEAL, CREAM, CORAL = "#299D8F", "#FAF3E3", "#E66D50"
SEQUENTIAL = LinearSegmentedColormap.from_list("sprig_sequential", [CREAM, CORAL])
DIVERGING = LinearSegmentedColormap.from_list("sprig_diverging", [TEAL, CREAM, CORAL])


def save_region_gene_heatmaps(table: pd.DataFrame, path: Path, label: str, max_genes: int = 30) -> None:
    """One panel per experiment. ``table`` is indexed by (experiment, region) and has one column per gene.

    Each panel shows the genes with the highest mean over the regions of that experiment.
    """
    experiments = table.index.get_level_values("experiment").unique()
    width = 2.5 + 0.32 * min(max_genes, table.shape[1])
    fig, axes = plt.subplots(len(experiments), 1, figsize=(width, 2.2 * len(experiments)), squeeze=False)
    for ax, experiment in zip(axes[:, 0], experiments):
        panel = table.loc[experiment].reindex(list(REGIONS))
        panel = panel[panel.mean().sort_values(ascending=False).index[:max_genes]]
        image = _draw(ax, panel, SEQUENTIAL)
        ax.set_title(experiment, fontsize=9, loc="left")
        fig.colorbar(image, ax=ax, fraction=0.02, pad=0.01).set_label(label, fontsize=6)
    _save(fig, path)


def save_difference_heatmap(differences: pd.DataFrame, path: Path, title: str, label: str) -> None:
    """``differences`` has one row per region and one column per gene. The color scale is centered on zero."""
    limit = max(float(np.nanmax(np.abs(differences.to_numpy()))), 1e-6)
    fig, ax = plt.subplots(figsize=(2.5 + 0.2 * differences.shape[1], 3))
    image = _draw(ax, differences.reindex(list(REGIONS)), DIVERGING, vmin=-limit, vmax=limit)
    ax.set_title(title, fontsize=9, loc="left")
    fig.colorbar(image, ax=ax, fraction=0.02, pad=0.01).set_label(label, fontsize=6)
    _save(fig, path)


def _draw(ax, panel: pd.DataFrame, cmap, **limits):
    image = ax.imshow(panel.to_numpy(dtype=float), aspect="auto", cmap=cmap, **limits)
    ax.set_yticks(range(len(panel.index)), labels=panel.index, fontsize=7)
    ax.set_xticks(range(len(panel.columns)), labels=panel.columns, rotation=90, fontsize=6)
    return image


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
