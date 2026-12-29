"""Classification metrics, threshold selection, and seed-level summaries."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

METRICS = ("auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1")
THRESHOLDS = np.linspace(0.05, 0.95, 91)


def predict_labels(probabilities: np.ndarray, threshold) -> np.ndarray:
    """Compare in the precision of the probabilities, so that saved and in-memory predictions agree."""
    return probabilities >= np.asarray(threshold, dtype=probabilities.dtype)


def _threshold_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics along the last axis of ``predictions``; leading axes are independent (e.g. thresholds)."""
    positive = labels == 1
    tp = (predictions & positive).sum(axis=-1)
    fp = (predictions & ~positive).sum(axis=-1)
    fn = positive.sum() - tp
    tn = (~positive).sum() - fp
    sensitivity = tp / np.maximum(tp + fn, 1)
    specificity = tn / np.maximum(tn + fp, 1)
    return {
        "accuracy": (tp + tn) / len(labels),
        "balanced_accuracy": (specificity + sensitivity) / 2,
        "f1": 2 * tp / np.maximum(2 * tp + fp + fn, 1),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def classification_metrics(labels, probabilities, threshold: float = 0.5) -> dict[str, float | int]:
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    values = _threshold_metrics(labels, predict_labels(probabilities, threshold))
    counts = {"tn", "fp", "fn", "tp"}
    return {
        "auc": float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else math.nan,
        **{name: int(value) if name in counts else float(value) for name, value in values.items()},
        "threshold": float(threshold),
    }


def best_threshold(labels, probabilities, tie_breakers: tuple[str, ...] = ("f1", "specificity")) -> float:
    """Threshold with the highest balanced accuracy. Ties go to ``tie_breakers``, then to the lowest threshold."""
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    values = _threshold_metrics(labels, predict_labels(probabilities[None, :], THRESHOLDS[:, None]))
    keys = list(zip(*(values[name].tolist() for name in ("balanced_accuracy", *tie_breakers))))
    return float(THRESHOLDS[max(range(len(keys)), key=keys.__getitem__)])


def summarize_over_seeds(fold_metrics: pd.DataFrame, by: str = "experiment") -> pd.DataFrame:
    """Average the folds of every seed, then report mean and SD over the seeds. One row per experiment."""
    metrics = list(METRICS)
    seeds = fold_metrics.groupby([by, "seed"], as_index=False, sort=False)[metrics].mean()
    grouped = seeds.groupby(by, sort=False)[metrics]
    summary = pd.concat([grouped.mean().add_suffix("_mean"), grouped.std().add_suffix("_std")], axis=1)
    return summary[[f"{m}_{s}" for m in metrics for s in ("mean", "std")]].reset_index()
