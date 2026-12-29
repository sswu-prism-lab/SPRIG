from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
MODES = ("none", "self", "full")
SEEDS = range(2026, 2031)


def metrics_for_predictions(frame: pd.DataFrame) -> dict[str, float]:
    y = frame["IDH_label"].to_numpy(dtype=int)
    prob = frame["prob_IDH_1"].to_numpy(dtype=float)
    pred = frame["pred"].to_numpy(dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y, prob),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
    }


def main() -> None:
    seed_rows: list[dict[str, float | int | str]] = []
    for mode in MODES:
        for seed in SEEDS:
            path = OUTPUTS / f"gene_topology_{mode}_seed{seed}" / "all_predictions.csv"
            frame = pd.read_csv(path)
            if len(frame) != 59 or frame["subject_id"].nunique() != 59:
                raise ValueError(f"Expected 59 unique out-of-fold subjects: {path}")
            seed_rows.append({"gene_edge_mode": mode, "seed": seed, **metrics_for_predictions(frame)})

    by_seed = pd.DataFrame(seed_rows)
    by_seed.to_csv(OUTPUTS / "gene_topology_ablation_by_seed.csv", index=False)

    summary_rows: list[dict[str, float | str]] = []
    metric_columns = [
        "auc",
        "balanced_accuracy",
        "accuracy",
        "f1",
        "sensitivity",
        "specificity",
    ]
    for mode in MODES:
        subset = by_seed[by_seed["gene_edge_mode"] == mode]
        row: dict[str, float | str] = {"gene_edge_mode": mode}
        for metric in metric_columns:
            row[f"{metric}_mean"] = float(subset[metric].mean())
            row[f"{metric}_std"] = float(subset[metric].std(ddof=1))
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows).sort_values("auc_mean", ascending=False)
    summary.to_csv(OUTPUTS / "gene_topology_ablation_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
