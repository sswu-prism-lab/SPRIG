"""Build the locked, common-metric comparison table for the full experiment.

Every training program writes OOF probabilities.  This script deliberately
ignores their precomputed summaries and recalculates all metrics through one
code path after verifying that subject/label/seed/fold assignments match.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score


MODEL_SOURCES = (
    ("Simple Concat", "simple_concat/predictions.csv", "concat_raw_lr"),
    ("B3 HGT", "b3_hgt/predictions.csv", None),
    ("B4 HGT", "b4_hgt/predictions.csv", None),
    ("Anchor", "anchor/predictions.csv", None),
    ("Hybrid A", "hybrid_ab/predictions.csv", "hybrid_A"),
    ("Hybrid B", "hybrid_ab/predictions.csv", "hybrid_B"),
    ("Hybrid C All", "hybrid_c_topk/predictions.csv", "hybrid_C_base_all"),
    ("Hybrid C Top40", "hybrid_c_topk/predictions.csv", "hybrid_C_region_top40"),
    ("Adaptive Sigmoid", "adaptive_sigmoid/predictions.csv", "hybrid_C_adaptive_lambda_0p01"),
    ("Softmax", "sparse_attention/predictions.csv", "hybrid_C_sparse_softmax"),
    ("Entmax-1.5", "sparse_attention/predictions.csv", "hybrid_C_sparse_entmax15"),
    ("Sparsemax", "sparse_attention/predictions.csv", "hybrid_C_sparse_sparsemax"),
)

KEYS = ["subject_id", "IDH_label", "seed", "fold"]
METRICS = ["auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1"]


def select_predictions(run_root: Path, relative_path: str, experiment: str | None) -> pd.DataFrame:
    path = run_root / relative_path
    frame = pd.read_csv(path)
    if experiment is not None:
        if "experiment" not in frame:
            raise ValueError(f"{path} has no experiment column")
        frame = frame.loc[frame["experiment"] == experiment].copy()
    if frame.empty:
        raise ValueError(f"No predictions selected from {path} for {experiment}")
    missing = set(KEYS + ["prob_IDH_1"]) - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"Duplicate OOF rows in {path} for {experiment}")
    return frame


def metrics_for_fold(group: pd.DataFrame) -> dict[str, float]:
    y = group["IDH_label"].to_numpy(dtype=int)
    prob = group["prob_IDH_1"].to_numpy(dtype=float)
    if "threshold" in group and group["threshold"].notna().any():
        thresholds = group["threshold"].dropna().unique()
        if len(thresholds) != 1:
            raise ValueError("A seed/fold contains more than one decision threshold")
        threshold = float(thresholds[0])
    else:
        threshold = 0.5
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y, prob)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "threshold": threshold,
        "subjects": int(len(group)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()

    selected: dict[str, pd.DataFrame] = {}
    audit_rows: list[dict[str, object]] = []
    reference_keys: pd.DataFrame | None = None
    for model, relative_path, experiment in MODEL_SOURCES:
        frame = select_predictions(run_root, relative_path, experiment)
        keys = frame[KEYS].sort_values(KEYS).reset_index(drop=True)
        if reference_keys is None:
            reference_keys = keys
            split_match = True
        else:
            split_match = keys.equals(reference_keys)
        seeds = sorted(frame["seed"].astype(int).unique().tolist())
        folds = sorted(frame["fold"].astype(int).unique().tolist())
        complete = len(frame) == 59 * 5 and seeds == [2026, 2027, 2028, 2029, 2030] and folds == [1, 2, 3, 4, 5]
        audit_rows.append(
            {
                "model": model,
                "rows": len(frame),
                "subjects": frame["subject_id"].nunique(),
                "seeds": ",".join(map(str, seeds)),
                "folds": ",".join(map(str, folds)),
                "complete": complete,
                "split_matches_reference": split_match,
            }
        )
        selected[model] = frame

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(run_root / "protocol_audit.csv", index=False)
    if not audit["complete"].all() or not audit["split_matches_reference"].all():
        raise RuntimeError(f"Protocol audit failed; inspect {run_root / 'protocol_audit.csv'}")

    fold_rows: list[dict[str, object]] = []
    for model, frame in selected.items():
        for (seed, fold), group in frame.groupby(["seed", "fold"], sort=True):
            fold_rows.append({"model": model, "seed": int(seed), "fold": int(fold), **metrics_for_fold(group)})
    fold_metrics = pd.DataFrame(fold_rows)
    fold_metrics.to_csv(run_root / "common_fold_metrics.csv", index=False)

    seed_metrics = fold_metrics.groupby(["model", "seed"], as_index=False)[METRICS].mean()
    seed_metrics.to_csv(run_root / "common_seed_metrics.csv", index=False)
    summary_rows: list[dict[str, object]] = []
    for model, group in seed_metrics.groupby("model", sort=False):
        row: dict[str, object] = {"model": model}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    order = {name: index for index, (name, _, _) in enumerate(MODEL_SOURCES)}
    summary["_order"] = summary["model"].map(order)
    summary = summary.sort_values("_order").drop(columns="_order")
    summary.to_csv(run_root / "model_comparison.csv", index=False)

    protocol = {
        "subjects": 59,
        "outer_folds": 5,
        "inner_validation_folds": 4,
        "seeds": [2026, 2027, 2028, 2029, 2030],
        "epochs": 100,
        "early_stopping_patience": 15,
        "metric_source": "Recomputed from OOF probabilities by summarize_full_experiment.py",
        "adaptive_sigmoid_primary_lambda": 0.01,
        "models": [name for name, _, _ in MODEL_SOURCES],
    }
    (run_root / "locked_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
