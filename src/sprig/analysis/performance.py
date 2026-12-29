"""Performance of every model of a run, and paired bootstrap comparisons between models.

Patients are the unit of all intervals: the predictions of a patient are first averaged over the
cross-validation seeds, and the bootstrap then resamples patients within the two IDH classes. It
reflects the uncertainty from the patients, but not from training on other patients.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ..metrics import METRICS, classification_metrics

REPLICATES = 20_000
SEED = 2026
REFERENCE = "sprig_top5"
FURTHER_PAIRS = (
    ("simple_concat_lr", "mri_only_lr"),
    ("simple_concat_lr", "genomic_only_lr"),
    ("sprig_all", "sprig_no_messages"),
    ("sprig_top5_warm_start", "sprig_no_messages"),
    ("sprig_top40", "sprig_random40"),
    ("sprig_top40", "sprig_all_cut40"),
    ("sprig_top40", "sprig_top40_warm_start"),
    ("sprig_top40", "sprig_all"),
    ("sprig_top40", "simple_concat_lr"),
)


def load_predictions(run_root: Path) -> dict[str, pd.DataFrame]:
    """Predictions of all experiments below ``run_root``. Each must cover the same patients, folds, and labels."""
    paths = sorted(run_root.rglob("predictions.csv"))
    if not paths:
        raise FileNotFoundError(f"No predictions.csv below {run_root}")
    table = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    models = {}
    for experiment, rows in table.groupby("experiment", sort=False):
        rows = rows.set_index(["seed", "subject_id"]).sort_index()
        if not rows.index.is_unique:
            raise ValueError(f"{experiment} occurs more than once below {run_root}")
        models[experiment] = rows
    first, *others = models.items()
    for experiment, rows in others:
        shared = ["fold", "IDH_label"]
        if not rows[shared].equals(first[1][shared]):
            raise ValueError(f"{experiment} and {first[0]} have different patients, folds, or labels")
    return models


def _mean_over_seeds(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.groupby("subject_id").agg(label=("IDH_label", "first"), probability=("prob_IDH_1", "mean"))


def performance(models: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per model. Means and SDs are over the seeds, after averaging the folds of each seed."""
    table = []
    for experiment, rows in models.items():
        folds = pd.DataFrame(
            {"seed": seed, **_fold_metrics(fold)} for (seed, _), fold in rows.reset_index().groupby(["seed", "fold"])
        )
        seeds = folds.groupby("seed")[list(METRICS)].mean()
        pooled = rows.groupby("seed")[["IDH_label", "prob_IDH_1"]].apply(
            lambda seed: roc_auc_score(seed["IDH_label"], seed["prob_IDH_1"])
        )
        patients = _mean_over_seeds(rows)
        table.append(
            {
                "model": experiment,
                **{f"{name}_mean": seeds[name].mean() for name in METRICS},
                **{f"{name}_sd": seeds[name].std() for name in METRICS},
                "auc_min": seeds["auc"].min(),
                "auc_max": seeds["auc"].max(),
                "pooled_auc_mean": pooled.mean(),
                "pooled_auc_sd": pooled.std(),
                "ensemble_auc": roc_auc_score(patients["label"], patients["probability"]),
                "ap_wildtype": average_precision_score(1 - patients["label"], 1 - patients["probability"]),
                "brier": brier_score_loss(patients["label"], patients["probability"]),
            }
        )
    return pd.DataFrame(table).set_index("model")


def _fold_metrics(fold: pd.DataFrame) -> dict[str, float]:
    # The saved classes already use the threshold of the fold.
    classes = classification_metrics(fold["IDH_label"], fold["pred"].astype(float), 0.5)
    return {**classes, "auc": roc_auc_score(fold["IDH_label"], fold["prob_IDH_1"])}


def bootstrap_auc(models: dict[str, pd.DataFrame], replicates: int = REPLICATES, seed: int = SEED) -> pd.DataFrame:
    """AUC of the seed-averaged predictions in every replicate. All models share the resampled patients."""
    patients = {experiment: _mean_over_seeds(rows) for experiment, rows in models.items()}
    labels = next(iter(patients.values()))["label"].to_numpy()
    mutant, wildtype = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    rng = np.random.default_rng(seed)
    mutant_counts, wildtype_counts = (
        _occurrences(rng.choice(size, (replicates, size)), size) for size in (len(mutant), len(wildtype))
    )
    result = {}
    for experiment, rows in patients.items():
        p = rows["probability"].to_numpy()
        difference = p[mutant][:, None] - p[wildtype][None]
        wins = (difference > 0) + 0.5 * (difference == 0)
        total = np.einsum("bi,ij,bj->b", mutant_counts, wins, wildtype_counts, optimize=True)
        result[experiment] = total / wins.size
    return pd.DataFrame(result)


def _occurrences(samples: np.ndarray, size: int) -> np.ndarray:
    """How often each of ``size`` patients occurs in each row of ``samples``."""
    return (samples[..., None] == np.arange(size)).sum(axis=1)


def differences(table: pd.DataFrame, replicates: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Ensemble AUC of ``a`` minus that of ``b`` with 95% percentile intervals."""
    rows = []
    for a, b in pairs:
        low, high = np.percentile(replicates[a] - replicates[b], [2.5, 97.5])
        difference = table["ensemble_auc"][a] - table["ensemble_auc"][b]
        rows.append({"a": a, "b": b, "difference": difference, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-root", type=Path, required=True, help="directory with the outputs of the models")
    parser.add_argument("--output", type=Path, help="default: RUN_ROOT/performance")
    parser.add_argument("--reference", default=REFERENCE, help="experiment that is compared with all others")
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--seed", type=int, default=SEED)


def run(args: argparse.Namespace) -> None:
    """Performance table and paired differences in AUC of all models below RUN_ROOT."""
    models = load_predictions(args.run_root)
    if args.reference not in models:
        raise ValueError(f"No predictions of {args.reference}; found {', '.join(models)}")
    table = performance(models)
    replicates = bootstrap_auc(models, args.replicates, args.seed)
    table["ensemble_auc_low"], table["ensemble_auc_high"] = np.percentile(replicates[table.index], [2.5, 97.5], axis=0)
    pairs = [(args.reference, other) for other in models if other != args.reference]
    pairs += [pair for pair in FURTHER_PAIRS if set(pair) <= set(models)]
    comparison = differences(table, replicates, pairs)

    output = args.output or args.run_root / "performance"
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "performance.csv")
    comparison.to_csv(output / "differences.csv", index=False)
    shown = ["auc_mean", "auc_sd", "ensemble_auc", "ensemble_auc_low", "ensemble_auc_high"]
    print(table[shown].sort_values("auc_mean", ascending=False).round(3).to_string())
    print(comparison.round(3).to_string(index=False))
