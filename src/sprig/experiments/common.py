"""Command-line options and output helpers shared by the experiments."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from ..data import Cohort
from ..metrics import summarize_over_seeds
from ..splits import DEFAULT_SEEDS, Split

DEFAULT_MANIFEST = Path("outputs/manifests/target_59_idh_hgt.csv")
DEFAULT_FEATURES = Path("outputs/medicalnet_region_512_features/medicalnet_region_512_features.npy")


def comma_separated(item_type: Callable) -> Callable[[str], list]:
    """argparse type for lists such as ``2026,2027``."""

    def parse(text: str) -> list:
        return [item_type(item.strip()) for item in text.split(",") if item.strip()]

    parse.__name__ = f"comma-separated {item_type.__name__} list"
    return parse


def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="cohort CSV, one row per patient")
    parser.add_argument("--mri-features", type=Path, default=DEFAULT_FEATURES, help=".npy array (patients, 3, D)")
    parser.add_argument("--output", type=Path, required=True, help="output directory")
    parser.add_argument("--seeds", type=comma_separated(int), default=list(DEFAULT_SEEDS))


def prediction_frame(cohort: Cohort, split: Split, experiment: str, probabilities, threshold: float) -> pd.DataFrame:
    """Out-of-fold predictions of one fold, in the format that the analysis commands read."""
    return pd.DataFrame(
        {
            "experiment": experiment,
            "seed": split.seed,
            "fold": split.fold,
            "subject_id": cohort.subject_ids[split.test],
            "IDH_label": cohort.labels[split.test],
            "prob_IDH_1": probabilities.astype(float),
            "pred": (probabilities >= probabilities.dtype.type(threshold)).astype(int),
            "threshold": threshold,
        }
    )


def write_config(output: Path, args: argparse.Namespace, cohort: Cohort, **extra) -> None:
    options = {name: value for name, value in vars(args).items() if not callable(value)}
    config = {
        **options,
        "num_genes": len(cohort.genes),
        "genes": cohort.genes,
        "mri_feature_shape": list(cohort.mri.shape),
        **extra,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")


def write_summary(output: Path, fold_metrics: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_over_seeds(fold_metrics)
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)
    return summary
