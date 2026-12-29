"""Logistic-regression baselines: MRI only, genomic only, and their simple concatenation."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data import Cohort, load_cohort
from ..metrics import best_threshold, classification_metrics
from ..splits import cross_validation
from .common import add_data_arguments, prediction_frame, write_config, write_summary


def balanced_logistic_regression(seed: int) -> Pipeline:
    classifier = LogisticRegression(
        C=1.0, class_weight="balanced", solver="liblinear", max_iter=5000, random_state=seed
    )
    return make_pipeline(StandardScaler(), classifier)


def _cross_validate(
    cohort: Cohort, inputs: dict[str, np.ndarray], seeds: list[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one model per input matrix on the shared splits."""
    rows, predictions = [], []
    y = cohort.labels
    for experiment, x in inputs.items():
        for seed in seeds:
            for split in cross_validation(y, seed):
                model = balanced_logistic_regression(seed).fit(x[split.fit], y[split.fit])
                # This experiment breaks threshold ties by specificity alone.
                validation_probabilities = model.predict_proba(x[split.validation])[:, 1]
                threshold = best_threshold(y[split.validation], validation_probabilities, ("specificity",))
                probabilities = model.predict_proba(x[split.test])[:, 1]
                metrics = classification_metrics(y[split.test], probabilities, threshold)
                rows.append({"experiment": experiment, "seed": seed, "fold": split.fold, **metrics})
                predictions.append(prediction_frame(cohort, split, experiment, probabilities, threshold))
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_data_arguments(parser)


def run(args: argparse.Namespace) -> None:
    """MRI-only, genomic-only, and concatenated features in logistic regression with C = 1."""
    args.output.mkdir(parents=True, exist_ok=True)
    cohort = load_cohort(args.manifest, args.mri_features)
    write_config(args.output, args, cohort)
    inputs = {
        "mri_only_lr": cohort.mri_flat,
        "genomic_only_lr": cohort.genomic,
        "simple_concat_lr": np.concatenate([cohort.mri_flat, cohort.genomic], axis=1),
    }
    fold_metrics, predictions = _cross_validate(cohort, inputs, args.seeds)
    fold_metrics.to_csv(args.output / "fold_metrics.csv", index=False)
    predictions.to_csv(args.output / "predictions.csv", index=False)
    write_summary(args.output, fold_metrics)
