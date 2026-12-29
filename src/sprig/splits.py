"""Repeated stratified cross-validation shared by every model."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedKFold

DEFAULT_SEEDS = (2026, 2027, 2028, 2029, 2030)
OUTER_FOLDS = 5
INNER_FOLDS = 4


@dataclass(frozen=True)
class Split:
    seed: int
    fold: int  # 1-based
    fit: np.ndarray  # parameters and standardization
    validation: np.ndarray  # early stopping and decision threshold
    test: np.ndarray


def cross_validation(labels: np.ndarray, seed: int) -> Iterator[Split]:
    """Yield the five outer folds of a seed. One inner fold of each outer training set is the validation set."""
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(outer.split(np.zeros(len(labels)), labels), start=1):
        inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed + fold)
        fit, validation = next(inner.split(np.zeros(len(train)), labels[train]))
        yield Split(seed, fold, train[fit], train[validation], test)
