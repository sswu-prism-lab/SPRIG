import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk

from sprig.metrics import METRICS, best_threshold, classification_metrics, summarize_over_seeds


@pytest.fixture
def predictions():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 200)
    return labels, np.clip(0.3 * labels + rng.random(200) * 0.7, 0, 1)


def test_metrics_agree_with_scikit_learn(predictions):
    labels, probabilities = predictions
    result = classification_metrics(labels, probabilities, 0.4)
    predicted = probabilities >= 0.4
    assert result["auc"] == pytest.approx(sk.roc_auc_score(labels, probabilities))
    assert result["accuracy"] == pytest.approx(sk.accuracy_score(labels, predicted))
    assert result["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(labels, predicted))
    assert result["f1"] == pytest.approx(sk.f1_score(labels, predicted))
    assert result["sensitivity"] == pytest.approx(sk.recall_score(labels, predicted))
    assert result["specificity"] == pytest.approx(sk.recall_score(labels, predicted, pos_label=0))


def test_best_threshold_maximizes_balanced_accuracy(predictions):
    labels, probabilities = predictions
    chosen = classification_metrics(labels, probabilities, best_threshold(labels, probabilities))
    for threshold in np.linspace(0.05, 0.95, 91):
        other = classification_metrics(labels, probabilities, threshold)
        assert chosen["balanced_accuracy"] >= other["balanced_accuracy"]


def test_summary_averages_folds_before_the_standard_deviation():
    rows = [
        {"experiment": "a", "seed": seed, "fold": fold, **dict.fromkeys(METRICS, value)}
        for seed, values in ((1, (0.0, 1.0)), (2, (0.6, 0.8)))
        for fold, value in enumerate(values, start=1)
    ]
    summary = summarize_over_seeds(pd.DataFrame(rows)).iloc[0]
    assert summary["auc_mean"] == pytest.approx(0.6)
    assert summary["auc_std"] == pytest.approx(np.std([0.5, 0.7], ddof=1))
