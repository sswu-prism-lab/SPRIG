import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sprig.experiments.neural import _loaders
from sprig.models import TopKSprig
from sprig.splits import cross_validation
from sprig.training import TrainingConfig, WarmStart, class_weights, fit, predict, set_seed, validation_loss


def test_warm_start_shrinks_the_support_from_all_genes_to_k():
    sizes = [WarmStart(5).k_at(epoch, 100, 116) for epoch in range(1, 101)]
    assert set(sizes[:20]) == {None} and set(sizes[59:]) == {5}
    assert sizes[20] < 116
    assert all(a >= b for a, b in zip(sizes[20:], sizes[21:]))
    assert sizes[39] == round((116 * 5) ** 0.5)  # halfway on a geometric scale


def test_validation_loss_is_the_training_loss():
    logits, labels = torch.randn(30, 2), torch.randint(0, 2, (30,))
    weights = class_weights(labels.numpy(), "cpu")
    value = validation_loss(labels.numpy(), logits.softmax(-1)[:, 1].numpy(), weights)
    assert value == pytest.approx(F.cross_entropy(logits, labels, weight=weights).item(), rel=1e-5)


@pytest.mark.parametrize("criterion", ["balanced-accuracy", "loss"])
@pytest.mark.parametrize("warm_start", [None, WarmStart(3)])
def test_best_epoch_is_restored(cohort, criterion, warm_start):
    set_seed(0)
    split = next(cross_validation(cohort.labels, 0))
    train, validation, _ = _loaders(cohort, split, 8, None)
    model = TopKSprig(len(cohort.genes), k=3, mri_dim=cohort.mri.shape[-1])
    weights = class_weights(cohort.labels[split.fit], "cpu")
    config = TrainingConfig(epochs=10, patience=3, criterion=criterion)
    result = fit(model, train, validation, weights, config, "cpu", warm_start=warm_start)
    column, sign = ("val_loss", -1) if criterion == "loss" else ("val_balanced_accuracy", 1)
    scores = {row["epoch"]: sign * row[column] for row in result.history if column in row}
    assert model.k == 3
    assert min(scores) == (6 if warm_start else 1)
    assert result.best_epoch == max(scores, key=scores.get)  # the earliest epoch, if several are equal
    labels, probabilities, _ = predict(model, validation, "cpu")
    if criterion == "loss":
        assert -validation_loss(labels, probabilities, weights) == pytest.approx(result.best_validation_score)
    assert np.isfinite(probabilities).all()
