"""Training of one neural model on one fold.

Reproducibility: the global PyTorch generator is seeded once per seed and then shared by the five
folds. It is advanced by weight initialization, dropout, and every pass over a ``DataLoader``,
including passes that do not shuffle. Adding or removing a pass changes the following folds.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .metrics import best_threshold, classification_metrics

# Validation criteria for the checkpoint and for early stopping. The decision threshold always
# maximizes the validation balanced accuracy.
CRITERIA = ("balanced-accuracy", "loss")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    patience: int = 15
    batch_size: int = 8
    lr: float = 5e-4
    weight_decay: float = 1e-2
    grad_clip: float = 2.0
    criterion: str = CRITERIA[0]


@dataclass(frozen=True)
class WarmStart:
    """Dense attention at first; then k shrinks geometrically to its final value.

    ``dense_until`` and ``final_from`` are fractions of the training epochs. Checkpoints come only from
    the epochs with the final k.
    """

    k: int
    dense_until: float = 0.2
    final_from: float = 0.6

    def k_at(self, epoch: int, epochs: int, num_genes: int) -> int | None:
        progress = (epoch / epochs - self.dense_until) / (self.final_from - self.dense_until)
        if progress <= 0:
            return None
        if progress >= 1:
            return self.k
        return max(self.k, round(num_genes * (self.k / num_genes) ** progress))


@dataclass
class FitResult:
    history: list[dict]
    best_epoch: int
    best_validation_score: float  # balanced accuracy, or the negative loss
    threshold: float


# (model, inputs, labels, class weights) -> loss and the components to log
LossFunction = Callable[[nn.Module, tuple, torch.Tensor, torch.Tensor], tuple[torch.Tensor, dict[str, torch.Tensor]]]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def unpack(batch, device) -> tuple[tuple, torch.Tensor, list[str]]:
    """Model inputs, labels, and subject IDs of a tensor batch (dict) or a PyG graph batch."""
    if isinstance(batch, dict):
        return (batch["mri"].to(device), batch["gene"].to(device)), batch["label"].to(device), list(batch["subject_id"])
    batch = batch.to(device)
    return (batch,), batch.y, [str(subject) for subject in batch.subject_id]


def class_weights(labels: np.ndarray, device) -> torch.Tensor:
    """Inverse class frequencies, scaled to a mean of 1."""
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    return torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)


def weighted_cross_entropy(model, inputs, labels, weights):
    return F.cross_entropy(model(*inputs), labels, weight=weights), {}


def validation_loss(labels: np.ndarray, probabilities: np.ndarray, weights: torch.Tensor) -> float:
    """Class-weighted cross-entropy, as in training."""
    probabilities = np.clip(probabilities.astype(float), 1e-7, 1 - 1e-7)
    patient_weights = weights.cpu().numpy()[labels]
    log_likelihood = np.where(labels == 1, np.log(probabilities), np.log(1 - probabilities))
    return float(-(patient_weights * log_likelihood).sum() / patient_weights.sum())


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Labels, probabilities of the mutant class, and subject IDs."""
    model.eval()
    labels, probabilities, subjects = [], [], []
    for batch in loader:
        inputs, batch_labels, batch_subjects = unpack(batch, device)
        probabilities.append(model(*inputs).softmax(dim=-1)[:, 1].cpu().numpy())
        labels.append(batch_labels.cpu().numpy())
        subjects.extend(batch_subjects)
    return np.concatenate(labels), np.concatenate(probabilities), subjects


def enable_dropout_only(model: nn.Module) -> None:
    """Keep normalization layers in eval mode while enabling dropout layers for MC sampling."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


@torch.no_grad()
def predict_mc(
    model: nn.Module,
    loader,
    device,
    passes: int = 30,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Monte Carlo dropout inference without advancing the global PyTorch RNG stream.

    Returns ``(labels, prob_mean, prob_var, prob_entropy, subjects)`` over ``passes`` stochastic
    forward passes with dropout enabled.
    """
    if passes < 1:
        raise ValueError(f"passes must be at least 1, got {passes}")
    devices = [device.index] if isinstance(device, torch.device) and device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        enable_dropout_only(model)
        labels, means, variances, entropies, subjects = [], [], [], [], []
        for batch in loader:
            inputs, batch_labels, batch_subjects = unpack(batch, device)
            samples = np.stack(
                [model(*inputs).softmax(dim=-1)[:, 1].cpu().numpy() for _ in range(passes)],
                axis=0,
            )
            mean = samples.mean(axis=0)
            var = np.maximum((samples**2).mean(axis=0) - mean**2, 0.0)
            clipped = np.clip(mean, 1e-7, 1.0 - 1e-7)
            entropy = -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))
            labels.append(batch_labels.cpu().numpy())
            means.append(mean)
            variances.append(var)
            entropies.append(entropy)
            subjects.extend(batch_subjects)
    model.eval()
    return (
        np.concatenate(labels),
        np.concatenate(means),
        np.concatenate(variances),
        np.concatenate(entropies),
        subjects,
    )


def fit(
    model: nn.Module,
    train_loader,
    validation_loader,
    weights: torch.Tensor,
    config: TrainingConfig,
    device,
    loss_function: LossFunction = weighted_cross_entropy,
    warm_start: WarmStart | None = None,
) -> FitResult:
    """Train with early stopping on the validation criterion and restore the best epoch."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    best_state, best_epoch, best_score, threshold = None, 0, -math.inf, 0.5
    patience_left = config.patience
    history = []
    for epoch in range(1, config.epochs + 1):
        if warm_start is not None:
            model.k = warm_start.k_at(epoch, config.epochs, model.num_genes)
        row = {"epoch": epoch}
        history.append(row)
        row |= _train_epoch(model, train_loader, weights, optimizer, config.grad_clip, device, loss_function)
        if warm_start is not None and epoch < warm_start.final_from * config.epochs:
            continue

        labels, probabilities, _ = predict(model, validation_loader, device)
        epoch_threshold = best_threshold(labels, probabilities)
        validation = classification_metrics(labels, probabilities, epoch_threshold)
        loss = validation_loss(labels, probabilities, weights)
        row |= {
            "val_balanced_accuracy": validation["balanced_accuracy"],
            "val_loss": loss,
            "val_auc": validation["auc"],
            "threshold": epoch_threshold,
        }
        score = -loss if config.criterion == "loss" else validation["balanced_accuracy"]
        if score > best_score:
            best_epoch, best_score, threshold = epoch, score, epoch_threshold
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            patience_left = config.patience
        else:
            patience_left -= 1
        if patience_left <= 0:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return FitResult(history, best_epoch, best_score, threshold)


def _train_epoch(model, loader, weights, optimizer, grad_clip, device, loss_function) -> dict[str, float]:
    model.train()
    totals: dict[str, float] = {}
    patients = 0
    for batch in loader:
        inputs, labels, _ = unpack(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss, components = loss_function(model, inputs, labels, weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        for name, value in {"train_loss": loss, **components}.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach()) * labels.numel()
        patients += labels.numel()
    return {name: total / patients for name, total in totals.items()}
