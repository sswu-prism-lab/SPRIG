"""Synthetic patients with known region-gene interactions.

Both settings have three regions. Every region of a patient is in a hidden image state that is
visible in its MRI features. The state decides which genes influence the label through that region.

``GeneralSetting`` (Appendix A)  two states per region with separate gene sets, plus an additive
                                 signal; ``rho`` is the share of the interaction signal
``MatchedSetting`` (Section 4)   six states shared by all regions, one relevant gene per state, and
                                 no additive signal; this is the structure that SPRIG assumes
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REGIONS = 3
SIGNAL = 3.0  # scale of the logit


@dataclass
class Patients:
    mri: np.ndarray  # (N, R, P)
    genes: np.ndarray  # (N, G), binary before standardization
    labels: np.ndarray  # (N,)
    logit: np.ndarray  # (N,), true logit
    truth: np.ndarray  # (N, R, G), genes that matter for each region of each patient

    def subset(self, index) -> Patients:
        return Patients(*(getattr(self, name)[index] for name in self.__dataclass_fields__))


@dataclass(frozen=True)
class GeneralSetting:
    genes: int = 40
    mri_dim: int = 8
    genes_per_state: int = 2
    additive_genes: int = 8
    state_separation: float = 2.0
    rho: float = 1.0

    def draw_task(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Ground truth of one repetition: relevant genes, image directions, and mutation frequencies."""
        order = rng.permutation(self.genes)
        direction = rng.standard_normal((REGIONS, self.mri_dim))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        interacting = REGIONS * 2 * self.genes_per_state
        return {
            "active": order[:interacting].reshape(REGIONS, 2, self.genes_per_state),
            "additive": order[interacting : interacting + self.additive_genes],
            "direction": direction,
            "frequency": rng.uniform(0.1, 0.5, self.genes),
        }

    def draw_patients(self, task: dict, n: int, rng: np.random.Generator) -> Patients:
        state = rng.integers(0, 2, (n, REGIONS))
        sign = 2 * state - 1
        mri = self.state_separation * sign[..., None] * task["direction"][None]
        mri = mri + rng.standard_normal((n, REGIONS, self.mri_dim))
        genes, z = _draw_mutations(task["frequency"], n, rng)
        relevant = task["active"][np.arange(REGIONS)[None], state]
        interaction = _sum_over_relevant(z, relevant)
        additive = z[:, task["additive"]].sum(1) / np.sqrt(self.additive_genes) + sign.sum(1) / np.sqrt(REGIONS)
        logit = SIGNAL * (np.sqrt(1 - self.rho) * additive / np.sqrt(2) + np.sqrt(self.rho) * interaction)
        return Patients(mri, genes, _draw_labels(logit, rng), logit, _truth(relevant, self.genes))


@dataclass(frozen=True)
class MatchedSetting:
    genes: int = 106
    mri_dim: int = 16
    genes_per_state: int = 1
    states: int = 6
    state_separation: float = 4.0
    rho: float = 1.0  # the signal consists only of interactions

    def draw_task(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        relevant = rng.permutation(self.genes)[: self.states * self.genes_per_state]
        orthonormal = np.linalg.qr(rng.standard_normal((self.mri_dim, self.mri_dim)))[0]
        return {
            "active": relevant.reshape(self.states, self.genes_per_state),
            "codes": orthonormal[: self.states],
            "frequency": rng.uniform(0.1, 0.5, self.genes),
        }

    def draw_patients(self, task: dict, n: int, rng: np.random.Generator) -> Patients:
        state = rng.integers(0, self.states, (n, REGIONS))
        mri = self.state_separation * task["codes"][state] + rng.standard_normal((n, REGIONS, self.mri_dim))
        genes, z = _draw_mutations(task["frequency"], n, rng)
        relevant = task["active"][state]
        logit = SIGNAL * _sum_over_relevant(z, relevant)
        return Patients(mri, genes, _draw_labels(logit, rng), logit, _truth(relevant, self.genes))


def _draw_mutations(frequency: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Binary mutations and their values standardized with the true frequency."""
    genes = (rng.random((n, len(frequency))) < frequency).astype(float)
    return genes, (genes - frequency) / np.sqrt(frequency * (1 - frequency))


def _sum_over_relevant(z: np.ndarray, relevant: np.ndarray) -> np.ndarray:
    """Sum of the relevant genes over all regions, scaled to unit variance."""
    values = np.take_along_axis(z[:, None].repeat(REGIONS, 1), relevant, 2)
    return values.sum((1, 2)) / np.sqrt(REGIONS * relevant.shape[-1])


def _draw_labels(logit: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(len(logit)) < 1 / (1 + np.exp(-logit))).astype(float)


def _truth(relevant: np.ndarray, genes: int) -> np.ndarray:
    truth = np.zeros((*relevant.shape[:2], genes), bool)
    np.put_along_axis(truth, relevant, True, 2)
    return truth


def standardize(train: Patients, *others: Patients) -> tuple[np.ndarray, list[Patients]]:
    """Standardize with the statistics of ``train``. Also returns its mutation rates."""
    gene_mean, gene_std = train.genes.mean(0), np.maximum(train.genes.std(0) + 1e-6, 0.05)
    mri_mean, mri_std = train.mri.mean(0), train.mri.std(0) + 1e-6
    return gene_mean, [
        Patients((p.mri - mri_mean) / mri_std, (p.genes - gene_mean) / gene_std, p.labels, p.logit, p.truth)
        for p in (train, *others)
    ]
