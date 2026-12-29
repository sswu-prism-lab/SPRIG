"""Cohort table, genomic feature selection, fold statistics, and datasets.

The cohort manifest is a CSV file with one row per patient: ``subject_id``, ``IDH_label``, optional
imaging paths, and the genomic feature columns. MRI features are an array of shape
``(patients, regions, features)`` in the same patient order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

REGIONS = ("core", "edema", "enhancing")
MODALITIES = ("flair", "t1", "t1ce", "t2")

METADATA_COLUMNS = frozenset({"subject_id", "cohort", "subject_dir", *MODALITIES, "seg", "IDH_label"})
# IDH1/IDH2 mutation status is the prediction target itself.
LEAKAGE_COLUMNS = frozenset({"IDH1_x", "IDH1_y", "IDH2_x", "IDH2_y"})
# Radiomics summaries that were merged into the source table; they are not genomic features.
SUMMARY_COLUMNS = frozenset({"mean", "std", "min", "max", "skew", "kurtosis"})


def genomic_feature_columns(manifest: pd.DataFrame) -> list[str]:
    """Numeric columns that are neither metadata, target leakage, nor summaries.

    The suffixes come from the merge of a copy-number table and a mutation table. ``ATRX_x`` is the copy
    number of a gene and ``ATRX_y`` its mutation status, so both are kept. Most genes occur in only one
    of the tables and have no suffix; ``feature_kind`` tells the two kinds apart.
    """
    excluded = METADATA_COLUMNS | LEAKAGE_COLUMNS | SUMMARY_COLUMNS
    return [
        column
        for column in manifest.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(manifest[column])
    ]


def feature_kind(values: pd.Series) -> str:
    """``mutation`` for binary columns (0 = wild type, 1 = mutated) and ``copy_number`` for the others."""
    return "mutation" if values.isin([0, 1]).all() else "copy_number"


@dataclass(frozen=True)
class Cohort:
    """All inputs of an experiment, aligned by patient."""

    subject_ids: np.ndarray  # (N,) str
    labels: np.ndarray  # (N,) int64, 1 = IDH mutant
    mri: np.ndarray  # (N, R, D) float32
    genomic: np.ndarray  # (N, G) float32
    genes: list[str]

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def mri_flat(self) -> np.ndarray:
        return self.mri.reshape(len(self), -1)


def load_cohort(manifest_path: Path, mri_features_path: Path) -> Cohort:
    manifest = pd.read_csv(manifest_path)
    mri = np.load(mri_features_path).astype(np.float32)
    if mri.shape[:2] != (len(manifest), len(REGIONS)):
        raise ValueError(f"Expected MRI features of shape ({len(manifest)}, {len(REGIONS)}, D), found {mri.shape}")
    genes = genomic_feature_columns(manifest)
    return Cohort(
        subject_ids=manifest["subject_id"].astype(str).to_numpy(dtype=object),
        labels=manifest["IDH_label"].to_numpy(dtype=np.int64),
        mri=mri,
        genomic=manifest[genes].to_numpy(dtype=np.float32),
        genes=genes,
    )


@dataclass(frozen=True)
class FoldStatistics:
    """Standardization statistics, estimated on the fitting patients of a fold only."""

    mri_mean: np.ndarray
    mri_std: np.ndarray
    gene_mean: np.ndarray
    gene_std: np.ndarray

    @classmethod
    def fit(cls, cohort: Cohort, fit_idx: np.ndarray) -> FoldStatistics:
        mri = cohort.mri[fit_idx].reshape(-1, cohort.mri.shape[-1])  # pooled over the regions
        # Column order fixes the order of summation, and with it the last bits of the float32 statistics.
        gene = np.asfortranarray(cohort.genomic[fit_idx])
        return cls(mri.mean(axis=0), _safe_std(mri), gene.mean(axis=0), _safe_std(gene))


def _safe_std(values: np.ndarray) -> np.ndarray:
    std = values.std(axis=0)
    std[std < 1e-6] = 1.0
    return std


class RegionGeneDataset(Dataset):
    """Standardized region features and gene tokens of a subset of patients.

    A gene token has two channels: the standardized value of the patient and the mean of the gene
    in the fitting patients (the mutation rate, for binary features).
    """

    def __init__(self, cohort: Cohort, indices: np.ndarray, stats: FoldStatistics):
        mri = (cohort.mri[indices] - stats.mri_mean) / stats.mri_std
        raw = cohort.genomic[indices]
        value = (raw - stats.gene_mean) / stats.gene_std
        token = np.stack([value, np.broadcast_to(stats.gene_mean, value.shape)], axis=-1)
        self.mri = torch.from_numpy(mri.astype(np.float32))
        self.gene = torch.from_numpy(token.astype(np.float32))
        self.gene_raw = torch.from_numpy(raw.astype(np.float32))
        self.labels = torch.from_numpy(cohort.labels[indices])
        self.subject_ids = [str(subject) for subject in cohort.subject_ids[indices]]

    def __len__(self) -> int:
        return len(self.subject_ids)

    def __getitem__(self, item: int) -> dict:
        return {
            "mri": self.mri[item],
            "gene": self.gene[item],
            "gene_raw": self.gene_raw[item],
            "label": self.labels[item],
            "subject_id": self.subject_ids[item],
        }
