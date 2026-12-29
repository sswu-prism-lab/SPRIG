"""Audit of the genomic input: which columns are used, what they measure, and possible leakage by name."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from ..data import feature_kind, genomic_feature_columns
from ..experiments.common import DEFAULT_MANIFEST

LEAKAGE_PATTERN = re.compile(
    r"IDH|GRADE|SURVIVAL|TARGET|LABEL|BRATS|CASE|SUBMITTER|MEAN|STD|MIN|MAX|SKEW|KURTOSIS", re.IGNORECASE
)


def audit_genomic_features(manifest: pd.DataFrame) -> pd.DataFrame:
    names = genomic_feature_columns(manifest)
    values = manifest[names]
    return pd.DataFrame(
        {
            "feature": names,
            "gene": [re.sub(r"_[xy]$", "", name) for name in names],
            "kind": [feature_kind(values[name]) for name in names],
            "minimum": values.min().to_numpy(),
            "maximum": values.max().to_numpy(),
            "mean": values.mean().to_numpy(),
            "unique_values": values.nunique().to_numpy(),
            "possible_leakage_by_name": [bool(LEAKAGE_PATTERN.search(name)) for name in names],
        }
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True, help="CSV file")


def run(args: argparse.Namespace) -> None:
    audit = audit_genomic_features(pd.read_csv(args.manifest))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.output, index=False)
    counts = audit["kind"].value_counts()
    print(f"{len(audit)} genomic features of {audit['gene'].nunique()} genes: {counts.to_dict()}")
    print(f"{(audit['unique_values'] == 1).sum()} are constant in this cohort")
    print(f"{audit['possible_leakage_by_name'].sum()} have a name that suggests leakage")
