"""File layout of BraTS 2019 and the dataset configuration."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

from ..data import MODALITIES

SUBJECT_COLUMN = "BraTS_2019_subject_ID"
LABEL_COLUMN = "IDH_label"


@dataclass(frozen=True)
class DatasetConfig:
    hgg_root: Path
    lgg_root: Path
    genomic_manifest: Path

    @classmethod
    def load(cls, path: Path) -> DatasetConfig:
        values = json.loads(path.read_text(encoding="utf-8"))
        return cls(*(Path(values[name]) for name in ("hgg_root", "lgg_root", "genomic_manifest")))

    @property
    def cohort_roots(self) -> dict[str, Path]:
        return {"HGG": self.hgg_root, "LGG": self.lgg_root}


def add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.json"), help="paths of the raw data")


def subject_dirs(root: Path) -> list[Path]:
    return sorted(path for path in root.iterdir() if path.is_dir())


def find_volume(subject_dir: Path, suffix: str) -> Path:
    """The only ``*_<suffix>.nii[.gz]`` file of a subject. macOS ``._*`` sidecar files are ignored."""
    matches = [
        path
        for extension in ("nii", "nii.gz")
        for path in subject_dir.glob(f"*_{suffix}.{extension}")
        if not path.name.startswith("._")
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {suffix} volume in {subject_dir}, found {len(matches)}")
    return matches[0]


def subject_record(subject_dir: Path, cohort: str) -> dict[str, str]:
    return {
        "subject_id": subject_dir.name,
        "cohort": cohort,
        "subject_dir": str(subject_dir),
        **{name: str(find_volume(subject_dir, name)) for name in (*MODALITIES, "seg")},
    }


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Column names and rows. Values stay text, so that rewriting a table does not change them."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
