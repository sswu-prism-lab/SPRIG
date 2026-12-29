"""Cohort manifests: matching of MRI and genomic data, extension with new cases, and environment checks."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from ..data import LEAKAGE_COLUMNS, MODALITIES, SUMMARY_COLUMNS
from .brats import (
    LABEL_COLUMN,
    SUBJECT_COLUMN,
    DatasetConfig,
    add_config_argument,
    find_volume,
    read_csv,
    subject_dirs,
    subject_record,
    write_csv,
)

IDENTIFIER_COLUMNS = frozenset(
    {"case_id", "Grade", "BraTS_2017_subject_ID", "BraTS_2018_subject_ID", "submitter_id", SUBJECT_COLUMN, LABEL_COLUMN}
)
BASE_COLUMNS = ["subject_id", "cohort", "subject_dir", *MODALITIES]


# ----------------------------------------------------------------------------------------- prepare


def add_prepare_arguments(parser: argparse.ArgumentParser) -> None:
    add_config_argument(parser)
    parser.add_argument("--output", type=Path, default=Path("outputs/manifests"))


def run_prepare(args: argparse.Namespace) -> None:
    """Write the manifest of the labeled cohort and the list of the remaining BraTS subjects."""
    config = DatasetConfig.load(args.config)
    subjects = {
        path.name: subject_record(path, cohort)
        for cohort, root in config.cohort_roots.items()
        for path in subject_dirs(root)
    }
    columns, rows = read_csv(config.genomic_manifest)
    _validate_genomic_table(columns, rows, set(subjects))

    genomic_columns = [c for c in columns if c not in IDENTIFIER_COLUMNS | LEAKAGE_COLUMNS | SUMMARY_COLUMNS]
    target = [{**row, **subjects[row[SUBJECT_COLUMN]]} for row in rows]
    target_ids = {row[SUBJECT_COLUMN] for row in rows}
    external = [subjects[subject] for subject in sorted(set(subjects) - target_ids)]
    write_csv(
        args.output / f"target_{len(target)}_idh_hgt.csv", [*BASE_COLUMNS, LABEL_COLUMN, *genomic_columns], target
    )
    write_csv(args.output / f"external_{len(external)}_segmentation.csv", [*BASE_COLUMNS, "seg"], external)

    summary = {
        "brats_subjects": len(subjects),
        "target_subjects": len(target),
        "external_subjects": len(external),
        "idh_label_counts": {label: sum(row[LABEL_COLUMN] == label for row in rows) for label in ("0", "1")},
        "genomic_columns": len(genomic_columns),
        "excluded_leakage_columns": sorted(LEAKAGE_COLUMNS),
    }
    (args.output / "cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _validate_genomic_table(columns: list[str], rows: list[dict[str, str]], mri_subjects: set[str]) -> None:
    if missing := {SUBJECT_COLUMN, LABEL_COLUMN} - set(columns):
        raise ValueError(f"The genomic table lacks the columns {sorted(missing)}")
    if not rows:
        raise ValueError("The genomic table is empty")
    subjects = [row[SUBJECT_COLUMN] for row in rows]
    if len(subjects) != len(set(subjects)):
        raise ValueError(f"{SUBJECT_COLUMN} must be unique")
    if missing := set(subjects) - mri_subjects:
        raise ValueError(f"Subjects without MRI data: {sorted(missing)}")


# ------------------------------------------------------------------------------------------- merge


def add_merge_arguments(parser: argparse.ArgumentParser) -> None:
    add_config_argument(parser)
    parser.add_argument("--external", type=Path, required=True, help="verified new records with the same columns")
    parser.add_argument("--output", type=Path, required=True, help="merged genomic table; must not exist")


def run_merge(args: argparse.Namespace) -> None:
    """Append verified external cases to the genomic table."""
    if args.output.exists():
        raise FileExistsError(args.output)
    config = DatasetConfig.load(args.config)
    columns, base_rows = read_csv(config.genomic_manifest)
    external_columns, external_rows = read_csv(args.external)
    if missing := set(columns) - set(external_columns):
        raise ValueError(f"The external table lacks the columns {sorted(missing)}")
    available = {path.name for root in config.cohort_roots.values() for path in subject_dirs(root)}
    _validate_genomic_table(external_columns, external_rows, available)
    if overlap := {row[SUBJECT_COLUMN] for row in base_rows} & {row[SUBJECT_COLUMN] for row in external_rows}:
        raise ValueError(f"Subjects are already in the genomic table: {sorted(overlap)}")
    if invalid := {row[LABEL_COLUMN] for row in external_rows} - {"0", "1"}:
        raise ValueError(f"{LABEL_COLUMN} must be 0 or 1, found {sorted(invalid)}")
    write_csv(args.output, columns, base_rows + external_rows)
    print(f"Wrote {len(base_rows) + len(external_rows)} records to {args.output}")


# -------------------------------------------------------------------------------- expansion candidates

SOURCES = (  # part of the subject ID, source, lookup priority, and advice
    ("_TCIA", "TCIA", "1", "Query TCIA-LGG/GDC with the TCIA source identifier."),
    ("_2013_", "BraTS 2013", "2", "Check the BraTS 2013 provenance; do not assume a TCGA match."),
    ("_TMC_", "TMC", "2", "Check the release of the source institution for IDH annotations."),
    ("", "Other", "2", "Identify the source before attempting a genomic match."),
)


def add_candidates_arguments(parser: argparse.ArgumentParser) -> None:
    add_config_argument(parser)
    parser.add_argument("--output", type=Path, default=Path("outputs/manifests/lgg_expansion_candidate_audit.csv"))


def run_candidates(args: argparse.Namespace) -> None:
    """List the LGG cases without genomic data, as a worksheet for manual matching."""
    config = DatasetConfig.load(args.config)
    used = {row[SUBJECT_COLUMN] for row in read_csv(config.genomic_manifest)[1]}
    rows = []
    for subject in (path.name for path in subject_dirs(config.lgg_root)):
        if subject in used:
            continue
        _, source, priority, advice = next(entry for entry in SOURCES if entry[0] in subject)
        match = re.fullmatch(r"BraTS19_(.+)_1", subject)
        rows.append(
            {
                "subject_id": subject,
                "source_identifier": match.group(1).replace("_", "-") if match else subject,
                "source_group": source,
                "lookup_priority": priority,
                "recommended_lookup": advice,
                "match_status": "pending",
            }
        )
    to_fill_in = ["matched_submitter_id", "idh_label", "genomic_file", "review_notes"]
    columns = ["subject_id", "source_identifier", "source_group", "lookup_priority", "recommended_lookup"]
    write_csv(args.output, [*columns, "match_status", *to_fill_in], rows)
    print(f"Wrote {len(rows)} candidates to {args.output}")


# ------------------------------------------------------------------------------------------- check


def add_check_arguments(parser: argparse.ArgumentParser) -> None:
    add_config_argument(parser)


def run_check(args: argparse.Namespace) -> None:
    """Report the PyTorch device and incomplete subjects of the raw data."""
    device = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU only"
    print(f"PyTorch {torch.__version__}, {device}")
    config = DatasetConfig.load(args.config)
    for cohort, root in config.cohort_roots.items():
        if not root.is_dir():
            print(f"{cohort}: {root} not found")
            continue
        subjects = subject_dirs(root)
        incomplete = [subject.name for subject in subjects if not _is_complete(subject)]
        print(f"{cohort}: {len(subjects)} subjects, {len(incomplete)} incomplete {incomplete[:10] or ''}")
        if len(subjects) > len(incomplete):
            example = find_volume(next(s for s in subjects if s.name not in incomplete), "flair")
            import nibabel as nib

            print(f"  {example.name}: shape {nib.load(example).shape}")
    found = "found" if config.genomic_manifest.is_file() else "not found"
    print(f"Genomic table: {config.genomic_manifest} {found}")


def _is_complete(subject_dir: Path) -> bool:
    try:
        subject_record(subject_dir, "")
    except ValueError:
        return False
    return True
