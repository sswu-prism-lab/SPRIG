"""Command-line interface: ``sprig COMMAND --help``."""

from __future__ import annotations

import argparse

from . import pipeline
from .analysis import complexity, figures, genes, performance, selection, uncertainty
from .experiments import linear, neural
from .preprocessing import cohorts, medicalnet

COMMANDS = {
    "check": ("report the device and the raw data", cohorts.add_check_arguments, cohorts.run_check),
    "prepare-cohort": (
        "match MRI and genomic data and write the manifests",
        cohorts.add_prepare_arguments,
        cohorts.run_prepare,
    ),
    "merge-genomics": ("append external cases to the genomic table", cohorts.add_merge_arguments, cohorts.run_merge),
    "list-candidates": (
        "list LGG cases without genomic data",
        cohorts.add_candidates_arguments,
        cohorts.run_candidates,
    ),
    "extract-features": ("MedicalNet region features (GPU)", medicalnet.add_arguments, medicalnet.run),
    "audit-genes": ("describe the genomic input features", genes.add_arguments, genes.run),
    "train": ("cross-validate a neural model", neural.add_arguments, neural.run),
    "baselines": ("logistic regression on one or both modalities", linear.add_arguments, linear.run),
    "performance": ("compare all models of a run", performance.add_arguments, performance.run),
    "selection": ("support, recurrence, and overlap of the selected genes", selection.add_arguments, selection.run),
    "uncertainty": (
        "Monte Carlo dropout uncertainty separation and selective prediction",
        uncertainty.add_arguments,
        uncertainty.run,
    ),
    "complexity": (
        "trainable parameters, active interactions, and CPU inference latency",
        complexity.add_arguments,
        complexity.run,
    ),
    "figures": ("generate manuscript figures from run outputs", figures.add_arguments, figures.run),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sprig", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, (help_text, add_arguments, run) in COMMANDS.items():
        command = commands.add_parser(name, help=help_text, description=run.__doc__ or help_text)
        add_arguments(command)
        command.set_defaults(run=run)
    command = commands.add_parser("pipeline", help="run all experiments of the paper", description=pipeline.__doc__)
    pipeline.add_arguments(command)
    command.set_defaults(run=lambda args: pipeline.run(args, execute=main))
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
