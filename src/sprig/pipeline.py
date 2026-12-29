"""All BraTS experiments of the paper. Each step is an ordinary ``sprig`` command.

``main`` stops training by validation balanced accuracy (and records Monte Carlo dropout
predictions for ``topk`` and ``warm_start`` when ``--mc-passes > 0``), whereas ``loss_stopping``
repeats the study with the validation loss. Finally, the pipeline evaluates uncertainty separation,
computational complexity, and generates the manuscript figures.
"""

from __future__ import annotations

import argparse
import shlex
from collections.abc import Callable
from pathlib import Path

from .experiments.common import DEFAULT_FEATURES, DEFAULT_MANIFEST
from .training import CRITERIA

ANALYSES = dict(zip(("main", "loss_stopping"), CRITERIA))
MC_MODELS = {"topk", "warm_start"}
MODELS = {
    "topk": ["topk", "--k-values", "all,5,10,20,40"],
    "no_messages": ["no-messages"],
    "random": ["random", "--k-values", "5,40"],
    "warm_start": ["warm-start", "--k-values", "5,40"],
    "cut": ["cut", "--k-values", "5,40"],
    "sparse": ["sparse"],
    "adaptive": ["adaptive"],
    "hybrid_ab": ["hybrid-ab"],
    "anchor": ["anchor"],
    "hgt_complete": ["hgt-complete"],
    "hgt_selected": ["hgt-selected"],
}


def steps(root: Path, data: list[str], seeds: list[str], mc_passes: int = 30) -> list[list[str]]:
    commands = [["audit-genes", *data[:2], "--output", f"{root}/genomic_features.csv"]]
    for analysis, criterion in ANALYSES.items():
        directory = f"{root}/{analysis}"
        commands.append(["baselines", *data, *seeds, "--output", f"{directory}/baselines"])
        for name, options in MODELS.items():
            mc_flag = (
                ["--mc-passes", str(mc_passes)]
                if (analysis == "main" and mc_passes > 0 and name in MC_MODELS)
                else []
            )
            commands.append(
                ["train", *options, *data, *seeds, "--criterion", criterion, *mc_flag, "--output", f"{directory}/{name}"]
            )
        commands += [[command, "--run-root", directory] for command in ("performance", "selection")]
        if analysis == "main" and mc_passes > 0:
            commands.append(["uncertainty", "--run-root", directory])
    commands.append(["complexity", *data[:2], "--output", f"{root}/complexity"])
    commands.append(["figures", "--run-root", str(root), "--output", f"{root}/figures"])
    return commands


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, required=True, help="run directory; must not exist")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--mri-features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--mc-passes", type=int, default=30, help="MC dropout passes in main analysis (0 disables)")
    parser.add_argument("--dry-run", action="store_true", help="only print the commands")


def run(args: argparse.Namespace, execute: Callable[[list[str]], None]) -> None:
    data = ["--manifest", str(args.manifest), "--mri-features", str(args.mri_features)]
    if not args.dry_run:
        args.output.mkdir(parents=True)
    for step in steps(args.output, data, ["--seeds", args.seeds], mc_passes=args.mc_passes):
        print(f"\n$ sprig {shlex.join(step)}", flush=True)
        if not args.dry_run:
            execute(step)
