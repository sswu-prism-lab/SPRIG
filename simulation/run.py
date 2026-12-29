"""Run the simulation study.

    python simulation/run.py matched                 Section 4, all sample sizes
    python simulation/run.py matched --n 4000        one sample size
    python simulation/run.py general                 Appendix A, all conditions
    python simulation/run.py general --n 4000 --rho 0.5
    python simulation/run.py retrain                 five models at N = 4,000 again, and the case study

The random seeds and hyperparameters are those of the paper. See PLAN.md for how they were chosen.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from benchmark import run_condition, save
from model import Hyperparameters, ModelSpec
from settings import GeneralSetting, MatchedSetting

RESULTS = Path(__file__).resolve().parent / "results"
SAMPLE_SIZES = (60, 250, 1000, 4000, 16000)
PRIMARY_SIZE = 4000
REPRESENTATIVE = "Top-5"  # shown in the figures and in the case study

# One setting for every SPRIG variant. The network without messages was tuned separately. See PLAN.md.
SPRIG = Hyperparameters()
NEURAL_CONCAT = Hyperparameters(lr=5e-4, dropout=0.2)

GENERAL_SEED = 2026
GENERAL_REPETITIONS = 10
GENERAL_MAPS = ("Top-2", "Top-15")  # read by analyze_maps.py
GENERAL_CONDITIONS = [*((n, 1.0) for n in SAMPLE_SIZES), (4000, 0.0), (4000, 0.5)]
GENERAL_MODELS = {
    "Neural concat": ModelSpec("none"),
    "Random-15": ModelSpec("random", 15),
    "All (Softmax)": ModelSpec("softmax"),
    "Top-15": ModelSpec("topk", 15),
    "Top-15 warm start": ModelSpec("topk", 15, warm_start=True),
    "Random-2": ModelSpec("random", 2),
    "Top-2": ModelSpec("topk", 2),
    "Top-2 warm start": ModelSpec("topk", 2, warm_start=True),
}

MATCHED_SEED = 4052026
MATCHED_MODELS = {
    "Neural concat": ModelSpec("none"),
    "Random-5": ModelSpec("random", 5),
    "Random-40": ModelSpec("random", 40),
    "All (Softmax)": ModelSpec("softmax"),
    "Entmax-1.5": ModelSpec("entmax15"),
    "Sparsemax": ModelSpec("sparsemax"),
    "Top-5": ModelSpec("topk", 5),
    "Top-10": ModelSpec("topk", 10),
    "Top-20": ModelSpec("topk", 20),
    "Top-40": ModelSpec("topk", 40),
    "Top-5 warm start": ModelSpec("topk", 5, warm_start=True),
    "Top-40 warm start": ModelSpec("topk", 40, warm_start=True),
}
# Run at the primary sample size only, where every model has 20 instead of 10 repetitions.
PRIMARY_SIZE_ONLY = {"Entmax-1.5", "Sparsemax", "Top-10", "Top-20"}
RETRAINED = ("Top-5", "Top-40", "Top-5 warm start", "Neural concat", "Random-5")
CASES_FILE = f"matched_n{PRIMARY_SIZE}_cases.npz"
REGULARIZATION = (0.01, 0.1, 1.0, 10.0)  # candidates for C of Concat LR


def _with_hyperparameters(models: dict[str, ModelSpec]) -> dict[str, tuple[ModelSpec, Hyperparameters]]:
    return {name: (spec, NEURAL_CONCAT if spec.selection == "none" else SPRIG) for name, spec in models.items()}


def matched_repetitions(n: int) -> int:
    return 20 if n == PRIMARY_SIZE else 10


def matched_models(n: int) -> dict[str, tuple[ModelSpec, Hyperparameters]]:
    skipped = set() if n == PRIMARY_SIZE else PRIMARY_SIZE_ONLY
    return _with_hyperparameters({name: spec for name, spec in MATCHED_MODELS.items() if name not in skipped})


def run_general(n: int, rho: float, results: Path) -> None:
    rows, maps = run_condition(
        GeneralSetting(rho=rho),
        n,
        GENERAL_REPETITIONS,
        GENERAL_SEED,
        _with_hyperparameters(GENERAL_MODELS),
        keep_maps=GENERAL_MAPS if rho == 1 and n in (60, 4000) else (),
    )
    save(rows, maps, results, f"general_n{n}_rho{rho:g}")


def run_matched(n: int, results: Path) -> None:
    rows, _ = run_condition(
        MatchedSetting(),
        n,
        matched_repetitions(n),
        MATCHED_SEED,
        matched_models(n),
        dense_cuts={"All (Softmax)": 5},
        regularization=REGULARIZATION,
    )
    save(rows, {}, results, f"matched_n{n}")


def run_retraining(results: Path) -> None:
    """Train five matched models at N = 4,000 again, to see how much a second training changes the results.

    Data and random keys are the same as in ``run_matched``. Also saves the maps for the case study: the
    repetitions of the representative model with the highest and the lowest recall of the true genes.
    """
    models = matched_models(PRIMARY_SIZE)
    rows, maps = run_condition(
        MatchedSetting(),
        PRIMARY_SIZE,
        matched_repetitions(PRIMARY_SIZE),
        MATCHED_SEED,
        {name: models[name] for name in RETRAINED},
        keep_maps=(REPRESENTATIVE,),
    )
    rows = [row for row in rows if row["model"] in RETRAINED]
    save(rows, {}, results, f"retrained_n{PRIMARY_SIZE}")
    np.savez_compressed(results / CASES_FILE, **_case_study(rows, maps))


def _case_study(rows: list[dict], maps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    recall = {row["rep"]: row["recall"] for row in rows if row["model"] == REPRESENTATIVE}
    cases = {}
    for case, r in (("success", max(recall, key=recall.get)), ("failure", min(recall, key=recall.get))):
        cases |= {
            f"{case}_rep": r,
            f"{case}_alpha": maps[f"{REPRESENTATIVE}|alpha_{r}"],
            f"{case}_logit": maps[f"{REPRESENTATIVE}|logit_{r}"],
            f"{case}_y": maps[f"y_{r}"],
            f"{case}_truth": maps[f"truth_{r}"],
            f"{case}_active": maps[f"active_{r}"][:, 0],
        }
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=("matched", "general", "retrain"))
    parser.add_argument("--n", type=int, help="training patients; default: all sample sizes of the paper")
    parser.add_argument("--rho", type=float, default=1.0, help="share of the interaction signal (general, with --n)")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()

    if args.study == "retrain":
        runs = [(run_retraining, ())]
    elif args.study == "matched":
        runs = [(run_matched, (n,)) for n in ([args.n] if args.n else SAMPLE_SIZES)]
    else:
        runs = [(run_general, c) for c in ([(args.n, args.rho)] if args.n else GENERAL_CONDITIONS)]
    for function, condition in runs:
        start = time.time()
        function(*condition, args.results)
        print(args.study, *condition, f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
