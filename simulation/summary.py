"""Means and paired differences behind the numbers of Section 4 and Appendix A.

python simulation/summary.py [matched] [general] [retrained]
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from run import RESULTS

CONDITION = ["n", "rho"]


def load(results: Path, study: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(path) for path in sorted(results.glob(f"{study}_n*.csv"))], ignore_index=True)


def mean_and_half_width(values: pd.Series) -> tuple[float, float]:
    """Mean over the repetitions and half the width of its 95% confidence interval."""
    return values.mean(), 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def means(table: pd.DataFrame) -> pd.DataFrame:
    groups = table.groupby([*CONDITION, "model"], sort=False)
    summary = groups["auc"].agg(repetitions="size", auc="mean", sd="std")
    summary.insert(2, "ci_half_width", 1.96 * summary["sd"] / np.sqrt(summary["repetitions"]))
    return summary.join(groups[["precision", "recall", "support"]].mean()).sort_index(
        level=CONDITION, sort_remaining=False
    )


def comparisons(models: list[str]) -> Iterator[tuple[str, str]]:
    """Every top-k model minus the linear model, the controls, and dense attention."""
    for a in (model for model in models if model.startswith("Top-")):
        for b in models:
            is_reference = b in ("Concat LR", "Neural concat") or b.startswith(("Random-", "All (Softmax)"))
            if is_reference or b == a.removesuffix(" warm start") != a:
                yield a, b


def differences(table: pd.DataFrame) -> pd.DataFrame:
    """Differences in AUC, paired by repetition, with 95% confidence intervals."""
    rows = []
    for condition, group in table.groupby(CONDITION):
        auc = group.pivot(index="rep", columns="model", values="auc")
        for a, b in comparisons(list(auc.columns)):
            mean, half_width = mean_and_half_width(auc[a] - auc[b])
            rows.append((*condition, a, b, mean, mean - half_width, mean + half_width))
    return pd.DataFrame(rows, columns=[*CONDITION, "a", "b", "a - b", "ci_low", "ci_high"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="*", metavar="study", help="matched, general, retrained; default: all")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    for study in args.studies or ("matched", "general", "retrained"):
        table = load(args.results, study)
        print(f"\n{study}\n{means(table).round(3).to_string()}\n\n{differences(table).round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
