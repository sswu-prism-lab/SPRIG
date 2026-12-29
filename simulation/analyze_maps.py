"""Does a high selection frequency identify a true region-gene pair? (Appendix A)

Reads the Top-2 and Top-15 maps of the general setting. A pair is true if the gene interacts with the region
in either image state, which holds for 12 of the 120 pairs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from run import GENERAL_MAPS, RESULTS
from settings import REGIONS

GENES = 40


def summarize(path: Path, model: str) -> dict[str, float]:
    maps = np.load(path)
    k = int(model.removeprefix("Top-"))
    repetitions = sum(name.startswith("y_") for name in maps.files)
    above, share_true, effective = [], [], []
    top_true = {"frequency": [], "mean weight": []}
    first_true = {"frequency": [], "mean weight": []}
    for r in range(repetitions):
        weights = maps[f"{model}|alpha_{r}"].astype(float)
        true = np.zeros((REGIONS, GENES), bool)
        for region, genes in enumerate(maps[f"active_{r}"]):
            true[region, genes.ravel()] = True
        frequency = (weights > 0).mean(0)
        frequent = frequency > k / GENES
        above.append(frequent.sum())
        share_true.append(true[frequent].mean())
        effective.append((1 / (weights**2).sum(-1)).mean())
        for name, score in (("frequency", frequency), ("mean weight", weights.mean(0))):
            order = np.argsort(-score.ravel(), kind="stable")
            top_true[name].append(true.ravel()[order[: true.sum()]].mean())
            first_true[name].append(true[np.arange(REGIONS), score.argmax(1)].mean())
    return {
        "pairs above the uniform reference (of 120)": np.mean(above),
        "share of them that is true": np.mean(share_true),
        "effective support": np.mean(effective),
        **{f"share true, top 12 by {name}": np.mean(values) for name, values in top_true.items()},
        **{f"share true, first gene of a region by {name}": np.mean(values) for name, values in first_true.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    for n in (4000, 60):
        for model in GENERAL_MAPS:
            print(f"{model}, N = {n}")
            for name, value in summarize(args.results / f"general_n{n}_rho1_maps.npz", model).items():
                print(f"  {name:52s} {value:.3f}")


if __name__ == "__main__":
    main()
