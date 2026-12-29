"""Which genes the SPRIG models select, and whether the selections recur more often than by chance.

The analyses describe trained models. A recurrent pair is not evidence for a biological interaction.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import REGIONS

PERMUTATIONS = 10_000
STATISTICS = ("seed-consistent pairs", "pairs with pooled frequency above k/G", "highest pooled frequency")


@dataclass(frozen=True)
class Maps:
    """Maps of one experiment: S seeds, N patients, R regions, G genes. Patients and genes keep their order."""

    weight: np.ndarray  # (S, N, R, G)
    score: np.ndarray  # (S, N, R, G)
    selected: np.ndarray  # (S, N, R, G) bool
    selected_untrained: np.ndarray | None  # (S, N, R, G) bool
    fold: np.ndarray  # (S, N)
    value: np.ndarray  # (N, G) genomic features before standardization
    subjects: np.ndarray
    genes: np.ndarray

    @property
    def uniform_frequency(self) -> float:
        """k/G, the selection frequency of every gene under uniform random selection."""
        return self.selected.sum(-1).mean() / len(self.genes)


def load_maps(run_root: Path) -> dict[str, Maps]:
    """Maps of all experiments with a selection, from every ``interaction_maps.csv`` below ``run_root``."""
    frames = [pd.read_csv(path) for path in sorted(run_root.rglob("interaction_maps.csv"))]
    frames = [frame for frame in frames if "selected" in frame]
    if not frames:
        raise FileNotFoundError(f"No interaction_maps.csv with a selection below {run_root}")
    table = pd.concat(frames, ignore_index=True)
    return {name: _to_arrays(rows) for name, rows in table.groupby("experiment", sort=False)}


def _to_arrays(rows: pd.DataFrame) -> Maps:
    subjects = np.sort(rows["subject_id"].unique())
    genes = np.sort(rows["gene"].unique())
    axes = {"seed": np.sort(rows["seed"].unique()), "subject_id": subjects, "region": REGIONS, "gene": genes}
    shape = tuple(len(values) for values in axes.values())
    if len(rows) != np.prod(shape):
        raise ValueError(f"Expected {np.prod(shape)} map entries, found {len(rows)}")
    position = tuple(pd.Categorical(rows[name], categories=values).codes for name, values in axes.items())

    def array(column: str) -> np.ndarray:
        result = np.empty(shape, dtype=rows[column].dtype)
        result[position] = rows[column]
        return result

    untrained = "selected_untrained" in rows and rows["selected_untrained"].notna().all()
    return Maps(
        weight=array("interaction_weight"),
        score=array("compatibility_score"),
        selected=array("selected"),
        selected_untrained=array("selected_untrained").astype(bool) if untrained else None,
        fold=array("fold")[:, :, 0, 0],
        value=array("value")[0, :, 0],
        subjects=subjects,
        genes=genes,
    )


# ------------------------------------------------------------------------------------------ support


def support_summary(maps: Maps) -> dict[str, float]:
    """Number of selected genes and how evenly the weights are spread over them."""
    size = maps.selected.sum(-1)
    largest = maps.weight.max(-1)
    return {
        "support": size.mean(),
        "support_sd": size.std(ddof=1),
        "effective_support": (1 / (maps.weight**2).sum(-1)).mean(),
        "largest_weight": largest.mean(),
        "largest_over_uniform_weight": (largest * size).mean(),
        "score_range": np.ptp(maps.score, axis=-1).mean(),
        **{f"support_{region}": size[:, :, r].mean() for r, region in enumerate(REGIONS)},
    }


# --------------------------------------------------------------------------------------- recurrence


def selection_table(maps: Maps, empty: np.ndarray | None = None) -> pd.DataFrame:
    """One row per region-gene pair.

    A pair is seed-consistent if its selection frequency exceeds k/G in every seed. ``empty`` marks the
    regions without voxels, (N, R); ``pooled_nonempty`` leaves them out.
    """
    by_seed = maps.selected.mean(axis=1)
    by_fold = np.concatenate(
        [
            [maps.selected[s, maps.fold[s] == fold].mean(axis=0) for fold in np.unique(maps.fold[s])]
            for s in range(len(maps.fold))
        ]
    )
    weight_by_seed = maps.weight.mean(axis=1)
    columns = {
        "pooled": by_seed.mean(axis=0),
        "mean_weight": weight_by_seed.mean(axis=0),
        "mean_value": np.broadcast_to(maps.value.mean(axis=0), by_seed.shape[1:]),
        "min_seed": by_seed.min(axis=0),
        "min_fold": by_fold.min(axis=0),
        "sd_fold": by_fold.std(axis=0, ddof=1),
        "seed_consistent": by_seed.min(axis=0) > maps.uniform_frequency,
        "weight_consistent": weight_by_seed.min(axis=0) > 1 / len(maps.genes),
    }
    if empty is not None:
        present = ~empty[None, :, :, None]
        columns["pooled_nonempty"] = (maps.selected & present).sum((0, 1)) / (present.sum((0, 1)) * len(maps.fold))
    index = pd.MultiIndex.from_product([REGIONS, maps.genes], names=["region", "gene"])
    table = pd.DataFrame({name: values.ravel() for name, values in columns.items()}, index=index)
    return table.sort_values("pooled", ascending=False, kind="stable")


def recurrence_statistics(by_seed: np.ndarray, uniform_frequency: float) -> tuple[float, float, float]:
    """``STATISTICS`` of the selection frequencies per seed, (S, R, G)."""
    pooled = by_seed.mean(axis=0)
    return (by_seed > uniform_frequency).all(axis=0).sum(), (pooled > uniform_frequency).sum(), pooled.max()


def permutation_test(maps: Maps, permutations: int = PERMUTATIONS, seed: int = 0) -> pd.DataFrame:
    """Compare the recurrence of pairs with that of models that agree on no gene.

    Every permutation shuffles the gene labels separately for each trained model (seed and fold) and
    region. All patients of a fold get the same shuffle, which preserves their agreement within one model.
    """
    rng = np.random.default_rng(seed)
    patients = len(maps.subjects)
    counts = [
        [maps.selected[s, maps.fold[s] == fold].sum(axis=0) for fold in np.unique(maps.fold[s])]
        for s in range(len(maps.fold))
    ]
    observed = recurrence_statistics(maps.selected.mean(axis=1), maps.uniform_frequency)
    null = np.array(
        [
            recurrence_statistics(
                np.array([sum(rng.permuted(fold, axis=1) for fold in folds) for folds in counts]) / patients,
                maps.uniform_frequency,
            )
            for _ in range(permutations)
        ],
        dtype=float,
    )
    low, high = np.percentile(null, [2.5, 97.5], axis=0)
    return pd.DataFrame(
        {
            "statistic": STATISTICS,
            "observed": observed,
            "chance_mean": null.mean(axis=0),
            "chance_low": low,
            "chance_high": high,
            "p_one_sided": (1 + (null >= np.array(observed)).sum(axis=0)) / (1 + permutations),
        }
    )


# ------------------------------------------------------------------------------------------ overlap


def overlap_summary(maps: Maps) -> dict[str, float]:
    """Mean overlap between the gene sets of one region, as number of shared genes and Jaccard index."""
    selected = maps.selected
    pairs_of_seeds = list(combinations(range(len(selected)), 2))
    within = [
        _jaccard(selected[s, i], selected[s, j]).mean()
        for s in range(len(selected))
        for fold in np.unique(maps.fold[s])
        for i, j in combinations(np.flatnonzero(maps.fold[s] == fold), 2)
    ]
    k, genes = selected.sum(-1).mean(), len(maps.genes)
    chance = k * k / genes
    result = {
        "k": k,
        "shared_by_chance": chance,
        "jaccard_by_chance": chance / (2 * k - chance),
        "jaccard_patients_of_one_model": np.mean(within),
    }
    if pairs_of_seeds:
        result |= {
            "shared_between_seeds": np.mean([_shared(selected[a], selected[b]).mean() for a, b in pairs_of_seeds]),
            "jaccard_between_seeds": np.mean([_jaccard(selected[a], selected[b]).mean() for a, b in pairs_of_seeds]),
        }
    if maps.selected_untrained is not None:
        result["shared_with_untrained"] = _shared(selected, maps.selected_untrained).mean()
    return result


def _shared(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a & b).sum(-1)


def _jaccard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _shared(a, b) / (a | b).sum(-1)


# ------------------------------------------------------------------------------------- command line


def load_empty_regions(path: Path, subjects: np.ndarray) -> np.ndarray:
    """``empty_regions.csv`` of ``sprig extract-features`` as a boolean array (N, R)."""
    table = pd.read_csv(path).set_index("subject_id")
    return table.loc[subjects, [f"{region}_empty" for region in REGIONS]].to_numpy().astype(bool)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-root", type=Path, required=True, help="directory with the outputs of the models")
    parser.add_argument("--output", type=Path, help="default: RUN_ROOT/selection")
    parser.add_argument("--empty-regions", type=Path, help="empty_regions.csv of `sprig extract-features`")
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)


def run(args: argparse.Namespace) -> None:
    """Support sizes, recurrence of the selected pairs with a permutation test, and overlap of the gene sets."""
    output = args.output or args.run_root / "selection"
    output.mkdir(parents=True, exist_ok=True)
    experiments = load_maps(args.run_root)
    supports = pd.DataFrame({name: support_summary(maps) for name, maps in experiments.items()}).T
    supports.rename_axis("model").to_csv(output / "supports.csv")
    print(supports.round(3).to_string())

    tests, overlaps = [], {}
    for name, maps in experiments.items():
        size = maps.selected.sum(-1)
        if size.min() != size.max() or size.max() == len(maps.genes):
            continue  # recurrence and overlap are defined for models with the same k in every region
        empty = None if args.empty_regions is None else load_empty_regions(args.empty_regions, maps.subjects)
        selection_table(maps, empty).to_csv(output / f"{name}_pairs.csv")
        tests.append(permutation_test(maps, args.permutations).assign(model=name))
        overlaps[name] = overlap_summary(maps)
    if tests:
        permutation = pd.concat(tests).set_index("model")
        permutation.to_csv(output / "permutation_tests.csv")
        overlap = pd.DataFrame(overlaps).T.rename_axis("model")
        overlap.to_csv(output / "overlap.csv")
        print(permutation.round(4).to_string())
        print(overlap.round(3).to_string())
