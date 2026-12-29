"""Compare out-of-fold Sparsemax MRI-region/gene interactions by IDH group.

The input contains one interaction map per held-out patient, fold, and seed.
Repeated seeds are averaged within patient before the primary group comparison so
that five model runs for the same patient are not treated as independent samples.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
REGIONS = ("core", "edema", "enhancing")


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values."""
    order = np.argsort(p_values)
    ranked = p_values[order]
    n = len(ranked)
    adjusted = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return out


def permutation_p_values(values: np.ndarray, labels: np.ndarray, n_permutations: int, rng: np.random.Generator) -> np.ndarray:
    """Two-sided patient-level permutation p-values for a difference in means."""
    group0 = labels == 0
    n0 = int(group0.sum())
    n = len(labels)
    observed = values[labels == 1].mean(axis=0) - values[group0].mean(axis=0)
    total = values.sum(axis=0)
    exceedances = np.zeros(values.shape[1], dtype=np.int64)
    for _ in range(n_permutations):
        idx0 = rng.choice(n, size=n0, replace=False)
        mean0 = values[idx0].mean(axis=0)
        mean1 = (total - values[idx0].sum(axis=0)) / (n - n0)
        exceedances += np.abs(mean1 - mean0) >= np.abs(observed) - 1e-12
    return (exceedances + 1) / (n_permutations + 1)


def make_difference_heatmap(stats: pd.DataFrame, path: Path, value_column: str, title: str) -> None:
    heat = stats.pivot(index="region", columns="gene", values=value_column).reindex(REGIONS)
    vmax = float(np.nanmax(np.abs(heat.to_numpy())))
    vmax = max(vmax, 1e-6)
    fig, ax = plt.subplots(figsize=(22, 3.8))
    image = ax.imshow(heat.to_numpy(), cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_yticks(range(len(heat.index)), labels=heat.index)
    ax.set_xticks(range(len(heat.columns)), labels=heat.columns, rotation=90, fontsize=6)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="IDH mutant mean - IDH wildtype mean")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "outputs/hybrid_c_sparse_attention_selection/sparse_attention_maps.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/idh_group_interaction_analysis")
    parser.add_argument("--method", default="sparsemax")
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--random-seed", type=int, default=2026)
    parser.add_argument("--selection-epsilon", type=float, default=1e-8)
    parser.add_argument("--stable-min-selection-frequency", type=float, default=0.30)
    parser.add_argument("--stable-max-seed-selection-std", type=float, default=0.20)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.input)
    required = {"method", "seed", "fold", "subject_id", "IDH_label", "region", "gene", "sparse_attention_weight"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    raw = raw.loc[raw["method"].eq(args.method)].copy()
    if raw.empty:
        raise ValueError(f"No rows found for method={args.method!r}")
    if set(raw["IDH_label"].unique()) != {0, 1}:
        raise ValueError("Both IDH_label groups (0 and 1) are required.")
    raw["selected"] = raw["sparse_attention_weight"] > args.selection_epsilon

    # Each seed makes one out-of-fold map for a patient. Average seeds first.
    patient = (
        raw.groupby(["subject_id", "IDH_label", "region", "gene"], as_index=False)
        .agg(mean_weight=("sparse_attention_weight", "mean"), selection_frequency=("selected", "mean"))
    )
    pairs = pd.MultiIndex.from_product([REGIONS, sorted(patient["gene"].unique())], names=["region", "gene"])
    weight_matrix = patient.pivot(index=["subject_id", "IDH_label"], columns=["region", "gene"], values="mean_weight").reindex(columns=pairs)
    selection_matrix = patient.pivot(index=["subject_id", "IDH_label"], columns=["region", "gene"], values="selection_frequency").reindex(columns=pairs)
    if weight_matrix.isna().any().any() or selection_matrix.isna().any().any():
        raise ValueError("Every patient must have a complete region-gene interaction map.")
    labels = weight_matrix.index.get_level_values("IDH_label").to_numpy(dtype=int)
    weights = weight_matrix.to_numpy(dtype=float)
    selections = selection_matrix.to_numpy(dtype=float)
    rng = np.random.default_rng(args.random_seed)
    weight_p = permutation_p_values(weights, labels, args.permutations, rng)
    selection_p = permutation_p_values(selections, labels, args.permutations, rng)

    def group_mean(matrix: np.ndarray, label: int) -> np.ndarray:
        return matrix[labels == label].mean(axis=0)

    # Repeat the group contrast for every seed/fold as a stability diagnostic.
    unit_deltas = []
    for (seed, fold), subset in raw.groupby(["seed", "fold"]):
        unit = subset.pivot(index=["subject_id", "IDH_label"], columns=["region", "gene"], values="sparse_attention_weight").reindex(columns=pairs)
        unit_labels = unit.index.get_level_values("IDH_label").to_numpy(dtype=int)
        if (unit_labels == 0).any() and (unit_labels == 1).any():
            delta = unit.to_numpy()[unit_labels == 1].mean(axis=0) - unit.to_numpy()[unit_labels == 0].mean(axis=0)
            unit_deltas.append(delta)
    unit_deltas = np.asarray(unit_deltas)
    mean_delta = group_mean(weights, 1) - group_mean(weights, 0)
    sign_consistency = (np.sign(unit_deltas) == np.sign(mean_delta)).mean(axis=0)

    stats = pd.DataFrame({
        "region": [pair[0] for pair in pairs],
        "gene": [pair[1] for pair in pairs],
        "n_wildtype": int((labels == 0).sum()),
        "n_mutant": int((labels == 1).sum()),
        "wildtype_mean_weight": group_mean(weights, 0),
        "mutant_mean_weight": group_mean(weights, 1),
        "weight_difference_mutant_minus_wildtype": mean_delta,
        "weight_permutation_p": weight_p,
        "weight_fdr_q": benjamini_hochberg(weight_p),
        "wildtype_selection_frequency": group_mean(selections, 0),
        "mutant_selection_frequency": group_mean(selections, 1),
        "selection_frequency_difference_mutant_minus_wildtype": group_mean(selections, 1) - group_mean(selections, 0),
        "selection_permutation_p": selection_p,
        "selection_fdr_q": benjamini_hochberg(selection_p),
        "fold_sign_consistency": sign_consistency,
        "n_seed_fold_units": len(unit_deltas),
    })
    stats["abs_weight_difference"] = stats["weight_difference_mutant_minus_wildtype"].abs()
    stats = stats.sort_values(["weight_fdr_q", "abs_weight_difference"], ascending=[True, False])
    stats.to_csv(args.output / "region_gene_group_comparison.csv", index=False)
    stats.head(30).to_csv(args.output / "top_30_weight_differences.csv", index=False)
    stats.sort_values(["selection_fdr_q", "selection_frequency_difference_mutant_minus_wildtype"], ascending=[True, False]).head(30).to_csv(args.output / "top_30_selection_frequency_differences.csv", index=False)

    make_difference_heatmap(stats, args.output / "weight_difference_heatmap.png", "weight_difference_mutant_minus_wildtype", "Sparsemax interaction difference: IDH mutant - wildtype")
    make_difference_heatmap(stats, args.output / "selection_frequency_difference_heatmap.png", "selection_frequency_difference_mutant_minus_wildtype", "Sparsemax selection-frequency difference: IDH mutant - wildtype")

    # Restricted hypothesis set: selected without looking at IDH labels, often
    # enough across all patients, and with low seed-to-seed variation. A seed
    # covers all 59 patients across its five held-out folds, avoiding the very
    # noisy two-wildtype-patient comparisons within an individual fold.
    selection_stability = (
        raw.groupby(["seed", "region", "gene"], as_index=False)["selected"].mean()
        .groupby(["region", "gene"], as_index=False)["selected"].agg(
            overall_selection_frequency="mean",
            seed_selection_frequency_std="std",
        )
    )
    stable = selection_stability.loc[
        selection_stability["overall_selection_frequency"].ge(args.stable_min_selection_frequency)
        & selection_stability["seed_selection_frequency_std"].le(args.stable_max_seed_selection_std)
    ].copy()
    stable["stable_by_label_blind_rule"] = True
    stable.to_csv(args.output / "stable_region_gene_candidates.csv", index=False)
    restricted = stats.merge(stable, on=["region", "gene"], how="inner")
    if restricted.empty:
        raise ValueError("No stable region-gene pairs met the label-blind selection rule. Relax the stability thresholds.")
    stable_columns = [pairs.get_loc((row.region, row.gene)) for row in stable.itertuples(index=False)]
    restricted_weight_p = permutation_p_values(weights[:, stable_columns], labels, args.permutations, rng)
    restricted_selection_p = permutation_p_values(selections[:, stable_columns], labels, args.permutations, rng)
    restricted_p = stable[["region", "gene"]].copy()
    restricted_p["restricted_weight_permutation_p"] = restricted_weight_p
    restricted_p["restricted_weight_fdr_q"] = benjamini_hochberg(restricted_weight_p)
    restricted_p["restricted_selection_permutation_p"] = restricted_selection_p
    restricted_p["restricted_selection_fdr_q"] = benjamini_hochberg(restricted_selection_p)
    restricted = restricted.drop(columns=[column for column in restricted.columns if column.startswith("restricted_")], errors="ignore")
    restricted = restricted.merge(restricted_p, on=["region", "gene"], how="left", validate="one_to_one")
    restricted = restricted.sort_values(["restricted_weight_fdr_q", "abs_weight_difference"], ascending=[True, False])
    restricted.to_csv(args.output / "stable_region_gene_group_comparison.csv", index=False)

    # Region-level endpoints are calculated per patient before group testing.
    # They test sparsity/concentration, not individual gene identities.
    per_seed_region = (
        raw.groupby(["seed", "subject_id", "IDH_label", "region"], as_index=False)
        .agg(
            selected_gene_count=("selected", "sum"),
            effective_gene_count=("sparse_attention_weight", lambda x: float(1.0 / np.maximum(np.square(x.to_numpy(dtype=float)).sum(), 1e-12))),
            max_attention_weight=("sparse_attention_weight", "max"),
            attention_entropy=("sparse_attention_weight", lambda x: float(-(x.to_numpy(dtype=float) * np.log(np.maximum(x.to_numpy(dtype=float), 1e-12))).sum())),
        )
    )
    region_patient = per_seed_region.groupby(["subject_id", "IDH_label", "region"], as_index=False).mean(numeric_only=True)
    metric_rows = []
    for region, frame in region_patient.groupby("region"):
        group_labels = frame["IDH_label"].to_numpy(dtype=int)
        for metric in ("selected_gene_count", "effective_gene_count", "max_attention_weight", "attention_entropy"):
            metric_values = frame[metric].to_numpy(dtype=float).reshape(-1, 1)
            p_value = permutation_p_values(metric_values, group_labels, args.permutations, rng)[0]
            metric_rows.append({
                "region": region,
                "metric": metric,
                "n_wildtype": int((group_labels == 0).sum()),
                "n_mutant": int((group_labels == 1).sum()),
                "wildtype_mean": float(metric_values[group_labels == 0].mean()),
                "mutant_mean": float(metric_values[group_labels == 1].mean()),
                "difference_mutant_minus_wildtype": float(metric_values[group_labels == 1].mean() - metric_values[group_labels == 0].mean()),
                "permutation_p": p_value,
            })
    region_stats = pd.DataFrame(metric_rows)
    region_stats["fdr_q"] = benjamini_hochberg(region_stats["permutation_p"].to_numpy())
    region_stats = region_stats.sort_values(["fdr_q", "permutation_p"])
    region_stats.to_csv(args.output / "region_level_group_comparison.csv", index=False)
    summary = {
        "method": args.method,
        "subjects": int(len(labels)),
        "wildtype_subjects": int((labels == 0).sum()),
        "mutant_subjects": int((labels == 1).sum()),
        "seeds_averaged_per_subject": int(raw["seed"].nunique()),
        "seed_fold_stability_units": int(len(unit_deltas)),
        "permutations": args.permutations,
        "stable_pair_selection_frequency_minimum": args.stable_min_selection_frequency,
        "stable_pair_seed_selection_frequency_std_maximum": args.stable_max_seed_selection_std,
        "stable_region_gene_pairs": int(len(stable)),
        "significant_weight_pairs_fdr_005": int((stats["weight_fdr_q"] <= 0.05).sum()),
        "significant_selection_pairs_fdr_005": int((stats["selection_fdr_q"] <= 0.05).sum()),
        "significant_restricted_weight_pairs_fdr_005": int((restricted["restricted_weight_fdr_q"] <= 0.05).sum()),
        "significant_region_level_tests_fdr_005": int((region_stats["fdr_q"] <= 0.05).sum()),
    }
    pd.Series(summary).to_json(args.output / "analysis_summary.json", indent=2)
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
