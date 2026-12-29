"""Per-patient region-gene interaction maps: collection from trained models and summary tables.

``collect_*`` returns one row per test patient, region, and gene. ``analyze_*`` writes the raw rows
and their summaries. All tables describe the model and none compares the IDH groups.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data import REGIONS
from ..training import unpack
from .heatmap import save_region_gene_heatmaps

REPORTED = 20  # number of interactions in the "top" tables


# --------------------------------------------------------------------------------------- collection


def _descending_rank(values: np.ndarray) -> np.ndarray:
    """1 for the largest value along the last axis."""
    order = np.argsort(values, axis=-1)[..., ::-1]
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(1, values.shape[-1] + 1), order.shape), axis=-1)
    return ranks


def _widen(values: np.ndarray) -> np.ndarray:
    """float32 to float64, so that averages over many rows are exact."""
    return values.astype(float) if values.dtype.kind == "f" else values


@torch.no_grad()
def _collect(model, loader, genes: list[str], device, to_columns) -> pd.DataFrame:
    """Run the model once and flatten its (patient, region, gene) maps. ``to_columns`` names them."""
    model.eval()
    frames = []
    for batch in loader:
        inputs, labels, subjects = unpack(batch, device)
        logits, details = model(*inputs, return_details=True)
        probability = logits.softmax(dim=-1)[:, 1].cpu().numpy().astype(float)
        maps = to_columns({name: value.cpu().numpy() for name, value in details.items()})
        shape = (len(subjects), len(REGIONS), len(genes))
        patient, region, gene = (index.ravel() for index in np.indices(shape))
        frames.append(
            pd.DataFrame(
                {
                    "subject_id": np.asarray(subjects, dtype=object)[patient],
                    "IDH_label": labels.cpu().numpy()[patient],
                    "prob_IDH_1": probability[patient],
                    "region": np.asarray(REGIONS, dtype=object)[region],
                    "gene": np.asarray(genes, dtype=object)[gene],
                    "value": batch["gene_raw"].numpy().astype(float)[patient, gene],
                    **{name: _widen(values).ravel() for name, values in maps.items()},
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def keep_random_state(collect):
    """The same collection, but without advancing PyTorch's global generator."""

    def isolated(model, loader, genes, device):
        with torch.random.fork_rng():
            return collect(model, loader, genes, device)

    return isolated


def collect_selection(model, loader, genes, device) -> pd.DataFrame:
    return _collect(
        model,
        loader,
        genes,
        device,
        lambda maps: {
            "compatibility_score": maps["score"],
            "interaction_weight": maps["weight"],
            "selected": maps["selected"],
            "rank": _descending_rank(maps["score"]),
        },
    )


def collect_gated(model, loader, genes, device) -> pd.DataFrame:
    return _collect(
        model,
        loader,
        genes,
        device,
        lambda maps: {
            "compatibility_score": maps["score"],
            "attention_score": maps["attention"],
            "gate_score": maps["gate"],
            "final_interaction_score": maps["weight"],
            "selected_gate_gt_05": maps["gate"] > 0.5,
            "selected_gate_gt_07": maps["gate"] > 0.7,
            "rank_by_final": _descending_rank(maps["weight"]),
        },
    )


def collect_anchor(model, loader, genes, device) -> pd.DataFrame:
    return _collect(
        model,
        loader,
        genes,
        device,
        lambda maps: {
            "interaction_weight": maps["weight"],
            "mri_gate": maps["region_gate"],
            "gene_gate": maps["gene_gate"],
        },
    )


@torch.no_grad()
def collect_edge_gates(model, loader, genes, device) -> pd.DataFrame:
    """HGT with selected edges: gate of every altered gene of a patient, averaged over its three edges."""
    model.eval()
    frames = []
    for batch in loader:
        batch = batch.to(device)
        _, gates = model(batch, return_edge_gates=True)
        source = batch["gene", "to", "mri"].edge_index[0]
        patient = batch["gene"].batch[source].cpu().numpy()
        frames.append(
            pd.DataFrame(
                {
                    "patient_id": np.asarray(batch.subject_id, dtype=object)[patient],
                    "gene": np.asarray(genes, dtype=object)[source.cpu().numpy() - patient * len(genes)],
                    "edge_weight": gates["gene", "to", "mri"].cpu().numpy().astype(float),
                }
            )
        )
    edges = pd.concat(frames, ignore_index=True)
    return edges.groupby(["patient_id", "gene"], as_index=False, sort=False)["edge_weight"].mean()


# ----------------------------------------------------------------------------------------- analysis


def _rank_within(frame: pd.DataFrame, groups: list[str], column: str) -> pd.Series:
    return frame.groupby(groups)[column].rank(method="first", ascending=False).astype(int)


def _write(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def _write_heatmap(rows: pd.DataFrame, weight: str, output: Path) -> None:
    mean = rows.groupby(["experiment", "region", "gene"], as_index=False)[weight].mean()
    table = mean.pivot(index=["experiment", "region"], columns="gene", values=weight)
    table.to_csv(output / "interaction_heatmap.csv")
    save_region_gene_heatmaps(table, output / "interaction_heatmap.png", f"Mean {weight}")


def analyze_selection(rows: pd.DataFrame, output: Path) -> None:
    """Pooled means of every pair. ``sprig selection`` compares seeds, folds, and random selection."""
    _write(rows, output / "interaction_maps.csv")
    pair = ["experiment", "region", "gene"]
    rankings = rows.groupby(pair, as_index=False).agg(
        mean_interaction=("interaction_weight", "mean"),
        mean_compatibility=("compatibility_score", "mean"),
        selection_frequency=("selected", "mean"),
        mean_value=("value", "mean"),
    )
    rankings["rank_by_interaction"] = _rank_within(rankings, ["experiment", "region"], "mean_interaction")
    rankings["rank_by_selection"] = _rank_within(rankings, ["experiment", "region"], "selection_frequency")
    _write(rankings.sort_values(["experiment", "region", "rank_by_interaction"]), output / "region_gene_rankings.csv")
    _write_heatmap(rows, "interaction_weight", output)


def analyze_gated(rows: pd.DataFrame, output: Path) -> None:
    _write(rows, output / "adaptive_gate_scores.csv")
    gate = {"gate_mean": ("gate_score", "mean"), "gate_std": ("gate_score", "std")}
    scores = {
        "attention_mean": ("attention_score", "mean"),
        "final_interaction_mean": ("final_interaction_score", "mean"),
    }
    by_region = rows.groupby(["experiment", "region"], as_index=False).agg(
        **gate,
        gate_min=("gate_score", "min"),
        gate_max=("gate_score", "max"),
        **scores,
        active_gt_05_rate=("selected_gate_gt_05", "mean"),
        active_gt_07_rate=("selected_gate_gt_07", "mean"),
    )
    _write(by_region, output / "gate_distribution_by_region.csv")
    by_patient = rows.groupby(["experiment", "seed", "fold", "subject_id", "region"], as_index=False).agg(
        active_genes_gt_05=("selected_gate_gt_05", "sum"), active_genes_gt_07=("selected_gate_gt_07", "sum"), **gate
    )
    _write(by_patient, output / "gate_selection_counts.csv")
    by_pair = rows.groupby(["experiment", "region", "gene"], as_index=False).agg(
        selection_frequency_gt_05=("selected_gate_gt_05", "mean"),
        selection_frequency_gt_07=("selected_gate_gt_07", "mean"),
        **gate,
        **scores,
        mean_value=("value", "mean"),
    )
    _write(
        by_pair.sort_values(["experiment", "region", "gate_mean"], ascending=[True, True, False]),
        output / "gene_selection_frequency.csv",
    )
    _write_heatmap(rows, "final_interaction_score", output)


def analyze_anchor(rows: pd.DataFrame, output: Path) -> None:
    _write(rows, output / "interaction_maps.csv")
    for groups, name in ((["experiment", "seed", "fold"], "by_fold"), (["experiment"], "overall")):
        top = rows.groupby([*groups, "region", "gene"], as_index=False).agg(
            mean_interaction=("interaction_weight", "mean"), mean_value=("value", "mean")
        )
        top["rank"] = _rank_within(top, groups, "mean_interaction")
        _write(top[top["rank"] <= REPORTED].sort_values([*groups, "rank"]), output / f"top_interactions_{name}.csv")
    _write_heatmap(rows, "interaction_weight", output)

    # A gate belongs to one node of a patient and is repeated over the nodes of the other modality.
    node = ["experiment", "seed", "fold", "subject_id"]
    gates = pd.concat(
        rows.drop_duplicates([*node, column])
        .rename(columns={column: "node", value: "gate_value"})
        .assign(node_type=node_type)[[*node, "node_type", "node", "gate_value"]]
        for node_type, column, value in (("mri", "region", "mri_gate"), ("gene", "gene", "gene_gate"))
    )
    summary = gates.groupby(["experiment", "node_type", "node"], as_index=False).agg(
        mean_gate=("gate_value", "mean"), std_gate=("gate_value", "std"), count=("gate_value", "size")
    )
    _write(
        summary.sort_values(["experiment", "node_type", "mean_gate"], ascending=[True, True, False]),
        output / "gate_summary_by_node.csv",
    )


def analyze_edge_gates(rows: pd.DataFrame, output: Path) -> None:
    _write(rows, output / "edge_weights.csv")
    for groups, name in ((["seed", "fold"], "by_fold"), ([], "overall")):
        top = rows.groupby([*groups, "gene"], as_index=False).agg(
            mean_edge_weight=("edge_weight", "mean"), edge_count=("edge_weight", "size")
        )
        top["rank"] = (
            _rank_within(top, groups, "mean_edge_weight")
            if groups
            else top["mean_edge_weight"].rank(method="first", ascending=False).astype(int)
        )
        _write(top[top["rank"] <= REPORTED].sort_values([*groups, "rank"]), output / f"top20_edge_weights_{name}.csv")
