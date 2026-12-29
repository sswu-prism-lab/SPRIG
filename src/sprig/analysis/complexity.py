"""Model complexity, active cross-modal interaction counts, and single-patient CPU latency benchmark."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data import REGIONS, genomic_feature_columns
from ..models import AnchorNet, GatedSprig, SparseSprig, TopKSprig


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def analytical_hgt_parameters(
    num_genes: int,
    gated: bool,
    mri_dim: int = 512,
    projection_dim: int = 64,
    gene_embedding_dim: int = 32,
    hidden_dim: int = 64,
    heads: int = 4,
    layers: int = 1,
) -> int:
    """Exact parameter count of ``HGTClassifier`` without requiring PyTorch Geometric."""
    region_project = 2 * mri_dim + (mri_dim * projection_dim + projection_dim)
    region_in = projection_dim * hidden_dim + hidden_dim
    gene_embedding = num_genes * gene_embedding_dim
    gene_in = (gene_embedding_dim + 2) * hidden_dim + hidden_dim
    dim_per_head = hidden_dim // heads
    num_node_types, num_edge_types = 2, 4
    kqv_lin = num_node_types * (hidden_dim * (3 * hidden_dim) + 3 * hidden_dim)
    out_lin = num_node_types * (hidden_dim * hidden_dim + hidden_dim)
    k_rel = (heads * num_edge_types) * (dim_per_head * dim_per_head)
    v_rel = (heads * num_edge_types) * (dim_per_head * dim_per_head)
    skip = num_node_types
    p_rel = num_edge_types * heads
    convs = layers * (kqv_lin + out_lin + k_rel + v_rel + skip + p_rel)
    classifier = (2 * hidden_dim * hidden_dim + hidden_dim) + (hidden_dim * 2 + 2)
    edge_gate = ((2 * hidden_dim * hidden_dim + hidden_dim) + (hidden_dim * 1 + 1)) if gated else 0
    return region_project + region_in + gene_embedding + gene_in + convs + classifier + edge_gate


@torch.no_grad()
def measure_cpu_latency_ms(
    model: nn.Module,
    mri: torch.Tensor,
    gene: torch.Tensor,
    warmup: int = 30,
    runs: int = 500,
) -> float:
    """Mean single-patient CPU forward latency in milliseconds."""
    model.eval()
    for _ in range(warmup):
        model(mri, gene)
    start = time.perf_counter()
    for _ in range(runs):
        model(mri, gene)
    elapsed = time.perf_counter() - start
    return elapsed * 1000.0 / runs


def benchmark_complexity(
    num_genes: int = 116,
    mri_dim: int = 512,
    hidden_dim: int = 64,
    gene_embedding_dim: int = 32,
    warmup: int = 30,
    runs: int = 500,
    sparsemax_genes: float = 11.2,
    entmax_genes: float = 78.7,
    hgt_selected_genes: float = 21.86,
) -> pd.DataFrame:
    """Benchmark parameter counts, active region-gene interactions, and CPU latency."""
    num_regions = len(REGIONS)
    total_pairs = float(num_regions * num_genes)
    mri = torch.randn(1, num_regions, mri_dim)
    gene = torch.randn(1, num_genes, 2)

    specs: list[tuple[str, nn.Module, float]] = [
        ("sprig_top5", TopKSprig(num_genes, k=5, mri_dim=mri_dim, gene_embedding_dim=gene_embedding_dim, hidden_dim=hidden_dim), num_regions * 5.0),
        ("sprig_top5_warm_start", TopKSprig(num_genes, k=5, mri_dim=mri_dim, gene_embedding_dim=gene_embedding_dim, hidden_dim=hidden_dim), num_regions * 5.0),
        ("sprig_all", TopKSprig(num_genes, k=None, mri_dim=mri_dim, gene_embedding_dim=gene_embedding_dim, hidden_dim=hidden_dim), total_pairs),
        ("sprig_sparsemax", SparseSprig(num_genes, method="sparsemax", mri_dim=mri_dim, gene_embedding_dim=gene_embedding_dim, hidden_dim=hidden_dim), num_regions * sparsemax_genes),
        ("sprig_entmax15", SparseSprig(num_genes, method="entmax15", mri_dim=mri_dim, gene_embedding_dim=gene_embedding_dim, hidden_dim=hidden_dim), num_regions * entmax_genes),
        ("sprig_adaptive", GatedSprig(num_genes, mri_dim=mri_dim, gene_embedding_dim=gene_embedding_dim, hidden_dim=hidden_dim), total_pairs),
        ("anchor", AnchorNet(num_genes, readout="anchor", mri_dim=mri_dim, gene_embedding_dim=gene_embedding_dim, hidden_dim=hidden_dim), total_pairs),
        ("hybrid_A", AnchorNet(num_genes, readout="A", mri_dim=mri_dim, gene_embedding_dim=gene_embedding_dim, hidden_dim=hidden_dim), total_pairs),
        ("hybrid_B", AnchorNet(num_genes, readout="B", mri_dim=mri_dim, gene_embedding_dim=gene_embedding_dim, hidden_dim=hidden_dim), total_pairs),
    ]

    rows = []
    for name, model, active_pairs in specs:
        params = count_trainable_parameters(model)
        latency = measure_cpu_latency_ms(model, mri, gene, warmup=warmup, runs=runs)
        reduction = 100.0 * (1.0 - active_pairs / total_pairs)
        rows.append(
            {
                "model": name,
                "trainable_parameters": params,
                "active_pairs_per_patient": round(active_pairs, 1),
                "interaction_reduction_pct": round(reduction, 1),
                "cpu_latency_ms": round(latency, 3),
            }
        )

    for name, gated, active_pairs in (
        ("hgt_complete", False, total_pairs),
        ("hgt_selected", True, num_regions * hgt_selected_genes),
    ):
        params = analytical_hgt_parameters(
            num_genes=num_genes,
            gated=gated,
            mri_dim=mri_dim,
            gene_embedding_dim=gene_embedding_dim,
            hidden_dim=hidden_dim,
        )
        latency_val: float = math.nan
        try:
            from torch_geometric.data import HeteroData

            from ..models.hgt import (
                GENE_TO_GENE,
                GENE_TO_REGION,
                REGION_TO_GENE,
                REGION_TO_REGION,
                HGTClassifier,
                _all_pairs,
            )

            hgt = HGTClassifier(
                num_genes=num_genes,
                gated=gated,
                mri_dim=mri_dim,
                gene_embedding_dim=gene_embedding_dim,
                hidden_dim=hidden_dim,
            )
            params = count_trainable_parameters(hgt)
            regions_t = torch.arange(num_regions)
            genes_t = torch.arange(num_genes)
            linked = genes_t[: max(1, round(hgt_selected_genes))] if gated else genes_t
            graph = HeteroData()
            graph["mri"].x = mri[0]
            graph["gene"].x = gene[0]
            graph["gene"].node_id = genes_t
            graph["mri"].batch = torch.zeros(num_regions, dtype=torch.long)
            graph["gene"].batch = torch.zeros(num_genes, dtype=torch.long)
            graph[REGION_TO_GENE].edge_index = _all_pairs(regions_t, linked)
            graph[GENE_TO_REGION].edge_index = _all_pairs(linked, regions_t)
            graph[REGION_TO_REGION].edge_index = _all_pairs(regions_t, regions_t)
            graph[GENE_TO_GENE].edge_index = torch.stack([genes_t, genes_t])
            hgt.eval()
            with torch.no_grad():
                for _ in range(warmup):
                    hgt(graph)
                t0 = time.perf_counter()
                for _ in range(runs):
                    hgt(graph)
                latency_val = round((time.perf_counter() - t0) * 1000.0 / runs, 3)
        except ImportError:
            pass
        reduction = 100.0 * (1.0 - active_pairs / total_pairs)
        rows.append(
            {
                "model": name,
                "trainable_parameters": params,
                "active_pairs_per_patient": round(active_pairs, 1),
                "interaction_reduction_pct": round(reduction, 1),
                "cpu_latency_ms": latency_val,
            }
        )

    return pd.DataFrame(rows)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", type=Path, required=True, help="output directory for complexity.csv")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="optional cohort CSV to derive exact num_genes and HGT-selected density",
    )
    parser.add_argument("--num-genes", type=int, default=116)
    parser.add_argument("--mri-dim", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--runs", type=int, default=500, help="timed CPU forward passes per model")
    parser.add_argument("--warmup", type=int, default=30)


def run(args: argparse.Namespace) -> None:
    """Benchmark trainable parameters, active interactions, and single-patient CPU latency."""
    num_genes = args.num_genes
    hgt_selected_genes = 21.86
    if args.manifest is not None:
        manifest = pd.read_csv(args.manifest)
        genes = genomic_feature_columns(manifest)
        num_genes = len(genes)
        hgt_selected_genes = float((manifest[genes].to_numpy(dtype=np.float32) > 0.5).sum(axis=1).mean())

    table = benchmark_complexity(
        num_genes=num_genes,
        mri_dim=args.mri_dim,
        hidden_dim=args.hidden_dim,
        warmup=args.warmup,
        runs=args.runs,
        hgt_selected_genes=hgt_selected_genes,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "complexity.csv", index=False)
    print(table.to_string(index=False))
