"""Tests for model complexity and single-patient CPU latency benchmarking."""

import pandas as pd

from sprig import cli
from sprig.analysis.complexity import analytical_hgt_parameters, benchmark_complexity


def test_sprig_top5_parameter_count_and_interaction_reduction():
    table = benchmark_complexity(num_genes=116, mri_dim=512, hidden_dim=64, warmup=2, runs=5).set_index("model")
    assert table.loc["sprig_top5", "trainable_parameters"] == 178_528
    assert table.loc["sprig_adaptive", "trainable_parameters"] == 186_849
    assert table.loc["sprig_top5", "active_pairs_per_patient"] == 15.0
    assert table.loc["sprig_top5", "interaction_reduction_pct"] == 95.7
    assert table.loc["hybrid_A", "trainable_parameters"] > table.loc["sprig_top5", "trainable_parameters"]
    assert table.loc["hybrid_B", "trainable_parameters"] > table.loc["sprig_top5", "trainable_parameters"]
    assert table.loc["sprig_top5", "cpu_latency_ms"] > 0.0


def test_analytical_hgt_parameters_match_paper_values():
    assert analytical_hgt_parameters(num_genes=116, gated=False) == 93_844
    assert analytical_hgt_parameters(num_genes=116, gated=True) == 102_165


def test_complexity_cli_writes_csv(data_files, tmp_path):
    manifest, _ = data_files
    cli.main(["complexity", "--manifest", str(manifest), "--runs", "3", "--warmup", "1", "--output", str(tmp_path)])
    out = pd.read_csv(tmp_path / "complexity.csv")
    assert len(out) == 11
    assert "sprig_top5" in set(out["model"])
