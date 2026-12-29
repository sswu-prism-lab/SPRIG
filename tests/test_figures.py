"""Tests for manuscript figure generation via ``sprig figures``."""

import numpy as np
import pandas as pd

from sprig import cli


def _synthetic_perf(shift: float = 0.0) -> pd.DataFrame:
    models = [
        "sprig_top5",
        "sprig_top5_warm_start",
        "sprig_all",
        "sprig_entmax15",
        "sprig_sparsemax",
        "sprig_adaptive_0p01",
        "hybrid_A",
        "hybrid_B",
        "anchor",
        "hgt_complete",
        "hgt_selected",
        "simple_concat_lr",
        "mri_only_lr",
        "genomic_only_lr",
        "sprig_no_messages",
        "sprig_random5",
        "sprig_all_cut5",
    ]
    rows = []
    for i, name in enumerate(models):
        auc = 0.86 - 0.004 * i + shift
        rows.append(
            {
                "model": name,
                "auc_mean": auc,
                "auc_sd": 0.03,
                "ensemble_auc": min(0.95, auc + 0.01),
                "brier": 0.102 + 0.005 * i,
                "accuracy_mean": 0.85 - 0.005 * i,
                "balanced_accuracy_mean": 0.72 - 0.003 * i,
                "f1_mean": 0.90 - 0.005 * i,
            }
        )
    return pd.DataFrame(rows)


def test_figures_cli_writes_all_manuscript_plots(tmp_path):
    (tmp_path / "main/performance").mkdir(parents=True)
    (tmp_path / "loss_stopping/performance").mkdir(parents=True)
    _synthetic_perf(0.0).to_csv(tmp_path / "main/performance/performance.csv", index=False)
    _synthetic_perf(-0.01).to_csv(tmp_path / "loss_stopping/performance/performance.csv", index=False)

    rng = np.random.default_rng(0)
    mc_rows = []
    for model in ("sprig_top5", "sprig_top5_warm_start", "sprig_all"):
        for seed in (1, 2):
            for i in range(20):
                y = int(i >= 6)
                p = float(np.clip((0.8 if y else 0.2) + rng.normal(0, 0.15), 0.01, 0.99))
                mc_rows.append(
                    {
                        "experiment": model,
                        "seed": seed,
                        "fold": i % 2,
                        "subject_id": f"P{i:02d}",
                        "IDH_label": y,
                        "prob_det": p,
                        "prob_mc": p,
                        "pred_mc": int(p >= 0.5),
                        "var_mc": float(rng.uniform(0.002, 0.02)),
                    }
                )
    (tmp_path / "main/topk").mkdir(parents=True)
    pd.DataFrame(mc_rows).to_csv(tmp_path / "main/topk/mc_predictions.csv", index=False)

    sim_dir = tmp_path / "sim"
    sim_dir.mkdir()
    sim_rows = [
        {"n": 1000, "rho": 1.0, "rep": r, "model": m, "auc": 0.75 + 0.01 * idx, "precision": 0.4, "recall": 0.5}
        for idx, m in enumerate(["Top-5 warm start", "All (Softmax), cut to 5", "All (Softmax)", "Top-5", "Neural concat"])
        for r in range(3)
    ]
    pd.DataFrame(sim_rows).to_csv(sim_dir / "matched_n1000.csv", index=False)

    cli.main(["figures", "--run-root", str(tmp_path), "--simulation-results", str(sim_dir)])
    fig_dir = tmp_path / "figures"
    for stem in ("fig4_brats_main", "fig4_performance", "fig6_warmstart_gains", "fig7_mc_uncertainty"):
        assert (fig_dir / f"{stem}.pdf").exists()
        assert (fig_dir / f"{stem}.png").exists()
