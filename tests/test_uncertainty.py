"""Tests for Monte Carlo dropout inference, uncertainty separation, and selective prediction."""

import numpy as np
import pandas as pd
import pytest
import torch

from sprig import cli
from sprig.experiments.neural import _loaders
from sprig.models import TopKSprig
from sprig.splits import cross_validation
from sprig.training import predict_mc, set_seed


def test_predict_mc_preserves_global_rng_and_outputs_valid_statistics(cohort):
    set_seed(0)
    split = next(cross_validation(cohort.labels, 0))
    _, _, test_loader = _loaders(cohort, split, 8, None)
    model = TopKSprig(len(cohort.genes), k=5, mri_dim=cohort.mri.shape[-1], dropout=0.45)

    state_before = torch.get_rng_state()
    labels, mean, var, ent, subjects = predict_mc(model, test_loader, torch.device("cpu"), passes=10, seed=42)
    state_after = torch.get_rng_state()

    assert torch.equal(state_before, state_after)
    assert len(labels) == len(mean) == len(var) == len(ent) == len(subjects) == len(split.test)
    assert np.all((mean >= 0.0) & (mean <= 1.0))
    assert np.all(var >= 0.0)
    assert np.all(ent >= 0.0)
    assert np.any(var > 0.0)


def test_mc_passes_flag_does_not_alter_deterministic_predictions(data_files, tmp_path):
    manifest, features = data_files
    base = [
        "--manifest", str(manifest), "--mri-features", str(features),
        "--seeds", "1", "--k-values", "5", "--epochs", "2", "--patience", "1",
    ]
    out0, out_mc = tmp_path / "no_mc", tmp_path / "with_mc"
    cli.main(["train", "topk", *base, "--mc-passes", "0", "--output", str(out0)])
    cli.main(["train", "topk", *base, "--mc-passes", "5", "--output", str(out_mc)])

    pd.testing.assert_frame_equal(pd.read_csv(out0 / "predictions.csv"), pd.read_csv(out_mc / "predictions.csv"))
    mc_df = pd.read_csv(out_mc / "mc_predictions.csv")
    assert len(mc_df) == 40
    assert {"prob_mc", "var_mc", "ent_mc", "pred_mc"} <= set(mc_df.columns)


def test_uncertainty_summary_and_risk_coverage_detect_higher_error_variance(tmp_path):
    rows = []
    for seed in (1, 2):
        for i in range(20):
            label = int(i >= 6)
            is_err = i < 4
            prob = 0.7 if (label == 0 and is_err) else (0.3 if (label == 1 and is_err) else (0.9 if label == 1 else 0.1))
            var = 0.025 + 0.001 * i if is_err else 0.002 + 0.0001 * i
            rows.append(
                {
                    "experiment": "sprig_top5",
                    "seed": seed,
                    "fold": i % 2,
                    "subject_id": f"P{i:02d}",
                    "IDH_label": label,
                    "prob_det": prob,
                    "pred_det": int(prob >= 0.5),
                    "prob_mc": prob,
                    "pred_mc": int(prob >= 0.5),
                    "var_mc": var,
                }
            )
    pd.DataFrame(rows).to_csv(tmp_path / "mc_predictions.csv", index=False)

    cli.main(["uncertainty", "--run-root", str(tmp_path)])
    summary = pd.read_csv(tmp_path / "uncertainty/mc_summary.csv", index_col="model")
    curve = pd.read_csv(tmp_path / "uncertainty/risk_coverage.csv")

    assert summary.loc["sprig_top5", "oof_var_ratio"] > 5.0
    assert summary.loc["sprig_top5", "oof_var_p"] < 1e-3
    var_curve = curve[curve["uncertainty_metric"] == "var_mc"].set_index("coverage")
    assert var_curve.loc[0.80, "errors"] == 0
    assert var_curve.loc[0.80, "accuracy"] == pytest.approx(1.0)
