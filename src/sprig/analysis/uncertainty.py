"""Monte Carlo dropout uncertainty separation and selective prediction (risk-coverage) analysis."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score

DEFAULT_COVERAGES = (1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70)


def _normalize_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Accept both ``sprig train --mc-passes`` output and combined ``mc_dropout_oof.csv`` exports."""
    frame = table.copy()
    if "experiment" not in frame.columns and "model" in frame.columns:
        frame = frame.rename(columns={"model": "experiment"})
    if "IDH_label" not in frame.columns and "y" in frame.columns:
        frame = frame.rename(columns={"y": "IDH_label"})
    required = {"experiment", "seed", "fold", "subject_id", "IDH_label", "prob_det", "prob_mc", "pred_mc", "var_mc"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"MC predictions table is missing columns: {sorted(missing)}")
    if "ent_mc" not in frame.columns:
        clipped = np.clip(frame["prob_mc"].to_numpy(dtype=float), 1e-7, 1.0 - 1e-7)
        frame["ent_mc"] = -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))
    return frame


def load_mc_predictions(source: Path) -> dict[str, pd.DataFrame]:
    """Load MC predictions from a CSV file or from all ``mc_predictions.csv`` below a run directory."""
    if source.is_file():
        table = pd.read_csv(source)
    else:
        paths = sorted(source.rglob("mc_predictions.csv"))
        if not paths:
            raise FileNotFoundError(f"No mc_predictions.csv below {source}")
        table = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    table = _normalize_columns(table)
    models = {}
    for experiment, rows in table.groupby("experiment", sort=False):
        rows = rows.set_index(["seed", "subject_id"]).sort_index()
        if not rows.index.is_unique:
            raise ValueError(f"{experiment} occurs more than once in {source}")
        models[experiment] = rows.reset_index()
    return models


def _seed_mean_sd(rows: pd.DataFrame, metric) -> tuple[float, float]:
    seed_values = [
        float(np.mean([metric(fold) for _, fold in group.groupby("fold")]))
        for _, group in rows.groupby("seed")
    ]
    return float(np.mean(seed_values)), float(np.std(seed_values, ddof=1)) if len(seed_values) > 1 else 0.0


def _separation(values: pd.Series, correct: pd.Series) -> dict[str, float | int]:
    ok = values[correct == 1].to_numpy(dtype=float)
    err = values[correct == 0].to_numpy(dtype=float)
    if len(ok) == 0 or len(err) == 0:
        return {
            "correct_mean": float(ok.mean()) if len(ok) else math.nan,
            "error_mean": float(err.mean()) if len(err) else math.nan,
            "ratio": math.nan,
            "p_value": math.nan,
            "n_correct": len(ok),
            "n_error": len(err),
        }
    _, p_value = mannwhitneyu(err, ok, alternative="greater")
    ratio = float(err.mean() / ok.mean()) if ok.mean() > 0 else math.nan
    return {
        "correct_mean": float(ok.mean()),
        "error_mean": float(err.mean()),
        "ratio": ratio,
        "p_value": float(p_value),
        "n_correct": len(ok),
        "n_error": len(err),
    }


def patient_ensemble(rows: pd.DataFrame) -> pd.DataFrame:
    """Average probabilities and uncertainty scores across seeds per patient."""
    return (
        rows.groupby("subject_id", as_index=False)
        .agg(
            IDH_label=("IDH_label", "first"),
            prob_det=("prob_det", "mean"),
            prob_mc=("prob_mc", "mean"),
            var_mc=("var_mc", "mean"),
            ent_mc=("ent_mc", "mean"),
            pred_mc=("pred_mc", lambda s: int(s.mean() >= 0.5)),
        )
        .sort_values("subject_id")
        .reset_index(drop=True)
    )


def uncertainty_summary(models: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summary table of MC discrimination, calibration, and correct-vs-error uncertainty separation."""
    summary_rows = []
    for experiment, rows in models.items():
        det_auc, det_auc_sd = _seed_mean_sd(
            rows, lambda g: roc_auc_score(g["IDH_label"], g["prob_det"]) if g["IDH_label"].nunique() == 2 else math.nan
        )
        mc_auc, mc_auc_sd = _seed_mean_sd(
            rows, lambda g: roc_auc_score(g["IDH_label"], g["prob_mc"]) if g["IDH_label"].nunique() == 2 else math.nan
        )
        mc_acc, mc_acc_sd = _seed_mean_sd(rows, lambda g: accuracy_score(g["IDH_label"], g["pred_mc"]))
        mc_ba, mc_ba_sd = _seed_mean_sd(rows, lambda g: balanced_accuracy_score(g["IDH_label"], g["pred_mc"]))
        mc_f1, mc_f1_sd = _seed_mean_sd(rows, lambda g: f1_score(g["IDH_label"], g["pred_mc"], zero_division=0))

        oof_correct = (rows["pred_mc"] == rows["IDH_label"]).astype(int)
        oof_var = _separation(rows["var_mc"], oof_correct)
        oof_ent = _separation(rows["ent_mc"], oof_correct)

        patients = patient_ensemble(rows)
        pat_correct = (patients["pred_mc"] == patients["IDH_label"]).astype(int)
        pat_var = _separation(patients["var_mc"], pat_correct)
        pat_ent = _separation(patients["ent_mc"], pat_correct)
        ens_auc_det = (
            float(roc_auc_score(patients["IDH_label"], patients["prob_det"]))
            if patients["IDH_label"].nunique() == 2
            else math.nan
        )
        ens_auc_mc = (
            float(roc_auc_score(patients["IDH_label"], patients["prob_mc"]))
            if patients["IDH_label"].nunique() == 2
            else math.nan
        )

        summary_rows.append(
            {
                "model": experiment,
                "det_auc_mean": det_auc,
                "det_auc_sd": det_auc_sd,
                "mc_auc_mean": mc_auc,
                "mc_auc_sd": mc_auc_sd,
                "mc_accuracy_mean": mc_acc,
                "mc_accuracy_sd": mc_acc_sd,
                "mc_balanced_accuracy_mean": mc_ba,
                "mc_balanced_accuracy_sd": mc_ba_sd,
                "mc_f1_mean": mc_f1,
                "mc_f1_sd": mc_f1_sd,
                "ensemble_auc_det": ens_auc_det,
                "ensemble_auc_mc": ens_auc_mc,
                "brier_det": float(brier_score_loss(patients["IDH_label"], patients["prob_det"])),
                "brier_mc": float(brier_score_loss(patients["IDH_label"], patients["prob_mc"])),
                "oof_var_correct": oof_var["correct_mean"],
                "oof_var_error": oof_var["error_mean"],
                "oof_var_ratio": oof_var["ratio"],
                "oof_var_p": oof_var["p_value"],
                "oof_n_correct": oof_var["n_correct"],
                "oof_n_error": oof_var["n_error"],
                "oof_ent_correct": oof_ent["correct_mean"],
                "oof_ent_error": oof_ent["error_mean"],
                "oof_ent_ratio": oof_ent["ratio"],
                "oof_ent_p": oof_ent["p_value"],
                "patient_var_correct": pat_var["correct_mean"],
                "patient_var_error": pat_var["error_mean"],
                "patient_var_ratio": pat_var["ratio"],
                "patient_var_p": pat_var["p_value"],
                "patient_ent_correct": pat_ent["correct_mean"],
                "patient_ent_error": pat_ent["error_mean"],
                "patient_ent_ratio": pat_ent["ratio"],
                "patient_ent_p": pat_ent["p_value"],
            }
        )
    return pd.DataFrame(summary_rows).set_index("model")


def risk_coverage_curve(
    models: dict[str, pd.DataFrame],
    coverages: tuple[float, ...] = DEFAULT_COVERAGES,
) -> pd.DataFrame:
    """Selective prediction metrics when deferring the most uncertain patients."""
    curve_rows = []
    for experiment, rows in models.items():
        patients = patient_ensemble(rows)
        for score_name in ("var_mc", "ent_mc"):
            ordered = patients.sort_values(score_name, ascending=True).reset_index(drop=True)
            for coverage in coverages:
                n_keep = max(2, int(round(coverage * len(ordered))))
                retained = ordered.iloc[:n_keep]
                auc = (
                    float(roc_auc_score(retained["IDH_label"], retained["prob_mc"]))
                    if retained["IDH_label"].nunique() == 2
                    else math.nan
                )
                curve_rows.append(
                    {
                        "model": experiment,
                        "uncertainty_metric": score_name,
                        "coverage": float(coverage),
                        "n_patients": n_keep,
                        "accuracy": float(accuracy_score(retained["IDH_label"], retained["pred_mc"])),
                        "f1": float(f1_score(retained["IDH_label"], retained["pred_mc"], zero_division=0)),
                        "ensemble_auc": auc,
                        "errors": int((retained["pred_mc"] != retained["IDH_label"]).sum()),
                    }
                )
    return pd.DataFrame(curve_rows)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-root", type=Path, help="directory containing mc_predictions.csv files")
    source.add_argument("--input", type=Path, help="single combined MC predictions CSV file")
    parser.add_argument("--output", type=Path, help="default: RUN_ROOT/uncertainty or INPUT_DIR/uncertainty")


def run(args: argparse.Namespace) -> None:
    """Evaluate Monte Carlo dropout uncertainty separation and selective prediction."""
    source = args.run_root or args.input
    models = load_mc_predictions(source)
    summary = uncertainty_summary(models)
    curve = risk_coverage_curve(models)

    default_out = (args.run_root / "uncertainty") if args.run_root else (args.input.parent / "uncertainty")
    output = args.output or default_out
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "mc_summary.csv")
    curve.to_csv(output / "risk_coverage.csv", index=False)

    shown = ["mc_auc_mean", "brier_mc", "oof_var_ratio", "oof_var_p", "ensemble_auc_mc"]
    print(summary[shown].round(4).to_string())
