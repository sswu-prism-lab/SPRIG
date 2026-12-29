from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


METADATA_COLUMNS = {
    "subject_id",
    "cohort",
    "subject_dir",
    "flair",
    "t1",
    "t1ce",
    "t2",
    "IDH_label",
}


def flatten_mri_nodes(manifest: pd.DataFrame, mri_nodes_dir: Path) -> np.ndarray:
    arrays = []
    for subject_id in manifest["subject_id"]:
        arrays.append(np.load(mri_nodes_dir / f"{subject_id}.npy").astype(np.float32).reshape(-1))
    return np.stack(arrays)


def mri_feature_names(mri_nodes_dir: Path) -> list[str]:
    config = json.loads((mri_nodes_dir / "feature_names.json").read_text(encoding="utf-8"))
    regions = config["regions"]
    features = config["features"]
    return [f"{region}::{feature}" for region in regions for feature in features]


def category(feature_name: str) -> str:
    feature = feature_name.split("::", 1)[1] if "::" in feature_name else feature_name
    if feature == "volume_fraction" or "volume_ratio" in feature:
        return "volume_ratio"
    if feature.startswith(("centroid_", "bbox_", "distance_")):
        return "morphology"
    if "boundary" in feature or "inner" in feature:
        return "subregion_boundary_inner"
    if "top10" in feature or "top25" in feature or "p90_minus" in feature or feature.endswith("_max"):
        return "attention_high_intensity"
    if "minus_whole" in feature or "minus_tumor_core" in feature or "over_whole" in feature or "over_tumor_core" in feature:
        return "cross_region_contrast"
    return "basic_intensity"


def fit_lr(x: np.ndarray, y: np.ndarray, seed: int):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            C=0.2,
            max_iter=3000,
            random_state=seed,
        ),
    )
    model.fit(x, y)
    return model


def coef_table(model, names: list[str], source: str) -> pd.DataFrame:
    coefs = model.named_steps["logisticregression"].coef_[0]
    rows = []
    for name, coef in zip(names, coefs):
        region = name.split("::", 1)[0] if "::" in name else "genomic"
        rows.append(
            {
                "source": source,
                "feature": name,
                "region": region,
                "category": category(name) if source == "mri" else "genomic",
                "coef": float(coef),
                "abs_coef": float(abs(coef)),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_coef", ascending=False)


def univariate_auc_table(x: np.ndarray, y: np.ndarray, names: list[str]) -> pd.DataFrame:
    rows = []
    for i, name in enumerate(names):
        values = x[:, i]
        if np.nanstd(values) < 1e-8:
            auc = 0.5
        else:
            auc = roc_auc_score(y, values)
            auc = max(float(auc), float(1.0 - auc))
        rows.append({"feature": name, "univariate_auc_abs_direction": auc})
    return pd.DataFrame(rows).sort_values("univariate_auc_abs_direction", ascending=False)


def grouped_importance(table: pd.DataFrame) -> pd.DataFrame:
    return (
        table.groupby(["source", "region", "category"], as_index=False)
        .agg(abs_coef_sum=("abs_coef", "sum"), abs_coef_mean=("abs_coef", "mean"), n_features=("feature", "count"))
        .sort_values("abs_coef_sum", ascending=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-nodes-dir", default="outputs/mri_nodes_5node_attention_stable_best")
    parser.add_argument("--output", default="outputs/feature_importance_5node_attention")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--permutation-repeats", type=int, default=20)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    genomic_columns = [c for c in manifest.columns if c not in METADATA_COLUMNS]
    x_genomic = manifest[genomic_columns].to_numpy(dtype=np.float32)
    x_mri = flatten_mri_nodes(manifest, Path(args.mri_nodes_dir))
    mri_names = mri_feature_names(Path(args.mri_nodes_dir))
    x_combined = np.concatenate([x_genomic, x_mri], axis=1)
    combined_names = [f"genomic::{name}" for name in genomic_columns] + mri_names

    mri_model = fit_lr(x_mri, y, args.seed)
    combined_model = fit_lr(x_combined, y, args.seed)

    mri_coef = coef_table(mri_model, mri_names, "mri")
    combined_coef = coef_table(combined_model, combined_names, "combined")
    mri_auc = univariate_auc_table(x_mri, y, mri_names)
    mri_coef = mri_coef.merge(mri_auc, on="feature", how="left")

    mri_perm = permutation_importance(
        mri_model,
        x_mri,
        y,
        scoring="balanced_accuracy",
        n_repeats=args.permutation_repeats,
        random_state=args.seed,
        n_jobs=1,
    )
    mri_perm_df = pd.DataFrame(
        {
            "feature": mri_names,
            "permutation_balanced_accuracy_mean": mri_perm.importances_mean,
            "permutation_balanced_accuracy_std": mri_perm.importances_std,
        }
    ).sort_values("permutation_balanced_accuracy_mean", ascending=False)

    mri_coef.to_csv(output_dir / "mri_lr_coefficients.csv", index=False)
    combined_coef.to_csv(output_dir / "combined_lr_coefficients.csv", index=False)
    grouped_importance(mri_coef).to_csv(output_dir / "mri_grouped_importance.csv", index=False)
    mri_perm_df.to_csv(output_dir / "mri_permutation_importance.csv", index=False)

    top = (
        mri_coef.merge(mri_perm_df, on="feature", how="left")
        .sort_values(["permutation_balanced_accuracy_mean", "abs_coef"], ascending=False)
        .head(25)
    )
    top.to_csv(output_dir / "top_mri_features.csv", index=False)
    print(top[["feature", "category", "coef", "abs_coef", "univariate_auc_abs_direction", "permutation_balanced_accuracy_mean"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
