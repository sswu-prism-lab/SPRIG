import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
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


def metrics(y_true, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, prob)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def best_threshold(y_true, prob):
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        row = metrics(y_true, prob, threshold)
        key = (row["balanced_accuracy"], row["f1"], row["specificity"])
        if best is None or key > best[0]:
            best = (key, threshold, row)
    return float(best[1]), best[2]


def run_experiment(name, x, y, subjects, seeds, output_dir):
    all_preds = []
    seed_metrics = []
    for seed in seeds:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        fold_metrics = []
        for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y), start=1):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
            inner_train_pos, val_pos = next(inner.split(x[train_idx], y[train_idx]))
            fit_idx = train_idx[inner_train_pos]
            val_idx = train_idx[val_pos]

            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    class_weight="balanced",
                    solver="liblinear",
                    C=0.2,
                    max_iter=2000,
                    random_state=seed,
                ),
            )
            model.fit(x[fit_idx], y[fit_idx])
            val_prob = model.predict_proba(x[val_idx])[:, 1]
            threshold, val_metric = best_threshold(y[val_idx], val_prob)
            prob = model.predict_proba(x[test_idx])[:, 1]
            row = metrics(y[test_idx], prob, threshold)
            row.update({"experiment": name, "seed": int(seed), "fold": int(fold), "val_threshold": threshold})
            fold_metrics.append(row)
            for subject, label, p in zip(subjects[test_idx], y[test_idx], prob):
                all_preds.append({
                    "experiment": name,
                    "seed": int(seed),
                    "fold": int(fold),
                    "subject_id": subject,
                    "IDH_label": int(label),
                    "prob_IDH_1": float(p),
                    "threshold": float(threshold),
                    "pred": int(p >= threshold),
                })
        fold_df = pd.DataFrame(fold_metrics)
        mean = fold_df.drop(columns=["experiment", "seed", "fold"]).mean(numeric_only=True).to_dict()
        mean.update({"experiment": name, "seed": int(seed)})
        seed_metrics.append(mean)

    metrics_df = pd.DataFrame(seed_metrics)
    preds_df = pd.DataFrame(all_preds)
    metrics_df.to_csv(output_dir / f"{name}_seed_metrics.csv", index=False)
    preds_df.to_csv(output_dir / f"{name}_predictions.csv", index=False)
    summary = {
        "experiment": name,
        "seeds": [int(s) for s in seeds],
        "mean": metrics_df.drop(columns=["experiment", "seed"]).mean(numeric_only=True).to_dict(),
        "std": metrics_df.drop(columns=["experiment", "seed"]).std(numeric_only=True).to_dict(),
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-nodes-dir", default="outputs/mri_nodes_5node_morph_stable_best")
    parser.add_argument("--output", default="outputs/tabular_baselines")
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    feature_columns = [c for c in manifest.columns if c not in METADATA_COLUMNS]
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    subjects = manifest["subject_id"].to_numpy()
    x_genomic = manifest[feature_columns].to_numpy(dtype=np.float32)
    x_mri = flatten_mri_nodes(manifest, Path(args.mri_nodes_dir))
    x_combined = np.concatenate([x_genomic, x_mri], axis=1)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    summaries = [
        run_experiment("genomic_only_lr", x_genomic, y, subjects, seeds, output_dir),
        run_experiment("mri_only_lr", x_mri, y, subjects, seeds, output_dir),
        run_experiment("combined_lr", x_combined, y, subjects, seeds, output_dir),
    ]
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)
    rows = []
    for summary in summaries:
        rows.append({"experiment": summary["experiment"], **summary["mean"]})
    pd.DataFrame(rows).to_csv(output_dir / "summary.csv", index=False)
    print(json.dumps(summaries, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
