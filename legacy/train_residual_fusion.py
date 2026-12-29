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


def logit(prob):
    prob = np.clip(prob, 1e-6, 1 - 1e-6)
    return np.log(prob / (1 - prob))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def flatten_mri_nodes(manifest: pd.DataFrame, mri_nodes_dir: Path) -> np.ndarray:
    return np.stack([
        np.load(mri_nodes_dir / f"{subject_id}.npy").astype(np.float32).reshape(-1)
        for subject_id in manifest["subject_id"]
    ])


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
    return float(best[1])


def best_alpha_and_threshold(y_true, genomic_prob, mri_prob):
    best = None
    genomic_logit = logit(genomic_prob)
    mri_logit = logit(mri_prob)
    for alpha in np.linspace(-1.0, 1.0, 81):
        prob = sigmoid(genomic_logit + alpha * mri_logit)
        threshold = best_threshold(y_true, prob)
        row = metrics(y_true, prob, threshold)
        key = (row["balanced_accuracy"], row["auc"], row["f1"], row["specificity"])
        if best is None or key > best[0]:
            best = (key, float(alpha), float(threshold), row)
    return best[1], best[2], best[3]


def make_lr(seed, c=0.2):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            C=c,
            max_iter=2000,
            random_state=seed,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-nodes-dir", default="outputs/mri_nodes_5node_extended_stable_best")
    parser.add_argument("--output", default="outputs/residual_fusion_5node_extended")
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest)
    feature_columns = [c for c in manifest.columns if c not in METADATA_COLUMNS]
    subjects = manifest["subject_id"].to_numpy()
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    x_genomic = manifest[feature_columns].to_numpy(dtype=np.float32)
    x_mri = flatten_mri_nodes(manifest, Path(args.mri_nodes_dir))
    x_combined = np.concatenate([x_genomic, x_mri], axis=1)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    all_rows = []
    all_preds = []
    for seed in seeds:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
            train_labels = y[train_idx]
            inner_train_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), train_labels))
            fit_idx = train_idx[inner_train_pos]
            val_idx = train_idx[val_pos]

            genomic_model = make_lr(seed, c=0.2)
            mri_model = make_lr(seed + 17, c=0.2)
            combined_model = make_lr(seed + 31, c=0.1)
            genomic_model.fit(x_genomic[fit_idx], y[fit_idx])
            mri_model.fit(x_mri[fit_idx], y[fit_idx])
            combined_model.fit(x_combined[fit_idx], y[fit_idx])

            val_genomic = genomic_model.predict_proba(x_genomic[val_idx])[:, 1]
            val_mri = mri_model.predict_proba(x_mri[val_idx])[:, 1]
            val_combined = combined_model.predict_proba(x_combined[val_idx])[:, 1]

            test_probs = {
                "genomic_anchor": genomic_model.predict_proba(x_genomic[test_idx])[:, 1],
                "mri_anchor": mri_model.predict_proba(x_mri[test_idx])[:, 1],
                "concat_combined": combined_model.predict_proba(x_combined[test_idx])[:, 1],
            }

            thresholds = {
                "genomic_anchor": best_threshold(y[val_idx], val_genomic),
                "mri_anchor": best_threshold(y[val_idx], val_mri),
                "concat_combined": best_threshold(y[val_idx], val_combined),
            }
            alpha, residual_threshold, val_residual_metrics = best_alpha_and_threshold(y[val_idx], val_genomic, val_mri)
            test_probs["genomic_mri_residual"] = sigmoid(logit(test_probs["genomic_anchor"]) + alpha * logit(test_probs["mri_anchor"]))
            thresholds["genomic_mri_residual"] = residual_threshold

            for experiment, prob in test_probs.items():
                row = metrics(y[test_idx], prob, thresholds[experiment])
                row.update({
                    "experiment": experiment,
                    "seed": int(seed),
                    "fold": int(fold),
                    "alpha": float(alpha) if experiment == "genomic_mri_residual" else 0.0,
                })
                all_rows.append(row)
                pred = (prob >= thresholds[experiment]).astype(int)
                for subject, label, p, pred_value in zip(subjects[test_idx], y[test_idx], prob, pred):
                    all_preds.append({
                        "experiment": experiment,
                        "seed": int(seed),
                        "fold": int(fold),
                        "subject_id": str(subject),
                        "IDH_label": int(label),
                        "prob_IDH_1": float(p),
                        "pred": int(pred_value),
                        "threshold": float(thresholds[experiment]),
                        "alpha": float(alpha) if experiment == "genomic_mri_residual" else 0.0,
                    })

    fold_metrics = pd.DataFrame(all_rows)
    predictions = pd.DataFrame(all_preds)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    seed_metrics = (
        fold_metrics
        .groupby(["experiment", "seed"], as_index=False)
        .mean(numeric_only=True)
    )
    summary_rows = []
    for experiment, group in seed_metrics.groupby("experiment"):
        mean = group.drop(columns=["seed", "fold"], errors="ignore").mean(numeric_only=True).to_dict()
        std = group.drop(columns=["seed", "fold"], errors="ignore").std(numeric_only=True).to_dict()
        summary_rows.append({
            "experiment": experiment,
            **{k: mean[k] for k in ["accuracy", "balanced_accuracy", "f1", "auc", "sensitivity", "specificity", "threshold", "alpha"]},
            **{f"{k}_std": std[k] for k in ["accuracy", "balanced_accuracy", "f1", "auc", "sensitivity", "specificity"]},
        })
    summary = pd.DataFrame(summary_rows).sort_values("auc", ascending=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
