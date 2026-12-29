"""Feature-level fusion benchmark for improved MedicalNet MRI + cleaned SNV.

This compares fusion choices before changing graph/message passing:
  - cleaned SNV-only LR
  - MedicalNet MRI-only supervised Linear64
  - simple concat with raw MedicalNet features
  - simple concat with fold-trained MedicalNet Linear64 features
  - residual logit fusion: SNV logit + alpha * MRI logit

All preprocessing/model selection is fit inside each outer fold to avoid leakage.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VENV_SITE = ROOT / ".venv" / "Lib" / "site-packages"
if VENV_SITE.exists() and str(VENV_SITE) not in sys.path:
    sys.path.insert(0, str(VENV_SITE))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


METADATA_COLUMNS = {
    "subject_id",
    "cohort",
    "subject_dir",
    "flair",
    "t1",
    "t1ce",
    "t2",
    "seg",
    "IDH_label",
}
LEAKAGE_COLUMNS = {"IDH1_x", "IDH1_y", "IDH2_x", "IDH2_y"}
SUMMARY_COLUMNS = {"mean", "std", "min", "max", "skew", "kurtosis"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def feature_columns(manifest: pd.DataFrame, drop_y_duplicates: bool = True) -> list[str]:
    cols: list[str] = []
    for col in manifest.columns:
        if col in METADATA_COLUMNS | LEAKAGE_COLUMNS | SUMMARY_COLUMNS:
            continue
        if drop_y_duplicates and col.endswith("_y"):
            continue
        if pd.api.types.is_numeric_dtype(manifest[col]):
            cols.append(col)
    return cols


def logit(prob: np.ndarray) -> np.ndarray:
    prob = np.clip(prob, 1e-6, 1 - 1e-6)
    return np.log(prob / (1 - prob))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def metrics_from_probs(y_true, prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    pred = (prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) == 2 else math.nan,
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def best_threshold(y_true, prob) -> float:
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        row = metrics_from_probs(y_true, prob, float(threshold))
        key = (row["balanced_accuracy"], row["f1"], row["specificity"])
        if best is None or key > best[0]:
            best = (key, float(threshold))
    return float(best[1])


def best_alpha_and_threshold(y_true, snv_prob, mri_prob):
    best = None
    snv_l = logit(np.asarray(snv_prob))
    mri_l = logit(np.asarray(mri_prob))
    for alpha in np.linspace(-1.0, 1.0, 81):
        prob = sigmoid(snv_l + alpha * mri_l)
        threshold = best_threshold(y_true, prob)
        row = metrics_from_probs(y_true, prob, threshold)
        key = (row["balanced_accuracy"], row["auc"], row["f1"], row["specificity"])
        if best is None or key > best[0]:
            best = (key, float(alpha), float(threshold), row)
    return best[1], best[2]


def make_lr(seed: int, c: float = 0.2):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            C=c,
            max_iter=5000,
            random_state=seed,
        ),
    )


class Linear64Classifier(nn.Module):
    def __init__(self, in_dim: int, proj_dim: int = 64, dropout: float = 0.35):
        super().__init__()
        self.projector = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(proj_dim, 1)

    def forward(self, x):
        z = self.projector(x)
        return self.head(z).squeeze(-1)

    @torch.no_grad()
    def encode(self, x):
        return self.projector(x)


def class_pos_weight(y: np.ndarray, device) -> torch.Tensor:
    pos = float(np.sum(y == 1))
    neg = float(np.sum(y == 0))
    value = neg / max(pos, 1.0)
    return torch.tensor(value, dtype=torch.float32, device=device)


def fit_mri_linear64(x_mri, y, fit_idx, val_idx, seed: int, epochs: int, patience: int, device):
    set_seed(seed)
    scaler = StandardScaler()
    x_fit = scaler.fit_transform(x_mri[fit_idx]).astype(np.float32)
    x_val = scaler.transform(x_mri[val_idx]).astype(np.float32)

    model = Linear64Classifier(x_fit.shape[1], proj_dim=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=class_pos_weight(y[fit_idx], device))
    train_ds = TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y[fit_idx].astype(np.float32)))
    train_loader = DataLoader(train_ds, batch_size=min(16, len(train_ds)), shuffle=True)

    best_state = None
    best_auc = -1.0
    stale = 0
    for _epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(torch.from_numpy(x_val).to(device)).detach().cpu().numpy()
            val_prob = sigmoid(val_logits)
        val_auc = roc_auc_score(y[val_idx], val_prob) if len(np.unique(y[val_idx])) == 2 else 0.0
        if val_auc > best_auc + 1e-6:
            best_auc = float(val_auc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, scaler


@torch.no_grad()
def mri_predict_and_encode(model, scaler, x_mri, indices, device):
    x = scaler.transform(x_mri[indices]).astype(np.float32)
    xt = torch.from_numpy(x).to(device)
    model.eval()
    logits = model(xt).detach().cpu().numpy()
    prob = sigmoid(logits)
    z = model.encode(xt).detach().cpu().numpy()
    return prob, z


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-features", default="outputs/medicalnet_region_512_features/medicalnet_region_512_features.npy")
    parser.add_argument("--output", default="outputs/medicalnet_snv_fusion")
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=18)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    genes = feature_columns(manifest, drop_y_duplicates=True)
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    subjects = manifest["subject_id"].astype(str).to_numpy()
    x_snv = manifest[genes].to_numpy(dtype=np.float32)
    x_mri = np.load(args.mri_features).astype(np.float32).reshape(len(manifest), -1)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = {
        "manifest": args.manifest,
        "mri_features": args.mri_features,
        "feature_shape_flat": list(x_mri.shape),
        "num_genes": len(genes),
        "genes": genes,
        "seeds": seeds,
        "device": str(device),
        "experiments": [
            "snv_only_lr",
            "mri_linear64",
            "concat_raw_lr",
            "concat_linear64_lr",
            "residual_logit_fusion",
        ],
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    all_rows = []
    all_preds = []
    for seed in seeds:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
            inner_fit_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), y[train_idx]))
            fit_idx = train_idx[inner_fit_pos]
            val_idx = train_idx[val_pos]

            snv_model = make_lr(seed, c=0.2)
            snv_model.fit(x_snv[fit_idx], y[fit_idx])
            raw_concat_model = make_lr(seed + 11, c=0.05)
            raw_concat_model.fit(np.concatenate([x_snv[fit_idx], x_mri[fit_idx]], axis=1), y[fit_idx])
            mri_model, mri_scaler = fit_mri_linear64(x_mri, y, fit_idx, val_idx, seed + 23, args.epochs, args.patience, device)

            val_snv = snv_model.predict_proba(x_snv[val_idx])[:, 1]
            test_snv = snv_model.predict_proba(x_snv[test_idx])[:, 1]
            val_mri, val_mri_z = mri_predict_and_encode(mri_model, mri_scaler, x_mri, val_idx, device)
            test_mri, test_mri_z = mri_predict_and_encode(mri_model, mri_scaler, x_mri, test_idx, device)
            fit_mri, fit_mri_z = mri_predict_and_encode(mri_model, mri_scaler, x_mri, fit_idx, device)

            linear_concat_model = make_lr(seed + 37, c=0.1)
            linear_concat_model.fit(np.concatenate([x_snv[fit_idx], fit_mri_z], axis=1), y[fit_idx])
            val_linear_concat = linear_concat_model.predict_proba(np.concatenate([x_snv[val_idx], val_mri_z], axis=1))[:, 1]
            test_linear_concat = linear_concat_model.predict_proba(np.concatenate([x_snv[test_idx], test_mri_z], axis=1))[:, 1]
            val_raw_concat = raw_concat_model.predict_proba(np.concatenate([x_snv[val_idx], x_mri[val_idx]], axis=1))[:, 1]
            test_raw_concat = raw_concat_model.predict_proba(np.concatenate([x_snv[test_idx], x_mri[test_idx]], axis=1))[:, 1]

            probs = {
                "snv_only_lr": test_snv,
                "mri_linear64": test_mri,
                "concat_raw_lr": test_raw_concat,
                "concat_linear64_lr": test_linear_concat,
            }
            val_probs = {
                "snv_only_lr": val_snv,
                "mri_linear64": val_mri,
                "concat_raw_lr": val_raw_concat,
                "concat_linear64_lr": val_linear_concat,
            }
            thresholds = {name: best_threshold(y[val_idx], prob) for name, prob in val_probs.items()}
            alpha, residual_threshold = best_alpha_and_threshold(y[val_idx], val_snv, val_mri)
            probs["residual_logit_fusion"] = sigmoid(logit(test_snv) + alpha * logit(test_mri))
            thresholds["residual_logit_fusion"] = residual_threshold

            for experiment, prob in probs.items():
                row = metrics_from_probs(y[test_idx], prob, thresholds[experiment])
                row.update(
                    {
                        "experiment": experiment,
                        "seed": int(seed),
                        "fold": int(fold),
                        "alpha": float(alpha) if experiment == "residual_logit_fusion" else 0.0,
                    }
                )
                all_rows.append(row)
                pred = (np.asarray(prob) >= thresholds[experiment]).astype(np.int64)
                for subject, label, p, pr in zip(subjects[test_idx], y[test_idx], prob, pred):
                    all_preds.append(
                        {
                            "experiment": experiment,
                            "seed": int(seed),
                            "fold": int(fold),
                            "subject_id": str(subject),
                            "IDH_label": int(label),
                            "prob_IDH_1": float(p),
                            "pred": int(pr),
                            "threshold": float(thresholds[experiment]),
                            "alpha": float(alpha) if experiment == "residual_logit_fusion" else 0.0,
                        }
                    )
            print(f"seed={seed} fold={fold} done alpha={alpha:.3f}", flush=True)

    fold_metrics = pd.DataFrame(all_rows)
    predictions = pd.DataFrame(all_preds)
    fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    seed_metrics = fold_metrics.groupby(["experiment", "seed"], as_index=False).mean(numeric_only=True)
    summary_rows = []
    for experiment, group in seed_metrics.groupby("experiment"):
        values = group.drop(columns=["seed", "fold"], errors="ignore")
        mean = values.mean(numeric_only=True).to_dict()
        std = values.std(numeric_only=True).to_dict()
        summary_rows.append(
            {
                "experiment": experiment,
                **{k: mean.get(k, math.nan) for k in ["accuracy", "balanced_accuracy", "f1", "auc", "sensitivity", "specificity", "threshold", "alpha"]},
                **{f"{k}_std": std.get(k, math.nan) for k in ["accuracy", "balanced_accuracy", "f1", "auc", "sensitivity", "specificity", "alpha"]},
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("auc", ascending=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
