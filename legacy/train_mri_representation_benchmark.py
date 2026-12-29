"""Benchmark MedicalNet region-wise MRI representations for IDH prediction.

Input feature shape is expected to be (N, 3, 512), region order:
core, edema, enhancing.

Experiments:
- LR on raw 512D/1536D features
- LR on PCA 8/32/64/128 features
- Supervised Linear/MLP projection 8/32/64/128 with mean/concat/attention fusion
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
REGIONS = ("core", "edema", "enhancing")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metric_row(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, prob)) if len(np.unique(y_true)) == 2 else float("nan"),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def best_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        row = metric_row(y_true, prob, threshold)
        key = (row["balanced_accuracy"], row["auc"], row["f1"], row["specificity"])
        if best is None or key > best[0]:
            best = (key, float(threshold))
    return best[1]


def seed_summary(fold_df: pd.DataFrame) -> pd.DataFrame:
    seed_df = fold_df.groupby(["experiment", "seed"], as_index=False).mean(numeric_only=True)
    rows = []
    for experiment, group in seed_df.groupby("experiment"):
        row = {"experiment": experiment}
        for metric in ["auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1"]:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("auc_mean", ascending=False)


def build_feature_matrix(features: np.ndarray, fusion: str) -> np.ndarray:
    if fusion in REGIONS:
        return features[:, REGIONS.index(fusion), :]
    if fusion == "mean":
        return features.mean(axis=1)
    if fusion == "concat":
        return features.reshape(features.shape[0], -1)
    raise ValueError(f"Unknown fusion: {fusion}")


def run_lr_experiment(
    features: np.ndarray,
    y: np.ndarray,
    seeds: list[int],
    output_dir: Path,
    pca_dims: list[int],
) -> tuple[list[dict], list[dict]]:
    rows, preds = [], []
    fusions = [*REGIONS, "mean", "concat"]
    for fusion in fusions:
        x_all = build_feature_matrix(features, fusion)
        max_dim = min(x_all.shape[0] - 1, x_all.shape[1])
        configs = [("raw", None)]
        configs.extend((f"pca{dim}", dim) for dim in pca_dims if dim <= max_dim)
        for name, pca_dim in configs:
            experiment = f"lr_{fusion}_{name}"
            for seed in seeds:
                splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
                    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
                    fit_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), y[train_idx]))
                    fit_idx = train_idx[fit_pos]
                    val_idx = train_idx[val_pos]
                    if pca_dim is None:
                        model = make_pipeline(
                            StandardScaler(),
                            LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear"),
                        )
                    else:
                        model = make_pipeline(
                            StandardScaler(),
                            PCA(n_components=pca_dim, random_state=seed),
                            LogisticRegression(max_iter=5000, class_weight="balanced", solver="liblinear"),
                        )
                    model.fit(x_all[fit_idx], y[fit_idx])
                    val_prob = model.predict_proba(x_all[val_idx])[:, 1]
                    threshold = best_threshold(y[val_idx], val_prob)
                    test_prob = model.predict_proba(x_all[test_idx])[:, 1]
                    row = metric_row(y[test_idx], test_prob, threshold)
                    row.update({
                        "experiment": experiment,
                        "family": "pca_lr" if pca_dim is not None else "raw_lr",
                        "fusion": fusion,
                        "projection": "pca" if pca_dim is not None else "raw",
                        "dim": int(x_all.shape[1] if pca_dim is None else pca_dim),
                        "classifier": "lr",
                        "seed": seed,
                        "fold": fold,
                    })
                    rows.append(row)
                    for subject_index, prob in zip(test_idx, test_prob):
                        preds.append({
                            "experiment": experiment,
                            "seed": seed,
                            "fold": fold,
                            "subject_index": int(subject_index),
                            "IDH_label": int(y[subject_index]),
                            "prob_IDH_1": float(prob),
                            "pred": int(prob >= threshold),
                            "threshold": float(threshold),
                        })
    pd.DataFrame(rows).to_csv(output_dir / "lr_fold_metrics.csv", index=False)
    pd.DataFrame(preds).to_csv(output_dir / "lr_predictions.csv", index=False)
    return rows, preds


class ProjectionFusionClassifier(nn.Module):
    def __init__(self, projection: str, fusion: str, out_dim: int, dropout: float):
        super().__init__()
        self.projection = projection
        self.fusion = fusion
        self.out_dim = out_dim
        if projection == "linear":
            self.projector = nn.Linear(512, out_dim)
        elif projection == "mlp":
            self.projector = nn.Sequential(
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, out_dim),
            )
        else:
            raise ValueError(projection)
        if fusion == "attention":
            self.attn = nn.Sequential(nn.Linear(out_dim, out_dim), nn.Tanh(), nn.Linear(out_dim, 1))
            classifier_dim = out_dim
        elif fusion == "mean":
            self.attn = None
            classifier_dim = out_dim
        elif fusion == "concat":
            self.attn = None
            classifier_dim = out_dim * 3
        else:
            raise ValueError(fusion)
        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_dim),
            nn.Dropout(dropout),
            nn.Linear(classifier_dim, 2),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        batch, regions, dim = x.shape
        z = self.projector(x.reshape(batch * regions, dim)).reshape(batch, regions, self.out_dim)
        return z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        if self.fusion == "mean":
            h = z.mean(dim=1)
        elif self.fusion == "concat":
            h = z.reshape(z.shape[0], -1)
        else:
            score = self.attn(z).squeeze(-1)
            weight = torch.softmax(score, dim=1)
            h = (z * weight[..., None]).sum(dim=1)
        return self.classifier(h)


def standardize_by_train(x_train: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x_train.reshape(-1, x_train.shape[-1]).mean(axis=0)
    std = x_train.reshape(-1, x_train.shape[-1]).std(axis=0)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


@torch.no_grad()
def collect_probs(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))), batch_size=16)
    labels, probs = [], []
    for xb, yb in loader:
        logits = model(xb.to(device))
        probs.extend(logits.softmax(dim=-1)[:, 1].cpu().numpy().tolist())
        labels.extend(yb.numpy().tolist())
    return np.asarray(labels, dtype=np.int64), np.asarray(probs, dtype=np.float32)


def run_neural_experiment(
    features: np.ndarray,
    y: np.ndarray,
    seeds: list[int],
    output_dir: Path,
    dims: list[int],
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    device: torch.device,
) -> tuple[list[dict], list[dict]]:
    rows, preds = [], []
    for projection in ("linear", "mlp"):
        for fusion in ("mean", "concat", "attention"):
            for out_dim in dims:
                experiment = f"{projection}_{fusion}_{out_dim}"
                for seed in seeds:
                    set_seed(seed)
                    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                    for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
                        inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
                        fit_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), y[train_idx]))
                        fit_idx = train_idx[fit_pos]
                        val_idx = train_idx[val_pos]
                        x_fit, mean, std = standardize_by_train(features[fit_idx], features[fit_idx])
                        x_val = ((features[val_idx] - mean) / std).astype(np.float32)
                        x_test = ((features[test_idx] - mean) / std).astype(np.float32)
                        y_fit, y_val, y_test = y[fit_idx], y[val_idx], y[test_idx]

                        model = ProjectionFusionClassifier(projection, fusion, out_dim, dropout).to(device)
                        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
                        counts = np.bincount(y_fit, minlength=2).astype(np.float32)
                        weights = counts.sum() / np.maximum(counts, 1.0)
                        weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
                        loader = DataLoader(
                            TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y_fit.astype(np.int64))),
                            batch_size=8,
                            shuffle=True,
                        )
                        best_state, best_score, best_t = None, -1.0, 0.5
                        patience_left = patience
                        for _epoch in range(1, epochs + 1):
                            model.train()
                            for xb, yb in loader:
                                xb, yb = xb.to(device), yb.to(device)
                                optimizer.zero_grad(set_to_none=True)
                                loss = F.cross_entropy(model(xb), yb, weight=weights)
                                loss.backward()
                                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                                optimizer.step()
                            yv, pv = collect_probs(model, x_val, y_val, device)
                            threshold = best_threshold(yv, pv)
                            val_metrics = metric_row(yv, pv, threshold)
                            score = val_metrics["balanced_accuracy"]
                            if score > best_score:
                                best_score = score
                                best_t = threshold
                                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                                patience_left = patience
                            else:
                                patience_left -= 1
                            if patience_left <= 0:
                                break
                        if best_state is not None:
                            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                        yt, pt = collect_probs(model, x_test, y_test, device)
                        row = metric_row(yt, pt, best_t)
                        row.update({
                            "experiment": experiment,
                            "family": f"{projection}_projection",
                            "fusion": fusion,
                            "projection": projection,
                            "dim": out_dim,
                            "classifier": "mlp_head",
                            "seed": seed,
                            "fold": fold,
                            "best_val_balanced_accuracy": float(best_score),
                        })
                        rows.append(row)
                        for subject_index, prob in zip(test_idx, pt):
                            preds.append({
                                "experiment": experiment,
                                "seed": seed,
                                "fold": fold,
                                "subject_index": int(subject_index),
                                "IDH_label": int(y[subject_index]),
                                "prob_IDH_1": float(prob),
                                "pred": int(prob >= best_t),
                                "threshold": float(best_t),
                            })
                pd.DataFrame(rows).to_csv(output_dir / "neural_fold_metrics.partial.csv", index=False)
    pd.DataFrame(rows).to_csv(output_dir / "neural_fold_metrics.csv", index=False)
    pd.DataFrame(preds).to_csv(output_dir / "neural_predictions.csv", index=False)
    return rows, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=ROOT / "outputs/medicalnet_region_512_features/medicalnet_region_512_features.npy")
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/mri_representation_benchmark_medicalnet")
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--pca-dims", default="8,32,64,128")
    parser.add_argument("--projection-dims", default="8,32,64,128")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.35)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    features = np.load(args.features).astype(np.float32)
    manifest = pd.read_csv(args.manifest)
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    if features.shape[:2] != (len(y), 3):
        raise ValueError(f"Expected features shape (N, 3, D), got {features.shape} for {len(y)} labels")

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    pca_dims = [int(x.strip()) for x in args.pca_dims.split(",") if x.strip()]
    projection_dims = [int(x.strip()) for x in args.projection_dims.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        "features": str(args.features),
        "manifest": str(args.manifest),
        "feature_shape": list(features.shape),
        "regions": list(REGIONS),
        "seeds": seeds,
        "pca_dims": pca_dims,
        "projection_dims": projection_dims,
        "device": str(device),
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    lr_rows, lr_preds = run_lr_experiment(features, y, seeds, args.output, pca_dims)
    neural_rows, neural_preds = run_neural_experiment(
        features,
        y,
        seeds,
        args.output,
        projection_dims,
        args.epochs,
        args.patience,
        args.lr,
        args.weight_decay,
        args.dropout,
        device,
    )
    fold_df = pd.DataFrame(lr_rows + neural_rows)
    pred_df = pd.DataFrame(lr_preds + neural_preds)
    fold_df.to_csv(args.output / "all_fold_metrics.csv", index=False)
    pred_df.to_csv(args.output / "all_predictions.csv", index=False)
    summary = seed_summary(fold_df)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(summary.head(30).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
