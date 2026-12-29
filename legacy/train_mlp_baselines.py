import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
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
    "IDH_label",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def flatten_mri_nodes(manifest, mri_nodes_dir):
    return np.stack([
        np.load(Path(mri_nodes_dir) / f"{subject_id}.npy").astype(np.float32).reshape(-1)
        for subject_id in manifest["subject_id"]
    ])


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x):
        return self.net(x)


def standardize(x_train, x):
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return ((x - mean) / std).astype(np.float32)


def metrics(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc": float(roc_auc_score(y, prob)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def best_threshold(y, prob):
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        row = metrics(y, prob, threshold)
        key = (row["balanced_accuracy"], row["auc"], row["f1"], row["specificity"])
        if best is None or key > best[0]:
            best = (key, threshold, row)
    return float(best[1])


def collect_probs(model, x, y, device, batch_size=32):
    model.eval()
    probs, labels = [], []
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))), batch_size=batch_size)
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            prob = logits.softmax(dim=-1)[:, 1]
            probs.extend(prob.detach().cpu().numpy().tolist())
            labels.extend(yb.numpy().tolist())
    return np.asarray(labels), np.asarray(probs)


def train_fold(args, x, y, train_idx, test_idx, seed, fold, device):
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
    train_labels = y[train_idx]
    fit_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), train_labels))
    fit_idx = train_idx[fit_pos]
    val_idx = train_idx[val_pos]
    x_fit = standardize(x[fit_idx], x[fit_idx])
    x_val = standardize(x[fit_idx], x[val_idx])
    x_test = standardize(x[fit_idx], x[test_idx])
    y_fit, y_val, y_test = y[fit_idx], y[val_idx], y[test_idx]

    model = MLP(x.shape[1], args.hidden_dim, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    counts = np.bincount(y_fit, minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y_fit.astype(np.int64))),
        batch_size=args.batch_size,
        shuffle=True,
    )
    best_state, best_score, best_t = None, -1.0, 0.5
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
        yv, pv = collect_probs(model, x_val, y_val, device)
        threshold = best_threshold(yv, pv)
        val_metric = metrics(yv, pv, threshold)
        score = val_metric["balanced_accuracy"]
        if score > best_score:
            best_score = score
            best_t = threshold
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
        if patience_left <= 0:
            break
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    yt, pt = collect_probs(model, x_test, y_test, device)
    row = metrics(yt, pt, best_t)
    row["best_val_balanced_accuracy"] = float(best_score)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-nodes-dir", default="outputs/mri_nodes_5node_extended_stable_best")
    parser.add_argument("--output", default="outputs/mlp_baselines_5node_extended")
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    feature_cols = [c for c in manifest.columns if c not in METADATA_COLUMNS]
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    x_genomic = manifest[feature_cols].to_numpy(dtype=np.float32)
    x_mri = flatten_mri_nodes(manifest, args.mri_nodes_dir)
    experiments = {
        "mri_only_mlp": x_mri,
        "genomic_only_mlp": x_genomic,
        "combined_concat_mlp": np.concatenate([x_genomic, x_mri], axis=1),
    }
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    for name, x in experiments.items():
        for seed in seeds:
            set_seed(seed)
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
                row = train_fold(args, x, y, train_idx, test_idx, seed, fold, device)
                row.update({"experiment": name, "seed": seed, "fold": fold})
                all_rows.append(row)
    fold_df = pd.DataFrame(all_rows)
    fold_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    seed_df = fold_df.groupby(["experiment", "seed"], as_index=False).mean(numeric_only=True)
    rows = []
    for experiment, group in seed_df.groupby("experiment"):
        rows.append({
            "experiment": experiment,
            **group.drop(columns=["seed", "fold"], errors="ignore").mean(numeric_only=True).to_dict(),
        })
    summary = pd.DataFrame(rows).sort_values("auc", ascending=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
