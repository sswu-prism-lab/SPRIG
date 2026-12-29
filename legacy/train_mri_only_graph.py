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
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_edges(num_nodes: int, mode: str):
    if mode == "full":
        idx = torch.arange(num_nodes, dtype=torch.long)
        return torch.cartesian_prod(idx, idx).t().contiguous()
    if mode == "hierarchy" and num_nodes >= 5:
        # Assumes 5-node order from extract_mri_nodes.py:
        # whole_tumor, tumor_core, core, edema, enhancing
        undirected = [(0, 1), (0, 3), (1, 2), (1, 4)]
        edges = []
        for a, b in undirected:
            edges.append((a, b))
            edges.append((b, a))
        edges.extend((i, i) for i in range(num_nodes))
        return torch.tensor(edges, dtype=torch.long).t().contiguous()
    idx = torch.arange(num_nodes, dtype=torch.long)
    return torch.stack([idx, idx], dim=0).contiguous()


class MRIGraphDataset(torch.utils.data.Dataset):
    def __init__(self, manifest, mri_nodes_dir, indices, mean, std, edge_mode):
        self.manifest = manifest.reset_index(drop=True)
        self.mri_nodes_dir = Path(mri_nodes_dir)
        self.indices = list(indices)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        first = np.load(self.mri_nodes_dir / f"{self.manifest.iloc[self.indices[0]]['subject_id']}.npy")
        self.edge_index = build_edges(int(first.shape[0]), edge_mode)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        row = self.manifest.iloc[self.indices[item]]
        x = np.load(self.mri_nodes_dir / f"{row['subject_id']}.npy").astype(np.float32)
        x = (x - self.mean) / self.std
        data = Data(
            x=torch.from_numpy(x),
            edge_index=self.edge_index,
            y=torch.tensor(int(row["IDH_label"]), dtype=torch.long),
        )
        data.subject_id = str(row["subject_id"])
        return data


class MRIGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim=32, heads=2, layers=1, dropout=0.4):
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([
            GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout, add_self_loops=False)
            for _ in range(layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, batch):
        x = F.relu(self.input(batch.x))
        for conv in self.convs:
            x = F.relu(conv(x, batch.edge_index))
        pooled = global_mean_pool(x, batch.batch)
        return self.classifier(self.dropout(pooled))


def fit_standardizer(manifest, indices, mri_nodes_dir):
    arrays = [
        np.load(Path(mri_nodes_dir) / f"{row['subject_id']}.npy").astype(np.float32)
        for _, row in manifest.iloc[indices].iterrows()
    ]
    matrix = np.concatenate(arrays, axis=0)
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def collect_probs(model, loader, device):
    model.eval()
    labels, probs, subjects = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            prob = logits.softmax(dim=-1)[:, 1]
            labels.extend(batch.y.detach().cpu().numpy().tolist())
            probs.extend(prob.detach().cpu().numpy().tolist())
            subjects.extend([str(x) for x in batch.subject_id])
    return np.asarray(labels), np.asarray(probs), subjects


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
            best = (key, float(threshold), row)
    return best[1]


def train_one_fold(args, manifest, train_idx, test_idx, seed, fold, device):
    labels = manifest.iloc[train_idx]["IDH_label"].to_numpy(dtype=np.int64)
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
    fit_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), labels))
    fit_idx = train_idx[fit_pos]
    val_idx = train_idx[val_pos]
    mean, std = fit_standardizer(manifest, fit_idx, args.mri_nodes_dir)
    train_ds = MRIGraphDataset(manifest, args.mri_nodes_dir, fit_idx, mean, std, args.edge_mode)
    val_ds = MRIGraphDataset(manifest, args.mri_nodes_dir, val_idx, mean, std, args.edge_mode)
    test_ds = MRIGraphDataset(manifest, args.mri_nodes_dir, test_idx, mean, std, args.edge_mode)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    in_dim = int(np.load(Path(args.mri_nodes_dir) / f"{manifest.iloc[0]['subject_id']}.npy").shape[1])
    model = MRIGAT(in_dim, args.hidden_dim, args.heads, args.layers, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    counts = np.bincount(manifest.iloc[fit_idx]["IDH_label"].to_numpy(dtype=np.int64), minlength=2).astype(np.float32)
    class_weights = counts.sum() / np.maximum(counts, 1.0)
    class_weights = torch.tensor(class_weights / class_weights.mean(), dtype=torch.float32, device=device)

    best_state, best_score, best_t = None, -1.0, 0.5
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = F.cross_entropy(logits, batch.y, weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        y_val, p_val, _ = collect_probs(model, val_loader, device)
        threshold = best_threshold(y_val, p_val)
        val_metric = metrics(y_val, p_val, threshold)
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
    y_test, p_test, subjects = collect_probs(model, test_loader, device)
    row = metrics(y_test, p_test, best_t)
    row.update({"best_val_balanced_accuracy": best_score})
    pred_rows = [
        {
            "subject_id": subject,
            "IDH_label": int(label),
            "prob_IDH_1": float(prob),
            "pred": int(prob >= best_t),
            "threshold": float(best_t),
        }
        for subject, label, prob in zip(subjects, y_test, p_test)
    ]
    return row, pred_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-nodes-dir", default="outputs/mri_nodes_5node_extended_stable_best")
    parser.add_argument("--output", default="outputs/mri_only_graph")
    parser.add_argument("--edge-mode", choices=("full", "hierarchy", "self"), default="hierarchy")
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    args = parser.parse_args()
    set_seed(2026)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    all_metrics, all_preds = [], []
    for seed in seeds:
        set_seed(seed)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
            row, preds = train_one_fold(args, manifest, train_idx, test_idx, seed, fold, device)
            row.update({"seed": seed, "fold": fold, "edge_mode": args.edge_mode})
            all_metrics.append(row)
            for pred in preds:
                pred.update({"seed": seed, "fold": fold, "edge_mode": args.edge_mode})
                all_preds.append(pred)
    metrics_df = pd.DataFrame(all_metrics)
    preds_df = pd.DataFrame(all_preds)
    metrics_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    preds_df.to_csv(output_dir / "predictions.csv", index=False)
    seed_metrics = metrics_df.groupby("seed", as_index=False).mean(numeric_only=True)
    summary = {
        "edge_mode": args.edge_mode,
        "seeds": seeds,
        "mean": seed_metrics.drop(columns=["seed"]).mean(numeric_only=True).to_dict(),
        "std": seed_metrics.drop(columns=["seed"]).std(numeric_only=True).to_dict(),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
