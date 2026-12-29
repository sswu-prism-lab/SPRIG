from __future__ import annotations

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
from torch_geometric.nn import GCNConv, SAGEConv, global_mean_pool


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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def build_edges(num_mri: int, num_gene: int) -> torch.Tensor:
    mri = list(range(num_mri))
    gene = list(range(num_mri, num_mri + num_gene))
    edges: list[tuple[int, int]] = []

    # Same interaction pattern as the HGT baseline, flattened to one graph:
    # full MRI-to-MRI, full MRI<->gene, and gene self edges.
    for src in mri:
        for dst in mri:
            edges.append((src, dst))
    for src in mri:
        for dst in gene:
            edges.append((src, dst))
            edges.append((dst, src))
    for node in gene:
        edges.append((node, node))
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def fit_standardizers(manifest: pd.DataFrame, feature_columns: list[str], train_indices, mri_nodes_dir: Path):
    gene_matrix = manifest.iloc[train_indices][feature_columns].to_numpy(dtype=np.float32)
    gene_mean = gene_matrix.mean(axis=0)
    gene_std = gene_matrix.std(axis=0)
    gene_std[gene_std < 1e-6] = 1.0

    mri_arrays = [
        np.load(mri_nodes_dir / f"{row['subject_id']}.npy").astype(np.float32)
        for _, row in manifest.iloc[train_indices].iterrows()
    ]
    mri_matrix = np.concatenate(mri_arrays, axis=0)
    mri_mean = mri_matrix.mean(axis=0)
    mri_std = mri_matrix.std(axis=0)
    mri_std[mri_std < 1e-6] = 1.0
    return gene_mean, gene_std, mri_mean, mri_std


class CombinedGraphDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        feature_columns: list[str],
        mri_nodes_dir: Path,
        indices,
        gene_mean,
        gene_std,
        mri_mean,
        mri_std,
    ):
        self.manifest = manifest.reset_index(drop=True)
        self.feature_columns = list(feature_columns)
        self.mri_nodes_dir = Path(mri_nodes_dir)
        self.indices = list(indices)
        self.gene_mean = np.asarray(gene_mean, dtype=np.float32)
        self.gene_std = np.asarray(gene_std, dtype=np.float32)
        self.mri_mean = np.asarray(mri_mean, dtype=np.float32)
        self.mri_std = np.asarray(mri_std, dtype=np.float32)
        first_subject = self.manifest.iloc[self.indices[0]]["subject_id"]
        first_mri = np.load(self.mri_nodes_dir / f"{first_subject}.npy")
        self.num_mri = int(first_mri.shape[0])
        self.num_gene = len(self.feature_columns)
        self.edge_index = build_edges(self.num_mri, self.num_gene)
        self.num_nodes = self.num_mri + self.num_gene

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        row = self.manifest.iloc[self.indices[item]]
        subject_id = row["subject_id"]
        mri_x = np.load(self.mri_nodes_dir / f"{subject_id}.npy").astype(np.float32)
        mri_x = (mri_x - self.mri_mean) / self.mri_std
        gene = row[self.feature_columns].to_numpy(dtype=np.float32)
        gene_x = ((gene - self.gene_mean) / self.gene_std)[:, None]

        node_type = np.concatenate([
            np.zeros(self.num_mri, dtype=np.int64),
            np.ones(self.num_gene, dtype=np.int64),
        ])
        data = Data(
            edge_index=self.edge_index,
            num_nodes=self.num_nodes,
            mri_x=torch.from_numpy(mri_x),
            gene_x=torch.from_numpy(gene_x),
            node_type=torch.from_numpy(node_type),
            y=torch.tensor(int(row["IDH_label"]), dtype=torch.long),
        )
        data.subject_id = str(subject_id)
        return data


class HomogeneousIDHGraph(nn.Module):
    def __init__(self, mri_dim: int, hidden_dim: int, layers: int, dropout: float, operator: str):
        super().__init__()
        self.mri_in = nn.Linear(mri_dim, hidden_dim)
        self.gene_in = nn.Linear(1, hidden_dim)
        conv_cls = {"gcn": GCNConv, "sage": SAGEConv}[operator]
        self.convs = nn.ModuleList()
        for _ in range(layers):
            if operator == "gcn":
                self.convs.append(conv_cls(hidden_dim, hidden_dim, add_self_loops=False))
            else:
                self.convs.append(conv_cls(hidden_dim, hidden_dim))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, batch: Data):
        node_type = batch.node_type
        x = batch.mri_x.new_zeros((batch.num_nodes, self.mri_in.out_features))
        x[node_type == 0] = F.relu(self.mri_in(batch.mri_x))
        x[node_type == 1] = F.relu(self.gene_in(batch.gene_x))
        for conv in self.convs:
            x = F.relu(conv(x, batch.edge_index))
            x = self.dropout(x)

        graph_batch = batch.batch
        mri_mask = node_type == 0
        gene_mask = node_type == 1
        mri_pool = global_mean_pool(x[mri_mask], graph_batch[mri_mask])
        gene_pool = global_mean_pool(x[gene_mask], graph_batch[gene_mask])
        return self.classifier(torch.cat([mri_pool, gene_pool], dim=-1))


def collect_probs(model, loader, device):
    model.eval()
    labels, probs, subjects, losses = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            loss = F.cross_entropy(logits, batch.y)
            prob = logits.softmax(dim=-1)[:, 1]
            losses.append(float(loss.item()) * batch.y.numel())
            labels.extend(batch.y.detach().cpu().numpy().tolist())
            probs.extend(prob.detach().cpu().numpy().tolist())
            subjects.extend([str(x) for x in batch.subject_id])
    return np.asarray(labels), np.asarray(probs), subjects, float(sum(losses) / max(len(labels), 1))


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
        row = metrics(y_true, prob, float(threshold))
        key = (row["balanced_accuracy"], row["auc"], row["f1"], row["specificity"])
        if best is None or key > best[0]:
            best = (key, float(threshold), row)
    return best[1]


def train_one_fold(args, manifest, feature_columns, train_idx, test_idx, seed, fold, device):
    train_labels = manifest.iloc[train_idx]["IDH_label"].to_numpy(dtype=np.int64)
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
    fit_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), train_labels))
    fit_idx = train_idx[fit_pos]
    val_idx = train_idx[val_pos]

    gene_mean, gene_std, mri_mean, mri_std = fit_standardizers(
        manifest, feature_columns, fit_idx, Path(args.mri_nodes_dir)
    )
    train_ds = CombinedGraphDataset(manifest, feature_columns, Path(args.mri_nodes_dir), fit_idx, gene_mean, gene_std, mri_mean, mri_std)
    val_ds = CombinedGraphDataset(manifest, feature_columns, Path(args.mri_nodes_dir), val_idx, gene_mean, gene_std, mri_mean, mri_std)
    test_ds = CombinedGraphDataset(manifest, feature_columns, Path(args.mri_nodes_dir), test_idx, gene_mean, gene_std, mri_mean, mri_std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    first_subject = manifest.iloc[0]["subject_id"]
    mri_dim = int(np.load(Path(args.mri_nodes_dir) / f"{first_subject}.npy").shape[1])
    model = HomogeneousIDHGraph(mri_dim, args.hidden_dim, args.layers, args.dropout, args.operator).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    counts = np.bincount(manifest.iloc[fit_idx]["IDH_label"].to_numpy(dtype=np.int64), minlength=2).astype(np.float32)
    class_weights = counts.sum() / np.maximum(counts, 1.0)
    class_weights = torch.tensor(class_weights / class_weights.mean(), dtype=torch.float32, device=device)

    best_state, best_score, best_t, best_epoch = None, -1.0, 0.5, 0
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

        y_val, p_val, _, _ = collect_probs(model, val_loader, device)
        threshold = best_threshold(y_val, p_val)
        val_row = metrics(y_val, p_val, threshold)
        score = val_row["balanced_accuracy"]
        if score > best_score:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_score = score
            best_t = threshold
            best_epoch = epoch
            patience_left = args.patience
        else:
            patience_left -= 1
        if epoch == 1 or epoch % args.log_every == 0:
            print(json.dumps({"operator": args.operator, "seed": seed, "fold": fold, "epoch": epoch, "val_balanced_accuracy": score, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if patience_left <= 0:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    y_test, p_test, subjects, loss = collect_probs(model, test_loader, device)
    row = metrics(y_test, p_test, best_t)
    row.update({"loss": loss, "best_epoch": best_epoch, "best_val_balanced_accuracy": best_score})
    preds = [
        {
            "subject_id": subject,
            "IDH_label": int(label),
            "prob_IDH_1": float(prob),
            "pred": int(prob >= best_t),
            "threshold": float(best_t),
        }
        for subject, label, prob in zip(subjects, y_test, p_test)
    ]
    return row, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-nodes-dir", default="outputs/mri_nodes_5node_attention_stable_best")
    parser.add_argument("--output", default="outputs/graph_operator_attention_gcn")
    parser.add_argument("--operator", choices=("gcn", "sage"), required=True)
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    feature_columns = [c for c in manifest.columns if c not in METADATA_COLUMNS]
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"operator": args.operator, "device": str(device), "subjects": len(manifest), "feature_columns": len(feature_columns)}, ensure_ascii=False), flush=True)

    all_rows, all_preds = [], []
    for seed in seeds:
        set_seed(seed)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
            row, preds = train_one_fold(args, manifest, feature_columns, train_idx, test_idx, seed, fold, device)
            row.update({"operator": args.operator, "seed": seed, "fold": fold})
            all_rows.append(row)
            for pred in preds:
                pred.update({"operator": args.operator, "seed": seed, "fold": fold})
                all_preds.append(pred)

    metrics_df = pd.DataFrame(all_rows)
    metrics_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(all_preds).to_csv(output_dir / "predictions.csv", index=False)
    seed_metrics = metrics_df.groupby(["operator", "seed"], as_index=False).mean(numeric_only=True)
    mean = seed_metrics.drop(columns=["seed"], errors="ignore").mean(numeric_only=True).to_dict()
    std = seed_metrics.drop(columns=["seed"], errors="ignore").std(numeric_only=True).to_dict()
    summary = {"operator": args.operator, "seeds": seeds, "mean": mean, "std": std}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([{"operator": args.operator, **mean, **{f"{k}_std": v for k, v in std.items()}}]).to_csv(output_dir / "summary.csv", index=False)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
