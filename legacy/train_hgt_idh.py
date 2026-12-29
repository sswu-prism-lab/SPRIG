import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from torch_geometric.nn import HGTConv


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


def build_mri_hierarchy_edges(num_mri: int) -> torch.Tensor:
    if num_mri >= 5:
        # Expected 5-node order:
        # whole_tumor, tumor_core, core, edema, enhancing
        undirected = [(0, 1), (0, 3), (1, 2), (1, 4)]
        edges = []
        for src, dst in undirected:
            edges.append((src, dst))
            edges.append((dst, src))
        edges.extend((i, i) for i in range(num_mri))
        return torch.tensor(edges, dtype=torch.long).t().contiguous()
    idx = torch.arange(num_mri, dtype=torch.long)
    return torch.stack([idx, idx], dim=0).contiguous()


def empty_edges() -> torch.Tensor:
    return torch.empty((2, 0), dtype=torch.long)


def build_edges(
    num_mri: int,
    num_gene: int,
    edge_mode: str = "full",
    gene_edge_mode: str = "self",
):
    mri_idx = torch.arange(num_mri, dtype=torch.long)
    gene_idx = torch.arange(num_gene, dtype=torch.long)

    if edge_mode == "self_only":
        mri_to_gene = empty_edges()
        gene_to_mri = empty_edges()
        mri_to_mri = torch.stack([mri_idx, mri_idx], dim=0).contiguous()
    else:
        mri_to_gene = torch.cartesian_prod(mri_idx, gene_idx).t().contiguous()
        gene_to_mri = torch.cartesian_prod(gene_idx, mri_idx).t().contiguous()
        if edge_mode == "hierarchy":
            mri_to_mri = build_mri_hierarchy_edges(num_mri)
        elif edge_mode == "cross_only":
            mri_to_mri = torch.stack([mri_idx, mri_idx], dim=0).contiguous()
        elif edge_mode == "full":
            mri_to_mri = torch.cartesian_prod(mri_idx, mri_idx).t().contiguous()
        else:
            raise ValueError(f"Unknown edge_mode: {edge_mode}")
    if gene_edge_mode == "none":
        gene_to_gene = empty_edges()
    elif gene_edge_mode == "self":
        gene_to_gene = torch.stack([gene_idx, gene_idx], dim=0).contiguous()
    elif gene_edge_mode == "full":
        gene_to_gene = torch.cartesian_prod(gene_idx, gene_idx).t().contiguous()
    else:
        raise ValueError(f"Unknown gene_edge_mode: {gene_edge_mode}")
    return mri_to_gene, gene_to_mri, mri_to_mri, gene_to_gene


class IDHHeteroDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        feature_columns,
        mri_nodes_dir: Path,
        indices,
        gene_mean,
        gene_std,
        mri_mean,
        mri_std,
        edge_mode: str = "full",
        gene_edge_mode: str = "self",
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
        self.num_mri_nodes = int(first_mri.shape[0])
        self.edges = build_edges(
            self.num_mri_nodes,
            len(self.feature_columns),
            edge_mode,
            gene_edge_mode,
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        row = self.manifest.iloc[self.indices[item]]
        subject_id = row["subject_id"]

        mri = np.load(self.mri_nodes_dir / f"{subject_id}.npy").astype(np.float32)
        mri = (mri - self.mri_mean) / self.mri_std

        gene = row[self.feature_columns].to_numpy(dtype=np.float32)
        gene = (gene - self.gene_mean) / self.gene_std
        gene = gene[:, None]

        data = HeteroData()
        data["mri"].x = torch.from_numpy(mri)
        data["gene"].x = torch.from_numpy(gene)
        data["mri", "to", "gene"].edge_index = self.edges[0]
        data["gene", "to", "mri"].edge_index = self.edges[1]
        data["mri", "self", "mri"].edge_index = self.edges[2]
        data["gene", "self", "gene"].edge_index = self.edges[3]
        data.y = torch.tensor(int(row["IDH_label"]), dtype=torch.long)
        data.subject_id = str(subject_id)
        return data


class HGTIDHClassifier(nn.Module):
    def __init__(self, mri_dim: int, num_gene_features: int, hidden_dim: int, heads: int, layers: int, dropout: float):
        super().__init__()
        self.mri_in = nn.Linear(mri_dim, hidden_dim)
        self.gene_in = nn.Linear(1, hidden_dim)
        self.convs = nn.ModuleList()
        metadata = (
            ["mri", "gene"],
            [
                ("mri", "to", "gene"),
                ("gene", "to", "mri"),
                ("mri", "self", "mri"),
                ("gene", "self", "gene"),
            ],
        )
        for _ in range(layers):
            self.convs.append(HGTConv(hidden_dim, hidden_dim, metadata, heads=heads))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, data: HeteroData):
        x_dict = {
            "mri": F.relu(self.mri_in(data["mri"].x)),
            "gene": F.relu(self.gene_in(data["gene"].x)),
        }
        for conv in self.convs:
            x_dict = conv(x_dict, data.edge_index_dict)
            x_dict = {key: F.relu(value) for key, value in x_dict.items()}

        mri_pool = global_mean_pool_by_type(x_dict["mri"], data["mri"].batch)
        gene_pool = global_mean_pool_by_type(x_dict["gene"], data["gene"].batch)
        pooled = torch.cat([mri_pool, gene_pool], dim=-1)
        return self.classifier(self.dropout(pooled))


def global_mean_pool_by_type(x, batch):
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
    out = x.new_zeros((num_graphs, x.size(-1)))
    out.index_add_(0, batch, x)
    count = torch.bincount(batch, minlength=num_graphs).clamp_min(1).to(x.dtype).view(-1, 1)
    return out / count


def fit_standardizers(manifest, feature_columns, train_indices, mri_nodes_dir: Path):
    gene_matrix = manifest.iloc[train_indices][feature_columns].to_numpy(dtype=np.float32)
    gene_mean = gene_matrix.mean(axis=0)
    gene_std = gene_matrix.std(axis=0)
    gene_std[gene_std < 1e-6] = 1.0

    mri_arrays = []
    for _, row in manifest.iloc[train_indices].iterrows():
        mri_arrays.append(np.load(mri_nodes_dir / f"{row['subject_id']}.npy").astype(np.float32))
    mri_matrix = np.concatenate(mri_arrays, axis=0)
    mri_mean = mri_matrix.mean(axis=0)
    mri_std = mri_matrix.std(axis=0)
    mri_std[mri_std < 1e-6] = 1.0
    return gene_mean, gene_std, mri_mean, mri_std


def infer_mri_dim(manifest, mri_nodes_dir: Path) -> int:
    subject_id = manifest.iloc[0]["subject_id"]
    return int(np.load(mri_nodes_dir / f"{subject_id}.npy").shape[1])


def evaluate(model, loader, device):
    model.eval()
    losses, labels, probs, preds, subjects = [], [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            loss = F.cross_entropy(logits, batch.y)
            prob = logits.softmax(dim=-1)[:, 1]
            pred = logits.argmax(dim=-1)
            losses.append(float(loss.item()) * batch.y.numel())
            labels.extend(batch.y.detach().cpu().numpy().tolist())
            probs.extend(prob.detach().cpu().numpy().tolist())
            preds.extend(pred.detach().cpu().numpy().tolist())
            subjects.extend([str(x) for x in batch.subject_id])

    labels_np = np.asarray(labels)
    preds_np = np.asarray(preds)
    probs_np = np.asarray(probs)
    tn, fp, fn, tp = confusion_matrix(labels_np, preds_np, labels=[0, 1]).ravel()
    metrics = {
        "loss": float(sum(losses) / max(len(labels), 1)),
        "accuracy": float(accuracy_score(labels_np, preds_np)),
        "balanced_accuracy": float(balanced_accuracy_score(labels_np, preds_np)),
        "f1": float(f1_score(labels_np, preds_np, zero_division=0)),
        "auc": float(roc_auc_score(labels_np, probs_np)) if len(np.unique(labels_np)) == 2 else math.nan,
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    pred_rows = [
        {
            "subject_id": subject,
            "IDH_label": int(label),
            "prob_IDH_1": float(prob),
            "pred": int(pred),
        }
        for subject, label, prob, pred in zip(subjects, labels, probs, preds)
    ]
    return metrics, pred_rows


def metrics_from_probs(labels, probs, subjects=None, threshold: float = 0.5):
    labels_np = np.asarray(labels, dtype=np.int64)
    probs_np = np.asarray(probs, dtype=np.float32)
    preds_np = (probs_np >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels_np, preds_np, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(labels_np, preds_np)),
        "balanced_accuracy": float(balanced_accuracy_score(labels_np, preds_np)),
        "f1": float(f1_score(labels_np, preds_np, zero_division=0)),
        "auc": float(roc_auc_score(labels_np, probs_np)) if len(np.unique(labels_np)) == 2 else math.nan,
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }
    pred_rows = []
    if subjects is not None:
        pred_rows = [
            {
                "subject_id": str(subject),
                "IDH_label": int(label),
                "prob_IDH_1": float(prob),
                "pred": int(pred),
                "threshold": float(threshold),
            }
            for subject, label, prob, pred in zip(subjects, labels_np, probs_np, preds_np)
        ]
    return metrics, pred_rows


def collect_probs(model, loader, device):
    model.eval()
    labels, probs, subjects = [], [], []
    losses = []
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
    return labels, probs, subjects, float(sum(losses) / max(len(labels), 1))


def best_threshold(labels, probs):
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        metrics, _ = metrics_from_probs(labels, probs, threshold=float(threshold))
        key = (metrics["balanced_accuracy"], metrics["f1"], metrics["specificity"])
        if best is None or key > best[0]:
            best = (key, threshold, metrics)
    return float(best[1]), best[2]


def focal_loss(logits, target, alpha, gamma: float):
    ce = F.cross_entropy(logits, target, weight=alpha, reduction="none")
    pt = torch.exp(-ce)
    return ((1.0 - pt) ** gamma * ce).mean()


def train_one_fold(args, manifest, feature_columns, fold, train_indices, test_indices, output_dir, device):
    fit_indices = train_indices
    val_indices = None
    if args.inner_val_fraction > 0:
        train_labels_for_split = manifest.iloc[train_indices]["IDH_label"].to_numpy(dtype=np.int64)
        inner = StratifiedKFold(
            n_splits=max(2, round(1.0 / args.inner_val_fraction)),
            shuffle=True,
            random_state=args.seed + fold,
        )
        inner_train_pos, inner_val_pos = next(inner.split(np.zeros(len(train_indices)), train_labels_for_split))
        fit_indices = train_indices[inner_train_pos]
        val_indices = train_indices[inner_val_pos]

    gene_mean, gene_std, mri_mean, mri_std = fit_standardizers(
        manifest, feature_columns, fit_indices, Path(args.mri_nodes_dir)
    )
    train_ds = IDHHeteroDataset(
        manifest,
        feature_columns,
        Path(args.mri_nodes_dir),
        fit_indices,
        gene_mean,
        gene_std,
        mri_mean,
        mri_std,
        args.edge_mode,
        args.gene_edge_mode,
    )
    val_ds = None
    if val_indices is not None:
        val_ds = IDHHeteroDataset(
            manifest,
            feature_columns,
            Path(args.mri_nodes_dir),
            val_indices,
            gene_mean,
            gene_std,
            mri_mean,
            mri_std,
            args.edge_mode,
            args.gene_edge_mode,
        )
    test_ds = IDHHeteroDataset(
        manifest,
        feature_columns,
        Path(args.mri_nodes_dir),
        test_indices,
        gene_mean,
        gene_std,
        mri_mean,
        mri_std,
        args.edge_mode,
        args.gene_edge_mode,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if val_ds is not None else None
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = HGTIDHClassifier(
        mri_dim=infer_mri_dim(manifest, Path(args.mri_nodes_dir)),
        num_gene_features=len(feature_columns),
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_labels = manifest.iloc[fit_indices]["IDH_label"].to_numpy(dtype=np.int64)
    counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    class_weights = counts.sum() / np.maximum(counts, 1.0)
    class_weights = torch.tensor(class_weights / class_weights.mean(), dtype=torch.float32, device=device)

    history = []
    best_state = None
    best_val_score = -1.0
    best_epoch = 0
    best_val_threshold = 0.5
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_items = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            if args.loss == "focal":
                loss = focal_loss(logits, batch.y, class_weights, args.focal_gamma)
            else:
                loss = F.cross_entropy(logits, batch.y, weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * batch.y.numel()
            total_items += batch.y.numel()

        val_metrics = None
        if val_loader is not None:
            val_labels, val_probs, _, val_loss = collect_probs(model, val_loader, device)
            tuned_threshold, val_metrics = best_threshold(val_labels, val_probs)
            val_score = val_metrics[args.early_metric]
            if val_score > best_val_score:
                best_val_score = val_score
                best_epoch = epoch
                best_val_threshold = tuned_threshold
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_left = args.patience
            else:
                patience_left -= 1

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            test_metrics, _ = evaluate(model, test_loader, device)
            row = {
                "fold": fold,
                "epoch": epoch,
                "train_loss": float(total_loss / max(total_items, 1)),
                "best_epoch": best_epoch,
                "best_val_score": best_val_score,
                "best_val_threshold": best_val_threshold,
                **{f"test_{k}": v for k, v in test_metrics.items()},
            }
            if val_metrics is not None:
                row.update({f"val_{k}": v for k, v in val_metrics.items()})
            history.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

        if val_loader is not None and args.patience > 0 and patience_left <= 0:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_labels, test_probs, test_subjects, test_loss = collect_probs(model, test_loader, device)
    test_metrics, pred_rows = metrics_from_probs(test_labels, test_probs, test_subjects, threshold=best_val_threshold)
    test_metrics["loss"] = test_loss
    test_metrics["best_epoch"] = int(best_epoch)
    test_metrics["threshold"] = float(best_val_threshold)
    fold_dir = output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pred_rows).to_csv(fold_dir / "predictions.csv", index=False)
    with (fold_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    torch.save(
        {
            "model_state": model.state_dict(),
            "feature_columns": feature_columns,
            "gene_mean": gene_mean,
            "gene_std": gene_std,
            "mri_mean": mri_mean,
            "mri_std": mri_std,
            "args": vars(args),
        },
        fold_dir / "model.pt",
    )
    return test_metrics, pred_rows, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-nodes-dir", default="outputs/mri_nodes")
    parser.add_argument("--output", default="outputs/hgt_idh_5fold")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--loss", choices=("ce", "focal"), default="ce")
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--inner-val-fraction", type=float, default=0.0)
    parser.add_argument("--early-metric", choices=("balanced_accuracy", "auc", "f1"), default="balanced_accuracy")
    parser.add_argument("--patience", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--edge-mode", choices=("full", "hierarchy", "cross_only", "self_only"), default="full")
    parser.add_argument("--gene-edge-mode", choices=("none", "self", "full"), default="self")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest)
    feature_columns = [c for c in manifest.columns if c not in METADATA_COLUMNS]
    if len(feature_columns) == 0:
        raise ValueError("No genomic feature columns found.")

    missing = [sid for sid in manifest["subject_id"] if not (Path(args.mri_nodes_dir) / f"{sid}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"Missing MRI node files: {missing[:5]} ... total={len(missing)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        json.dumps(
            {
                "device": str(device),
                "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "subjects": int(len(manifest)),
                "feature_columns": int(len(feature_columns)),
                "mri_node_feature_dim": infer_mri_dim(manifest, Path(args.mri_nodes_dir)),
                "label_counts": manifest["IDH_label"].value_counts().sort_index().to_dict(),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    labels = manifest["IDH_label"].to_numpy(dtype=np.int64)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    all_metrics, all_preds, all_history = [], [], []
    for fold, (train_indices, test_indices) in enumerate(splitter.split(np.zeros(len(labels)), labels), start=1):
        metrics, preds, history = train_one_fold(
            args,
            manifest,
            feature_columns,
            fold,
            train_indices,
            test_indices,
            output_dir,
            device,
        )
        metrics = {"fold": fold, **metrics}
        all_metrics.append(metrics)
        for row in preds:
            all_preds.append({"fold": fold, **row})
        all_history.extend(history)

    metrics_df = pd.DataFrame(all_metrics)
    preds_df = pd.DataFrame(all_preds)
    history_df = pd.DataFrame(all_history)
    metrics_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    preds_df.to_csv(output_dir / "all_predictions.csv", index=False)
    history_df.to_csv(output_dir / "training_history.csv", index=False)

    summary = {
        "folds": int(args.folds),
        "subjects": int(len(manifest)),
        "feature_columns": int(len(feature_columns)),
        "mean": metrics_df.drop(columns=["fold"]).mean(numeric_only=True).to_dict(),
        "std": metrics_df.drop(columns=["fold"]).std(numeric_only=True).to_dict(),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"summary": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
