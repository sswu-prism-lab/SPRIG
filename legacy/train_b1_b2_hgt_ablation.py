"""B1/B2 HGT ablation for separating MRI vs SNV representation effects.

B1:
  improved MedicalNet MRI nodes (3 regions x 512 -> learnable Linear64)
  + existing scalar SNV gene nodes
  + fixed HGT

B2:
  existing MRI nodes from the previous pipeline
  + improved patient-conditioned gene embedding nodes
  + fixed HGT

The gene list is leakage-safe and shared with B3: numeric columns minus metadata,
IDH direct columns, summary/radiomics columns, and duplicated *_y columns.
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
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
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
    torch.backends.cudnn.benchmark = True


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


def empty_edges() -> torch.Tensor:
    return torch.empty((2, 0), dtype=torch.long)


def build_edges(num_mri: int, num_gene: int, mri_edge_mode: str, gene_edge_mode: str):
    mri_idx = torch.arange(num_mri, dtype=torch.long)
    gene_idx = torch.arange(num_gene, dtype=torch.long)
    mri_to_gene = torch.cartesian_prod(mri_idx, gene_idx).t().contiguous()
    gene_to_mri = torch.cartesian_prod(gene_idx, mri_idx).t().contiguous()
    if mri_edge_mode == "full":
        mri_to_mri = torch.cartesian_prod(mri_idx, mri_idx).t().contiguous()
    elif mri_edge_mode == "self":
        mri_to_mri = torch.stack([mri_idx, mri_idx], dim=0).contiguous()
    else:
        raise ValueError(mri_edge_mode)
    if gene_edge_mode == "self":
        gene_to_gene = torch.stack([gene_idx, gene_idx], dim=0).contiguous()
    elif gene_edge_mode == "none":
        gene_to_gene = empty_edges()
    elif gene_edge_mode == "full":
        gene_to_gene = torch.cartesian_prod(gene_idx, gene_idx).t().contiguous()
    else:
        raise ValueError(gene_edge_mode)
    return mri_to_gene, gene_to_mri, mri_to_mri, gene_to_gene


def load_old_mri(manifest: pd.DataFrame, mri_nodes_dir: Path) -> np.ndarray:
    arrays = []
    for subject_id in manifest["subject_id"].astype(str):
        arrays.append(np.load(mri_nodes_dir / f"{subject_id}.npy").astype(np.float32))
    return np.stack(arrays, axis=0)


def fit_stats(manifest: pd.DataFrame, mri_features: np.ndarray, genes: list[str], fit_idx):
    mri = mri_features[fit_idx]
    mri_flat = mri.reshape(-1, mri.shape[-1])
    mri_mean = mri_flat.mean(axis=0)
    mri_std = mri_flat.std(axis=0)
    mri_std[mri_std < 1e-6] = 1.0
    gene = manifest.iloc[fit_idx][genes].to_numpy(dtype=np.float32)
    gene_mean = gene.mean(axis=0)
    gene_std = gene.std(axis=0)
    gene_std[gene_std < 1e-6] = 1.0
    gene_rate = gene_mean.copy()
    return mri_mean.astype(np.float32), mri_std.astype(np.float32), gene_mean.astype(np.float32), gene_std.astype(np.float32), gene_rate.astype(np.float32)


class AblationDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        mri_features: np.ndarray,
        genes: list[str],
        indices,
        mri_mean: np.ndarray,
        mri_std: np.ndarray,
        gene_mean: np.ndarray,
        gene_std: np.ndarray,
        gene_rate: np.ndarray,
        gene_mode: str,
        mri_edge_mode: str,
        gene_edge_mode: str,
    ):
        self.manifest = manifest.reset_index(drop=True)
        self.mri_features = mri_features.astype(np.float32)
        self.genes = list(genes)
        self.indices = list(indices)
        self.mri_mean = mri_mean
        self.mri_std = mri_std
        self.gene_mean = gene_mean
        self.gene_std = gene_std
        self.gene_rate = gene_rate
        self.gene_mode = gene_mode
        self.edges = build_edges(self.mri_features.shape[1], len(self.genes), mri_edge_mode, gene_edge_mode)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        idx = self.indices[item]
        row = self.manifest.iloc[idx]
        mri = (self.mri_features[idx] - self.mri_mean) / self.mri_std
        gene_raw = row[self.genes].to_numpy(dtype=np.float32)
        gene_value = (gene_raw - self.gene_mean) / self.gene_std
        if self.gene_mode == "scalar":
            gene_x = gene_value[:, None].astype(np.float32)
        elif self.gene_mode == "embedding":
            gene_x = np.stack([gene_value, self.gene_rate], axis=1).astype(np.float32)
        else:
            raise ValueError(self.gene_mode)

        data = HeteroData()
        data["mri"].x = torch.from_numpy(mri.astype(np.float32))
        data["gene"].x = torch.from_numpy(gene_x)
        data["gene"].node_id = torch.arange(len(self.genes), dtype=torch.long)
        data["mri", "to", "gene"].edge_index = self.edges[0]
        data["gene", "to", "mri"].edge_index = self.edges[1]
        data["mri", "self", "mri"].edge_index = self.edges[2]
        data["gene", "self", "gene"].edge_index = self.edges[3]
        data.y = torch.tensor(int(row["IDH_label"]), dtype=torch.long)
        data.subject_id = str(row["subject_id"])
        return data


class HGTClassifier(nn.Module):
    def __init__(
        self,
        num_genes: int,
        mri_in_dim: int,
        mri_mode: str,
        mri_proj_dim: int,
        gene_mode: str,
        gene_emb_dim: int,
        hidden_dim: int,
        heads: int,
        layers: int,
        dropout: float,
    ):
        super().__init__()
        self.mri_mode = mri_mode
        self.gene_mode = gene_mode
        if mri_mode == "medicalnet":
            self.mri_project = nn.Sequential(
                nn.LayerNorm(mri_in_dim),
                nn.Linear(mri_in_dim, mri_proj_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.mri_in = nn.Linear(mri_proj_dim, hidden_dim)
        elif mri_mode == "existing":
            self.mri_project = nn.Identity()
            self.mri_in = nn.Linear(mri_in_dim, hidden_dim)
        else:
            raise ValueError(mri_mode)

        if gene_mode == "scalar":
            self.gene_embedding = None
            self.gene_in = nn.Linear(1, hidden_dim)
        elif gene_mode == "embedding":
            self.gene_embedding = nn.Embedding(num_genes, gene_emb_dim)
            self.gene_in = nn.Sequential(
                nn.Linear(gene_emb_dim + 2, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            raise ValueError(gene_mode)

        metadata = (
            ["mri", "gene"],
            [
                ("mri", "to", "gene"),
                ("gene", "to", "mri"),
                ("mri", "self", "mri"),
                ("gene", "self", "gene"),
            ],
        )
        self.convs = nn.ModuleList([HGTConv(hidden_dim, hidden_dim, metadata, heads=heads) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, data: HeteroData):
        mri_x = self.mri_project(data["mri"].x)
        x_dict = {"mri": F.relu(self.mri_in(mri_x))}
        if self.gene_mode == "embedding":
            gene_emb = self.gene_embedding(data["gene"].node_id)
            gene_x = torch.cat([gene_emb, data["gene"].x], dim=-1)
            x_dict["gene"] = self.gene_in(gene_x)
        else:
            x_dict["gene"] = F.relu(self.gene_in(data["gene"].x))
        for conv in self.convs:
            x_dict = conv(x_dict, data.edge_index_dict)
            x_dict = {key: F.relu(value) for key, value in x_dict.items()}
        mri_pool = global_mean_pool(x_dict["mri"], data["mri"].batch)
        gene_pool = global_mean_pool(x_dict["gene"], data["gene"].batch)
        return self.classifier(self.dropout(torch.cat([mri_pool, gene_pool], dim=-1)))


def global_mean_pool(x, batch):
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
    out = x.new_zeros((num_graphs, x.size(-1)))
    out.index_add_(0, batch, x)
    count = torch.bincount(batch, minlength=num_graphs).clamp_min(1).to(x.dtype).view(-1, 1)
    return out / count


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
            {"subject_id": str(s), "IDH_label": int(y), "prob_IDH_1": float(p), "pred": int(pr), "threshold": float(threshold)}
            for s, y, p, pr in zip(subjects, labels_np, probs_np, preds_np)
        ]
    return metrics, pred_rows


@torch.no_grad()
def collect_probs(model, loader, device):
    model.eval()
    labels, probs, subjects = [], [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        prob = logits.softmax(dim=-1)[:, 1]
        labels.extend(batch.y.detach().cpu().numpy().tolist())
        probs.extend(prob.detach().cpu().numpy().tolist())
        subjects.extend([str(x) for x in batch.subject_id])
    return labels, probs, subjects


def best_threshold(labels, probs):
    best = None
    for threshold in np.linspace(0.05, 0.95, 91):
        metrics, _ = metrics_from_probs(labels, probs, threshold=float(threshold))
        key = (metrics["balanced_accuracy"], metrics["f1"], metrics["specificity"])
        if best is None or key > best[0]:
            best = (key, float(threshold))
    return best[1]


def train_fold(args, manifest, mri_features, genes, seed, fold, train_idx, test_idx, device):
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
    fit_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), manifest.iloc[train_idx]["IDH_label"].to_numpy(dtype=np.int64)))
    fit_idx = train_idx[fit_pos]
    val_idx = train_idx[val_pos]
    stats = fit_stats(manifest, mri_features, genes, fit_idx)
    train_ds = AblationDataset(manifest, mri_features, genes, fit_idx, *stats, args.gene_mode, args.mri_edge_mode, args.gene_edge_mode)
    val_ds = AblationDataset(manifest, mri_features, genes, val_idx, *stats, args.gene_mode, args.mri_edge_mode, args.gene_edge_mode)
    test_ds = AblationDataset(manifest, mri_features, genes, test_idx, *stats, args.gene_mode, args.mri_edge_mode, args.gene_edge_mode)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = HGTClassifier(
        num_genes=len(genes),
        mri_in_dim=mri_features.shape[-1],
        mri_mode=args.mri_mode,
        mri_proj_dim=args.mri_proj_dim,
        gene_mode=args.gene_mode,
        gene_emb_dim=args.gene_emb_dim,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    y_fit = manifest.iloc[fit_idx]["IDH_label"].to_numpy(dtype=np.int64)
    counts = np.bincount(y_fit, minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    best_state, best_score, best_t = None, -1.0, 0.5
    patience_left = args.patience
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_items = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = F.cross_entropy(logits, batch.y, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total_loss += float(loss.detach().cpu().item()) * batch.y.numel()
            total_items += batch.y.numel()
        yv, pv, _ = collect_probs(model, val_loader, device)
        vt = best_threshold(yv, pv)
        val_metrics, _ = metrics_from_probs(yv, pv, threshold=vt)
        score = val_metrics["balanced_accuracy"]
        history.append(
            {
                "seed": seed,
                "fold": fold,
                "epoch": epoch,
                "train_loss": total_loss / max(total_items, 1),
                "val_balanced_accuracy": score,
                "val_auc": val_metrics["auc"],
                "threshold": vt,
            }
        )
        if score > best_score:
            best_score = score
            best_t = vt
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
        if patience_left <= 0:
            break
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    yt, pt, subjects = collect_probs(model, test_loader, device)
    metrics, pred_rows = metrics_from_probs(yt, pt, subjects, best_t)
    metrics.update({"seed": seed, "fold": fold, "best_val_balanced_accuracy": float(best_score)})
    for row in pred_rows:
        row.update({"seed": seed, "fold": fold})
    return metrics, pred_rows, history


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    seed_df = fold_df.groupby("seed", as_index=False).mean(numeric_only=True)
    rows = []
    for metric in ["auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1"]:
        rows.append({"metric": metric, "mean": float(seed_df[metric].mean()), "std": float(seed_df[metric].std())})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-mode", choices=("medicalnet", "existing"), required=True)
    parser.add_argument("--medicalnet-features", type=Path, default=ROOT / "outputs/medicalnet_region_512_features/medicalnet_region_512_features.npy")
    parser.add_argument("--existing-mri-nodes-dir", type=Path, default=ROOT / "outputs/mri_nodes_5node_extended_stable_best")
    parser.add_argument("--gene-mode", choices=("scalar", "embedding"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--drop-y-duplicates", action="store_true", default=True)
    parser.add_argument("--mri-edge-mode", choices=("full", "self"), default="full")
    parser.add_argument("--gene-edge-mode", choices=("none", "self", "full"), default="self")
    parser.add_argument("--mri-proj-dim", type=int, default=64)
    parser.add_argument("--gene-emb-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    if args.mri_mode == "medicalnet":
        mri_features = np.load(args.medicalnet_features).astype(np.float32)
    else:
        mri_features = load_old_mri(manifest, args.existing_mri_nodes_dir)
    genes = feature_columns(manifest, drop_y_duplicates=args.drop_y_duplicates)
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = vars(args).copy()
    config.update({"num_genes": len(genes), "genes": genes, "mri_feature_shape": list(mri_features.shape), "device": str(device)})
    (args.output / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    fold_rows, pred_rows, hist_rows = [], [], []
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    for seed in seeds:
        set_seed(seed)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
            print(json.dumps({"event": "start_fold", "experiment": args.experiment_name, "seed": seed, "fold": fold}), flush=True)
            metrics, preds, hist = train_fold(args, manifest, mri_features, genes, seed, fold, train_idx, test_idx, device)
            metrics.update({"experiment": args.experiment_name})
            for row in preds:
                row.update({"experiment": args.experiment_name})
            fold_rows.append(metrics)
            pred_rows.extend(preds)
            hist_rows.extend(hist)
            pd.DataFrame(fold_rows).to_csv(args.output / "fold_metrics.csv", index=False)
            pd.DataFrame(pred_rows).to_csv(args.output / "predictions.csv", index=False)
            pd.DataFrame(hist_rows).to_csv(args.output / "training_history.csv", index=False)
            print(json.dumps({"event": "end_fold", **metrics}), flush=True)
    fold_df = pd.DataFrame(fold_rows)
    summary = summarize(fold_df)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
