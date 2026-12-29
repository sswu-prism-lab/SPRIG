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
from torch.utils.data import DataLoader, Dataset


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


def fit_standardizers(manifest: pd.DataFrame, feature_columns: list[str], train_indices, mri_nodes_dir: Path):
    gene = manifest.iloc[train_indices][feature_columns].to_numpy(dtype=np.float32)
    gene_mean = gene.mean(axis=0)
    gene_std = gene.std(axis=0)
    gene_std[gene_std < 1e-6] = 1.0

    mri_arrays = [
        np.load(mri_nodes_dir / f"{row['subject_id']}.npy").astype(np.float32)
        for _, row in manifest.iloc[train_indices].iterrows()
    ]
    mri = np.concatenate(mri_arrays, axis=0)
    mri_mean = mri.mean(axis=0)
    mri_std = mri.std(axis=0)
    mri_std[mri_std < 1e-6] = 1.0
    return gene_mean, gene_std, mri_mean, mri_std


class IDHFeatureDataset(Dataset):
    def __init__(self, manifest, feature_columns, mri_nodes_dir, indices, gene_mean, gene_std, mri_mean, mri_std):
        self.manifest = manifest.reset_index(drop=True)
        self.feature_columns = list(feature_columns)
        self.mri_nodes_dir = Path(mri_nodes_dir)
        self.indices = list(indices)
        self.gene_mean = np.asarray(gene_mean, dtype=np.float32)
        self.gene_std = np.asarray(gene_std, dtype=np.float32)
        self.mri_mean = np.asarray(mri_mean, dtype=np.float32)
        self.mri_std = np.asarray(mri_std, dtype=np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        row = self.manifest.iloc[self.indices[item]]
        subject_id = row["subject_id"]
        gene = row[self.feature_columns].to_numpy(dtype=np.float32)
        gene = (gene - self.gene_mean) / self.gene_std
        mri = np.load(self.mri_nodes_dir / f"{subject_id}.npy").astype(np.float32)
        mri = (mri - self.mri_mean) / self.mri_std
        return {
            "gene": torch.from_numpy(gene),
            "mri": torch.from_numpy(mri),
            "label": torch.tensor(float(row["IDH_label"]), dtype=torch.float32),
            "subject_id": str(subject_id),
        }


class ControlledMessagePassing(nn.Module):
    def __init__(self, gene_dim: int, mri_dim: int, hidden_dim: int, dropout: float, heads: int, variant: str):
        super().__init__()
        self.variant = variant
        self.gene_encoder = nn.Sequential(
            nn.Linear(gene_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.mri_encoder = nn.Sequential(
            nn.Linear(mri_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.cross_attention = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.node_gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.adaptive_gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.gene_head = nn.Linear(hidden_dim, 1)
        self.mri_delta = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, gene, mri):
        gene_h = self.gene_encoder(gene)
        mri_h = self.mri_encoder(mri)

        query = gene_h[:, None, :]
        gate_mean = None
        alpha = None
        confidence = None
        if self.variant in {"selective_gated", "adaptive", "confidence"}:
            gene_repeat = gene_h[:, None, :].expand_as(mri_h)
            gates = torch.sigmoid(self.node_gate(torch.cat([mri_h, gene_repeat], dim=-1)))
            mri_message = mri_h * gates
            gate_mean = gates.mean(dim=(1, 2))
        else:
            mri_message = mri_h

        attended, attn_weights = self.cross_attention(query, mri_message, mri_message, need_weights=True)
        attended = attended[:, 0, :]
        attn_entropy = -(attn_weights.clamp_min(1e-8) * attn_weights.clamp_min(1e-8).log()).sum(dim=-1).squeeze(1)

        if self.variant == "adaptive":
            alpha = torch.sigmoid(self.adaptive_gate(torch.cat([gene_h, attended], dim=-1))).squeeze(-1)
            fused_mri = attended * alpha[:, None]
            final_logit = self.classifier(torch.cat([gene_h, fused_mri, alpha[:, None]], dim=-1)).squeeze(-1)
            aux_logit = self.gene_head(gene_h).squeeze(-1)
        elif self.variant == "confidence":
            gene_logit = self.gene_head(gene_h).squeeze(-1)
            confidence = torch.abs(torch.sigmoid(gene_logit) - 0.5) * 2.0
            delta = self.mri_delta(torch.cat([gene_h, attended], dim=-1)).squeeze(-1)
            final_logit = gene_logit + (1.0 - confidence) * delta
            aux_logit = gene_logit
            alpha = 1.0 - confidence
        else:
            alpha_value = torch.ones(gene_h.size(0), device=gene_h.device)
            final_logit = self.classifier(torch.cat([gene_h, attended, alpha_value[:, None]], dim=-1)).squeeze(-1)
            aux_logit = self.gene_head(gene_h).squeeze(-1)
            alpha = alpha_value

        return {
            "logit": final_logit,
            "aux_logit": aux_logit,
            "gate_mean": gate_mean,
            "alpha": alpha,
            "confidence": confidence,
            "attn_entropy": attn_entropy,
        }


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


def collect(model, loader, device):
    model.eval()
    labels, probs, subjects = [], [], []
    diagnostics = []
    losses = []
    with torch.no_grad():
        for batch in loader:
            gene = batch["gene"].to(device)
            mri = batch["mri"].to(device)
            label = batch["label"].to(device)
            out = model(gene, mri)
            loss = F.binary_cross_entropy_with_logits(out["logit"], label)
            prob = torch.sigmoid(out["logit"])
            losses.append(float(loss.item()) * label.numel())
            labels.extend(label.detach().cpu().numpy().astype(int).tolist())
            probs.extend(prob.detach().cpu().numpy().tolist())
            subjects.extend([str(x) for x in batch["subject_id"]])
            for i in range(label.numel()):
                diagnostics.append({
                    "alpha": float(out["alpha"][i].detach().cpu()) if out["alpha"] is not None else np.nan,
                    "confidence": float(out["confidence"][i].detach().cpu()) if out["confidence"] is not None else np.nan,
                    "gate_mean": float(out["gate_mean"][i].detach().cpu()) if out["gate_mean"] is not None else np.nan,
                    "attn_entropy": float(out["attn_entropy"][i].detach().cpu()),
                })
    return np.asarray(labels), np.asarray(probs), subjects, diagnostics, float(sum(losses) / max(len(labels), 1))


def train_one_fold(args, manifest, feature_columns, train_idx, test_idx, seed, fold, device):
    labels = manifest.iloc[train_idx]["IDH_label"].to_numpy(dtype=np.int64)
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
    fit_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), labels))
    fit_idx = train_idx[fit_pos]
    val_idx = train_idx[val_pos]

    gene_mean, gene_std, mri_mean, mri_std = fit_standardizers(manifest, feature_columns, fit_idx, Path(args.mri_nodes_dir))
    train_ds = IDHFeatureDataset(manifest, feature_columns, args.mri_nodes_dir, fit_idx, gene_mean, gene_std, mri_mean, mri_std)
    val_ds = IDHFeatureDataset(manifest, feature_columns, args.mri_nodes_dir, val_idx, gene_mean, gene_std, mri_mean, mri_std)
    test_ds = IDHFeatureDataset(manifest, feature_columns, args.mri_nodes_dir, test_idx, gene_mean, gene_std, mri_mean, mri_std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    first_subject = manifest.iloc[0]["subject_id"]
    mri_dim = int(np.load(Path(args.mri_nodes_dir) / f"{first_subject}.npy").shape[1])
    model = ControlledMessagePassing(len(feature_columns), mri_dim, args.hidden_dim, args.dropout, args.heads, args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    counts = np.bincount(manifest.iloc[fit_idx]["IDH_label"].to_numpy(dtype=np.int64), minlength=2).astype(np.float32)
    pos_weight = torch.tensor([counts[0] / max(counts[1], 1.0)], dtype=torch.float32, device=device)

    best_state, best_score, best_t, best_epoch = None, -1.0, 0.5, 0
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            gene = batch["gene"].to(device)
            mri = batch["mri"].to(device)
            label = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(gene, mri)
            loss = F.binary_cross_entropy_with_logits(out["logit"], label, pos_weight=pos_weight)
            if args.aux_weight > 0:
                loss = loss + args.aux_weight * F.binary_cross_entropy_with_logits(out["aux_logit"], label, pos_weight=pos_weight)
            if args.gate_l1 > 0 and out["gate_mean"] is not None:
                loss = loss + args.gate_l1 * out["gate_mean"].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        y_val, p_val, _, _, _ = collect(model, val_loader, device)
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
            print(json.dumps({"variant": args.variant, "seed": seed, "fold": fold, "epoch": epoch, "val_balanced_accuracy": score, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if patience_left <= 0:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    y_test, p_test, subjects, diagnostics, loss = collect(model, test_loader, device)
    row = metrics(y_test, p_test, best_t)
    row.update({
        "loss": loss,
        "best_epoch": best_epoch,
        "best_val_balanced_accuracy": best_score,
        "alpha_mean": float(np.nanmean([d["alpha"] for d in diagnostics])),
        "confidence_mean": float(np.nanmean([d["confidence"] for d in diagnostics])),
        "gate_mean": float(np.nanmean([d["gate_mean"] for d in diagnostics])),
        "attn_entropy_mean": float(np.nanmean([d["attn_entropy"] for d in diagnostics])),
    })
    preds = []
    for subject, label, prob, diag in zip(subjects, y_test, p_test, diagnostics):
        preds.append({
            "subject_id": subject,
            "IDH_label": int(label),
            "prob_IDH_1": float(prob),
            "pred": int(prob >= best_t),
            "threshold": float(best_t),
            **diag,
        })
    return row, preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--mri-nodes-dir", default="outputs/mri_nodes_5node_attention_stable_best")
    parser.add_argument("--output", default="outputs/controlled_message_passing")
    parser.add_argument("--variant", choices=("single_step", "selective_gated", "adaptive", "confidence"), required=True)
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--aux-weight", type=float, default=0.2)
    parser.add_argument("--gate-l1", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    feature_columns = [c for c in manifest.columns if c not in METADATA_COLUMNS]
    y = manifest["IDH_label"].to_numpy(dtype=np.int64)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"variant": args.variant, "device": str(device), "subjects": len(manifest), "feature_columns": len(feature_columns)}, ensure_ascii=False), flush=True)

    all_rows, all_preds = [], []
    for seed in seeds:
        set_seed(seed)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
            row, preds = train_one_fold(args, manifest, feature_columns, train_idx, test_idx, seed, fold, device)
            row.update({"variant": args.variant, "seed": seed, "fold": fold})
            all_rows.append(row)
            for pred in preds:
                pred.update({"variant": args.variant, "seed": seed, "fold": fold})
                all_preds.append(pred)

    metrics_df = pd.DataFrame(all_rows)
    metrics_df.to_csv(output_dir / "fold_metrics.csv", index=False)
    pd.DataFrame(all_preds).to_csv(output_dir / "predictions.csv", index=False)
    seed_metrics = metrics_df.groupby(["variant", "seed"], as_index=False).mean(numeric_only=True)
    mean = seed_metrics.drop(columns=["seed"], errors="ignore").mean(numeric_only=True).to_dict()
    std = seed_metrics.drop(columns=["seed"], errors="ignore").std(numeric_only=True).to_dict()
    summary = {"variant": args.variant, "seeds": seeds, "mean": mean, "std": std}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([{"variant": args.variant, **mean, **{f"{k}_std": v for k, v in std.items()}}]).to_csv(output_dir / "summary.csv", index=False)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
