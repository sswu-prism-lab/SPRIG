"""Fine-tune the segmentation-pretrained 3D MRI encoder with an IDH loss.

This is an MRI-only diagnostic experiment:
Raw 4-modal BraTS MRI -> segmentation-pretrained UNet -> pooled bottleneck feature
-> learnable projection/classification head -> IDH prediction.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.networks.nets import UNet
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
IMAGE_KEYS = ("flair", "t1", "t1ce", "t2")
BOTTLE_FEATURE_MODULE = "model.1.submodule.1.submodule.1.submodule.1.submodule"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def normalize(image: np.ndarray) -> np.ndarray:
    nonzero = image != 0
    if not nonzero.any():
        return image.astype(np.float32)
    values = image[nonzero]
    return ((image - values.mean()) / max(values.std(), 1e-6)).astype(np.float32)


def crop_foreground(images: np.ndarray, margin: int = 8) -> np.ndarray:
    mask = np.any(images != 0, axis=0)
    if not mask.any():
        return images
    coords = np.argwhere(mask)
    lo = np.maximum(coords.min(axis=0) - margin, 0)
    hi = np.minimum(coords.max(axis=0) + margin + 1, np.asarray(mask.shape))
    return images[:, lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]


def load_image(row: dict, resize: int) -> torch.Tensor:
    images = np.stack([normalize(nib.load(row[key]).get_fdata(dtype=np.float32)) for key in IMAGE_KEYS])
    images = crop_foreground(images)
    tensor = torch.from_numpy(images[None])
    tensor = F.interpolate(tensor, size=(resize, resize, resize), mode="trilinear", align_corners=False)
    return tensor[0].contiguous()


class IDHMriDataset(Dataset):
    def __init__(self, rows: list[dict], indices, resize: int, augment: bool, cache: bool):
        self.rows = rows
        self.indices = list(indices)
        self.resize = resize
        self.augment = augment
        self.cache = cache
        self._cache: dict[int, torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.indices)

    def _image(self, row_index: int) -> torch.Tensor:
        if self.cache and row_index in self._cache:
            return self._cache[row_index].clone()
        image = load_image(self.rows[row_index], self.resize)
        if self.cache:
            self._cache[row_index] = image.clone()
        return image

    def __getitem__(self, item: int):
        row_index = self.indices[item]
        row = self.rows[row_index]
        image = self._image(row_index)
        if self.augment:
            for axis in (1, 2, 3):
                if random.random() < 0.5:
                    image = torch.flip(image, dims=(axis,))
        label = torch.tensor(int(row["IDH_label"]), dtype=torch.long)
        return image, label, str(row["subject_id"])


def make_unet() -> UNet:
    return UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(24, 48, 96, 192, 384),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )


class MRIEncoderIDHClassifier(nn.Module):
    def __init__(self, checkpoint: Path, hidden_dim: int, dropout: float, freeze_encoder: bool):
        super().__init__()
        self.backbone = make_unet()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.backbone.load_state_dict(state["model"])
        self.feature: torch.Tensor | None = None
        modules = dict(self.backbone.named_modules())
        if BOTTLE_FEATURE_MODULE not in modules:
            raise KeyError(f"Cannot find bottleneck module: {BOTTLE_FEATURE_MODULE}")
        modules[BOTTLE_FEATURE_MODULE].register_forward_hook(self._save_feature)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )
        if freeze_encoder:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def _save_feature(self, _module, _inputs, output):
        self.feature = output

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self.feature = None
        _ = self.backbone(image)
        if self.feature is None:
            raise RuntimeError("Bottleneck hook did not capture a feature tensor.")
        pooled = self.pool(self.feature).flatten(1)
        return self.head(pooled)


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
    best_key, best_t = None, 0.5
    for threshold in np.linspace(0.05, 0.95, 91):
        row = metric_row(y_true, prob, float(threshold))
        key = (row["balanced_accuracy"], row["auc"], row["f1"], row["specificity"])
        if best_key is None or key > best_key:
            best_key, best_t = key, float(threshold)
    return best_t


@torch.no_grad()
def collect_probs(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    labels, probs, subjects = [], [], []
    for image, label, subject_id in loader:
        image = image.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(image)
        probs.extend(logits.softmax(dim=-1)[:, 1].detach().cpu().numpy().tolist())
        labels.extend(label.numpy().tolist())
        subjects.extend(list(subject_id))
    return np.asarray(labels, dtype=np.int64), np.asarray(probs, dtype=np.float32), subjects


def train_fold(args, rows, y, train_idx, test_idx, seed: int, fold: int, device: torch.device):
    inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold)
    fit_pos, val_pos = next(inner.split(np.zeros(len(train_idx)), y[train_idx]))
    fit_idx = train_idx[fit_pos]
    val_idx = train_idx[val_pos]

    train_ds = IDHMriDataset(rows, fit_idx, args.resize, augment=True, cache=args.cache_images)
    val_ds = IDHMriDataset(rows, val_idx, args.resize, augment=False, cache=args.cache_images)
    test_ds = IDHMriDataset(rows, test_idx, args.resize, augment=False, cache=args.cache_images)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=max(0, args.workers // 2), pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=max(0, args.workers // 2), pin_memory=True)

    model = MRIEncoderIDHClassifier(args.checkpoint, args.hidden_dim, args.dropout, args.freeze_encoder).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    counts = np.bincount(y[fit_idx], minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best_state = None
    best_score = -1.0
    best_t = 0.5
    patience_left = args.patience
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for image, label, _subject_id in train_loader:
            image = image.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp and device.type == "cuda"):
                logits = model(image)
                loss = F.cross_entropy(logits, label, weight=weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu().item())
        y_val, p_val, _ = collect_probs(model, val_loader, device, args.amp)
        threshold = best_threshold(y_val, p_val)
        val_metrics = metric_row(y_val, p_val, threshold)
        score = val_metrics["balanced_accuracy"]
        history.append({
            "seed": seed,
            "fold": fold,
            "epoch": epoch,
            "train_loss": total_loss / max(len(train_loader), 1),
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_auc": val_metrics["auc"],
            "val_specificity": val_metrics["specificity"],
            "threshold": threshold,
        })
        if score > best_score:
            best_score = score
            best_t = threshold
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            patience_left = args.patience
        else:
            patience_left -= 1
        if args.log_every and (epoch == 1 or epoch % args.log_every == 0):
            print(json.dumps(history[-1]), flush=True)
        if patience_left <= 0:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    y_test, p_test, subjects = collect_probs(model, test_loader, device, args.amp)
    metrics = metric_row(y_test, p_test, best_t)
    metrics.update({"seed": seed, "fold": fold, "best_val_balanced_accuracy": float(best_score)})
    predictions = [
        {
            "subject_id": subject,
            "IDH_label": int(label),
            "prob_IDH_1": float(prob),
            "pred": int(prob >= best_t),
            "threshold": float(best_t),
            "seed": seed,
            "fold": fold,
        }
        for subject, label, prob in zip(subjects, y_test, p_test)
    ]
    return metrics, predictions, history


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    seed_df = fold_df.groupby("seed", as_index=False).mean(numeric_only=True)
    mean = seed_df.drop(columns=["seed", "fold"], errors="ignore").mean(numeric_only=True)
    std = seed_df.drop(columns=["seed", "fold"], errors="ignore").std(numeric_only=True)
    rows = []
    for metric in ["auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1"]:
        rows.append({"metric": metric, "mean": float(mean.get(metric, np.nan)), "std": float(std.get(metric, np.nan))})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/segmentation_pretrain_stable/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/mri_encoder_idh_finetune")
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--resize", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--freeze-encoder", action="store_true", help="Train only the IDH head; no encoder fine-tuning.")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--cache-images", action="store_true")
    parser.add_argument("--max-seeds", type=int, default=0)
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    args.amp = not args.no_amp

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for this experiment.")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8")))
    y = np.asarray([int(row["IDH_label"]) for row in rows], dtype=np.int64)
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    if args.max_seeds:
        seeds = seeds[: args.max_seeds]

    device = torch.device("cuda")
    all_metrics, all_predictions, all_history = [], [], []
    for seed in seeds:
        set_seed(seed)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
            if args.max_folds and fold > args.max_folds:
                break
            print(json.dumps({"event": "start_fold", "seed": seed, "fold": fold}), flush=True)
            metrics, predictions, history = train_fold(args, rows, y, train_idx, test_idx, seed, fold, device)
            all_metrics.append(metrics)
            all_predictions.extend(predictions)
            all_history.extend(history)
            pd.DataFrame(all_metrics).to_csv(args.output / "fold_metrics.csv", index=False)
            pd.DataFrame(all_predictions).to_csv(args.output / "predictions.csv", index=False)
            pd.DataFrame(all_history).to_csv(args.output / "training_history.csv", index=False)
            print(json.dumps({"event": "end_fold", **metrics}), flush=True)

    fold_df = pd.DataFrame(all_metrics)
    summary = summarize(fold_df)
    fold_df.to_csv(args.output / "fold_metrics.csv", index=False)
    pd.DataFrame(all_predictions).to_csv(args.output / "predictions.csv", index=False)
    pd.DataFrame(all_history).to_csv(args.output / "training_history.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    (args.output / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    print(summary.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
