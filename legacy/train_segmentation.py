"""Pretrain a 3D BraTS segmentation encoder using only external_276 manifest."""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from monai.data import DataLoader, Dataset
from monai.inferers import sliding_window_inference
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.networks.nets import UNet
from monai.transforms import (
    Compose, CropForegroundd, EnsureChannelFirstd, EnsureTyped, Lambdad, LoadImaged,
    NormalizeIntensityd, RandFlipd, RandRotate90d, RandSpatialCropd,
)


ROOT = Path(__file__).resolve().parent
IMAGE_KEYS = ["flair", "t1", "t1ce", "t2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/manifests/external_276_segmentation.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/segmentation_pretrain")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", type=Path, default=None, help="Resume from a saved last.pt checkpoint.")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision for numerical debugging/stability.")
    parser.add_argument("--max-train-batches", type=int, default=0, help="0 uses all batches; nonzero is a smoke-test cap.")
    parser.add_argument("--max-val-batches", type=int, default=0, help="0 uses all batches; nonzero is a smoke-test cap.")
    return parser.parse_args()


def remap_label(label: np.ndarray) -> np.ndarray:
    # BraTS labels: 0 background, 1 NCR/NET core, 2 edema, 4 enhancing tumor.
    return np.where(label == 4, 3, label).astype(np.int64)


def compose_train(patch: int) -> Compose:
    return Compose([
        LoadImaged(keys=[*IMAGE_KEYS, "seg"]), EnsureChannelFirstd(keys=[*IMAGE_KEYS, "seg"]),
        NormalizeIntensityd(keys=IMAGE_KEYS, nonzero=True, channel_wise=True),
        Lambdad(keys="seg", func=remap_label),
        CropForegroundd(keys=[*IMAGE_KEYS, "seg"], source_key="flair"),
        RandSpatialCropd(keys=[*IMAGE_KEYS, "seg"], roi_size=(patch,) * 3, random_size=False),
        RandFlipd(keys=[*IMAGE_KEYS, "seg"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=[*IMAGE_KEYS, "seg"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=[*IMAGE_KEYS, "seg"], prob=0.5, spatial_axis=2),
        RandRotate90d(keys=[*IMAGE_KEYS, "seg"], prob=0.5, max_k=3), EnsureTyped(keys=[*IMAGE_KEYS, "seg"]),
    ])


def compose_val() -> Compose:
    return Compose([
        LoadImaged(keys=[*IMAGE_KEYS, "seg"]), EnsureChannelFirstd(keys=[*IMAGE_KEYS, "seg"]),
        NormalizeIntensityd(keys=IMAGE_KEYS, nonzero=True, channel_wise=True),
        Lambdad(keys="seg", func=remap_label), EnsureTyped(keys=[*IMAGE_KEYS, "seg"]),
    ])


def image_from_batch(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([batch[key] for key in IMAGE_KEYS], dim=1)


def labels_to_onehot(labels: torch.Tensor, classes: int = 4) -> torch.Tensor:
    if labels.ndim == 5 and labels.shape[1] == 1:
        labels = labels[:, 0]
    return torch.nn.functional.one_hot(labels.long().clamp_min(0).clamp_max(classes - 1), num_classes=classes).permute(0, 4, 1, 2, 3)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required.")
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8")))
    random.Random(args.seed).shuffle(rows)
    val_count = max(1, round(len(rows) * args.val_fraction))
    val_rows, train_rows = rows[:val_count], rows[val_count:]
    (args.output / "split.json").write_text(json.dumps({"train": [r["subject_id"] for r in train_rows], "val": [r["subject_id"] for r in val_rows]}, indent=2))
    train_loader = DataLoader(Dataset(train_rows, compose_train(args.patch)), batch_size=1, shuffle=True,
                              num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(Dataset(val_rows, compose_val()), batch_size=1, num_workers=max(0, args.workers // 2), pin_memory=True)
    device = torch.device("cuda")
    model = UNet(spatial_dims=3, in_channels=4, out_channels=4, channels=(24, 48, 96, 192, 384), strides=(2, 2, 2, 2), num_res_units=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = DiceLoss(to_onehot_y=True, softmax=True, include_background=False)
    best = -1.0
    log_path = args.output / "metrics.jsonl"
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                best = max(best, float(json.loads(line).get("val_mean_dice", -1.0)))

    start_epoch = 1
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(json.dumps({"resumed_from": str(args.resume), "start_epoch": start_epoch, "target_epoch": args.epochs, "best_so_far": best}), flush=True)
        if start_epoch > args.epochs:
            print(json.dumps({"already_complete": True, "last_epoch": start_epoch - 1, "target_epoch": args.epochs}), flush=True)
            return

    for epoch in range(start_epoch, args.epochs + 1):
        model.train(); total_loss = 0.0
        train_batches = 0
        skipped_batches = 0
        for batch in train_loader:
            image, label = image_from_batch(batch).to(device), batch["seg"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=not args.no_amp):
                logits = model(image); loss = loss_fn(logits, label)
            if not torch.isfinite(loss):
                skipped_batches += 1
                continue
            if args.no_amp:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer); scaler.update()
            total_loss += loss.item(); train_batches += 1
            if args.max_train_batches and train_batches >= args.max_train_batches: break
        model.eval(); metric = DiceMetric(include_background=False, reduction="mean")
        with torch.no_grad():
            val_batches = 0
            for batch in val_loader:
                image, label = image_from_batch(batch).to(device), batch["seg"].to(device)
                logits = sliding_window_inference(image, (args.patch,) * 3, 1, model, overlap=0.5)
                prediction = torch.argmax(logits, dim=1)
                metric(y_pred=labels_to_onehot(prediction), y=labels_to_onehot(label))
                val_batches += 1
                if args.max_val_batches and val_batches >= args.max_val_batches: break
        dice = float(metric.aggregate().item()); metric.reset()
        result = {"epoch": epoch, "train_loss": total_loss / max(train_batches, 1), "val_mean_dice": dice,
                  "train_batches": train_batches, "skipped_batches": skipped_batches, "val_batches": val_batches,
                  "lr": args.lr, "amp": not args.no_amp, "grad_clip": args.grad_clip}
        with log_path.open("a", encoding="utf-8") as handle: handle.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "metrics": result}, args.output / "last.pt")
        if dice > best:
            best = dice; torch.save({"epoch": epoch, "model": model.state_dict(), "metrics": result}, args.output / "best.pt")
    print(json.dumps({"best_val_mean_dice": best, "output": str(args.output)}))


if __name__ == "__main__":
    main()
