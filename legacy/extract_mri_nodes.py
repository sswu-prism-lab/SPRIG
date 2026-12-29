"""Infer 59 target masks and create MRI region nodes per patient.

Default nodes are NCR/NET core (BraTS 1), edema (2), and enhancing tumor (4->3).
The hierarchical preset adds whole tumor and tumor core nodes.
Each has 17+ features: normalized volume plus modality statistics, optional
morphology, subregion, and attention-like summaries.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet

ROOT = Path(__file__).resolve().parent
MODALITIES = ("flair", "t1", "t1ce", "t2")
REGION_PRESETS = {
    "3node": ("core", "edema", "enhancing"),
    "5node": ("whole_tumor", "tumor_core", "core", "edema", "enhancing"),
}


def model() -> UNet:
    return UNet(spatial_dims=3, in_channels=4, out_channels=4, channels=(24, 48, 96, 192, 384), strides=(2, 2, 2, 2), num_res_units=2)


def normalize(image: np.ndarray) -> np.ndarray:
    nonzero = image != 0
    if not nonzero.any(): return image.astype(np.float32)
    values = image[nonzero]
    return ((image - values.mean()) / max(values.std(), 1e-6)).astype(np.float32)


def region_mask(prediction: np.ndarray, region: str) -> np.ndarray:
    if region == "whole_tumor":
        return np.isin(prediction, (1, 2, 3))
    if region == "tumor_core":
        return np.isin(prediction, (1, 3))
    if region == "core":
        return prediction == 1
    if region == "edema":
        return prediction == 2
    if region == "enhancing":
        return prediction == 3
    raise ValueError(f"Unknown region: {region}")


def safe_centroid(mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return np.zeros(3, dtype=np.float32)
    shape = np.asarray(mask.shape, dtype=np.float32)
    return (coords.mean(axis=0) / np.maximum(shape - 1, 1)).astype(np.float32)


def safe_bbox_size(mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return np.zeros(3, dtype=np.float32)
    shape = np.asarray(mask.shape, dtype=np.float32)
    size = coords.max(axis=0) - coords.min(axis=0) + 1
    return (size / np.maximum(shape, 1)).astype(np.float32)


def morphology_features(mask: np.ndarray, whole_mask: np.ndarray, core_mask: np.ndarray) -> list[float]:
    volume = float(mask.sum())
    whole_volume = float(max(whole_mask.sum(), 1))
    core_volume = float(max(core_mask.sum(), 1))
    centroid = safe_centroid(mask)
    whole_centroid = safe_centroid(whole_mask)
    core_centroid = safe_centroid(core_mask)
    bbox = safe_bbox_size(mask)
    diag = float(np.sqrt(3.0))
    return [
        volume / whole_volume,
        volume / core_volume,
        *[float(x) for x in centroid],
        *[float(x) for x in bbox],
        float(np.linalg.norm(centroid - whole_centroid) / diag),
        float(np.linalg.norm(centroid - core_centroid) / diag),
    ]


def erode6(mask: np.ndarray) -> np.ndarray:
    """One-step 6-neighborhood binary erosion without scipy dependency."""
    if not mask.any():
        return mask.copy()
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    center = padded[1:-1, 1:-1, 1:-1]
    return (
        center
        & padded[:-2, 1:-1, 1:-1]
        & padded[2:, 1:-1, 1:-1]
        & padded[1:-1, :-2, 1:-1]
        & padded[1:-1, 2:, 1:-1]
        & padded[1:-1, 1:-1, :-2]
        & padded[1:-1, 1:-1, 2:]
    )


def safe_stats(image: np.ndarray, mask: np.ndarray, percentiles: tuple[int, ...] = (10, 90)) -> tuple[float, float, list[float]]:
    values = image[mask]
    if values.size == 0:
        return 0.0, 0.0, [0.0] * len(percentiles)
    return float(values.mean()), float(values.std()), [float(x) for x in np.percentile(values, percentiles)]


def top_fraction_mean(values: np.ndarray, fraction: float) -> float:
    if values.size == 0:
        return 0.0
    count = max(1, int(np.ceil(values.size * fraction)))
    return float(np.partition(values, -count)[-count:].mean())


def feature_names(feature_set: str) -> list[str]:
    names = ["volume_fraction"]
    for modality in MODALITIES:
        names.extend([f"{modality}_mean", f"{modality}_std", f"{modality}_p10", f"{modality}_p90"])
    if feature_set in {"morph", "extended", "subregion", "attention"}:
        names.extend([
            "region_to_whole_volume_ratio",
            "region_to_tumor_core_volume_ratio",
            "centroid_i",
            "centroid_j",
            "centroid_k",
            "bbox_i",
            "bbox_j",
            "bbox_k",
            "distance_to_whole_centroid",
            "distance_to_tumor_core_centroid",
        ])
    if feature_set in {"extended", "subregion", "attention"}:
        names.extend([
            "edema_to_whole_volume_ratio",
            "tumor_core_to_whole_volume_ratio",
            "enhancing_to_tumor_core_volume_ratio",
            "core_to_tumor_core_volume_ratio",
            "enhancing_to_whole_volume_ratio",
        ])
        for modality in MODALITIES:
            names.extend([
                f"{modality}_mean_minus_whole",
                f"{modality}_mean_minus_tumor_core",
                f"{modality}_mean_over_whole",
                f"{modality}_mean_over_tumor_core",
            ])
    if feature_set in {"subregion", "attention"}:
        names.extend(["boundary_fraction_of_region", "inner_fraction_of_region"])
        for modality in MODALITIES:
            names.extend([
                f"{modality}_boundary_mean",
                f"{modality}_inner_mean",
                f"{modality}_boundary_minus_inner",
                f"{modality}_boundary_std",
                f"{modality}_inner_std",
            ])
    if feature_set == "attention":
        for modality in MODALITIES:
            names.extend([
                f"{modality}_top10_mean",
                f"{modality}_top25_mean",
                f"{modality}_max",
                f"{modality}_p90_minus_p50",
                f"{modality}_p90_minus_p10",
                f"{modality}_top10_minus_region_mean",
            ])
    return names


def feature_matrix(images: np.ndarray, prediction: np.ndarray, regions: tuple[str, ...], feature_set: str) -> np.ndarray:
    output = []
    whole_mask = region_mask(prediction, "whole_tumor")
    tumor_core_mask = region_mask(prediction, "tumor_core")
    edema_mask = region_mask(prediction, "edema")
    core_mask = region_mask(prediction, "core")
    enhancing_mask = region_mask(prediction, "enhancing")

    def safe_mean(image: np.ndarray, mask: np.ndarray) -> float:
        values = image[mask]
        return float(values.mean()) if values.size else 0.0

    whole_volume = float(max(whole_mask.sum(), 1))
    tumor_core_volume = float(max(tumor_core_mask.sum(), 1))
    global_ratios = [
        float(edema_mask.sum()) / whole_volume,
        float(tumor_core_mask.sum()) / whole_volume,
        float(enhancing_mask.sum()) / tumor_core_volume,
        float(core_mask.sum()) / tumor_core_volume,
        float(enhancing_mask.sum()) / whole_volume,
    ]
    whole_means = [safe_mean(image, whole_mask) for image in images]
    tumor_core_means = [safe_mean(image, tumor_core_mask) for image in images]

    for region in regions:
        mask = region_mask(prediction, region)
        features: list[float] = [float(mask.mean())]
        region_means = []
        for image in images:
            mean, std, percentiles = safe_stats(image, mask, (10, 90))
            region_means.append(mean)
            features.extend([mean, std, *percentiles])
        if feature_set in {"morph", "extended", "subregion", "attention"}:
            features.extend(morphology_features(mask, whole_mask, tumor_core_mask))
        if feature_set in {"extended", "subregion", "attention"}:
            features.extend(global_ratios)
            for region_mean, whole_mean, tumor_core_mean in zip(region_means, whole_means, tumor_core_means):
                features.extend([
                    region_mean - whole_mean,
                    region_mean - tumor_core_mean,
                    region_mean / max(abs(whole_mean), 1e-6),
                    region_mean / max(abs(tumor_core_mean), 1e-6),
                ])
        if feature_set in {"subregion", "attention"}:
            inner_mask = erode6(mask)
            boundary_mask = mask & ~inner_mask
            region_volume = float(max(mask.sum(), 1))
            features.extend([float(boundary_mask.sum()) / region_volume, float(inner_mask.sum()) / region_volume])
            for image in images:
                boundary_mean, boundary_std, _ = safe_stats(image, boundary_mask)
                inner_mean, inner_std, _ = safe_stats(image, inner_mask)
                features.extend([boundary_mean, inner_mean, boundary_mean - inner_mean, boundary_std, inner_std])
        if feature_set == "attention":
            for image, region_mean in zip(images, region_means):
                values = image[mask]
                if values.size == 0:
                    features.extend([0.0] * 6)
                else:
                    p10, p50, p90 = [float(x) for x in np.percentile(values, [10, 50, 90])]
                    top10 = top_fraction_mean(values, 0.10)
                    top25 = top_fraction_mean(values, 0.25)
                    features.extend([top10, top25, float(values.max()), p90 - p50, p90 - p10, top10 - region_mean])
        output.append(features)
    return np.asarray(output, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/manifests/target_59_idh_hgt.csv")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "outputs/segmentation_pretrain/best.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/mri_nodes")
    parser.add_argument("--regions", choices=sorted(REGION_PRESETS), default="3node")
    parser.add_argument("--feature-set", choices=("basic", "morph", "extended", "subregion", "attention"), default="basic")
    parser.add_argument("--patch", type=int, default=96)
    args = parser.parse_args()
    regions = REGION_PRESETS[args.regions]
    args.output.mkdir(parents=True, exist_ok=True)
    net = model().cuda().eval()
    net.load_state_dict(torch.load(args.checkpoint, map_location="cuda", weights_only=True)["model"])
    rows = list(csv.DictReader(args.manifest.open(encoding="utf-8")))
    names = feature_names(args.feature_set)
    fields = ["subject_id", "region", *[f"f{i}" for i in range(len(names))]]
    result = []
    for index, row in enumerate(rows, start=1):
        images = np.stack([normalize(nib.load(row[key]).get_fdata(dtype=np.float32)) for key in MODALITIES])
        tensor = torch.from_numpy(images)[None].cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            logits = sliding_window_inference(tensor, (args.patch,) * 3, 1, net, overlap=0.5)
        prediction = torch.argmax(logits, dim=1)[0].cpu().numpy()
        nodes = feature_matrix(images, prediction, regions, args.feature_set)
        np.save(args.output / f"{row['subject_id']}.npy", nodes)
        result.extend({"subject_id": row["subject_id"], "region": region, **{f"f{i}": float(value) for i, value in enumerate(node)}} for region, node in zip(regions, nodes))
        print(f"{index}/{len(rows)} {row['subject_id']}", flush=True)
    with (args.output / "mri_region_nodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(result)
    (args.output / "feature_names.json").write_text(json.dumps({"regions": regions, "features": names}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
