"""Region-wise 512-dimensional MRI features from a frozen, pretrained MedicalNet 3D ResNet.

For every patient and region, the four modalities are z-scored over their nonzero voxels, masked
with the region, cropped to it, resized to a cube, and encoded. MedicalNet has one input channel;
its first convolution is repeated for the four modalities and divided by four.

MedicalNet and its weights are not part of this repository: https://github.com/Tencent/MedicalNet
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..data import MODALITIES, REGIONS
from ..experiments.common import DEFAULT_FEATURES, DEFAULT_MANIFEST
from ..training import set_seed
from .brats import find_volume

# BraTS labels. Some pipelines store enhancing tumor as 3 instead of 4.
REGION_LABELS = {"core": (1,), "edema": (2,), "enhancing": (3, 4)}
CROP_MARGIN = 8  # voxels


def normalize(image: np.ndarray) -> np.ndarray:
    """Z-score with the statistics of the nonzero voxels."""
    nonzero = image[image != 0]
    if nonzero.size == 0:
        return image.astype(np.float32)
    return ((image - nonzero.mean()) / max(nonzero.std(), 1e-6)).astype(np.float32)


def crop_to_mask(images: np.ndarray, mask: np.ndarray, margin: int = CROP_MARGIN) -> np.ndarray:
    """Crop (C, X, Y, Z) images to the bounding box of the mask. An empty mask leaves them unchanged."""
    if not mask.any():
        return images
    coordinates = np.argwhere(mask)
    low = np.maximum(coordinates.min(axis=0) - margin, 0)
    high = coordinates.max(axis=0) + margin + 1
    return images[(slice(None), *(slice(a, b) for a, b in zip(low, high)))]


class RegionVolumeDataset(Dataset):
    """Region crops (R, C, S, S, S) and a flag for each region that is empty in the segmentation."""

    def __init__(self, manifest: pd.DataFrame, size: int):
        self.manifest = manifest
        self.size = size

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int):
        row = self.manifest.iloc[index]
        import nibabel as nib

        images = np.stack([normalize(nib.load(row[name]).get_fdata(dtype=np.float32)) for name in MODALITIES])
        segmentation_path = row["seg"] if "seg" in row else find_volume(Path(row["subject_dir"]), "seg")
        segmentation = nib.load(segmentation_path).get_fdata(dtype=np.float32).astype(np.int16)
        crops, empty = [], []
        for region in REGIONS:
            mask = np.isin(segmentation, REGION_LABELS[region])
            crop = torch.from_numpy(crop_to_mask(images * mask, mask))
            crops.append(F.interpolate(crop[None], size=(self.size,) * 3, mode="trilinear", align_corners=False)[0])
            empty.append(not mask.any())
        return torch.stack(crops), torch.tensor(empty)


# ----------------------------------------------------------------------------------------- network


def build_medicalnet(root: Path, depth: int, shortcut_type: str) -> nn.Module:
    """Create the ResNet from a local clone of MedicalNet."""
    sys.path.insert(0, str(root))
    resnet = importlib.import_module("models.resnet")
    # The original shortcut function assumes CUDA tensors.
    resnet.downsample_basic_block = _downsample_basic_block
    return getattr(resnet, f"resnet{depth}")(
        sample_input_W=112,
        sample_input_H=112,
        sample_input_D=112,
        shortcut_type=shortcut_type,
        no_cuda=False,
        num_seg_classes=1,
    )


def _downsample_basic_block(x: torch.Tensor, planes: int, stride: int, no_cuda: bool = False) -> torch.Tensor:
    out = F.avg_pool3d(x, kernel_size=1, stride=stride)
    return F.pad(out, (0, 0, 0, 0, 0, 0, 0, planes - out.size(1)))


def load_pretrained(model: nn.Module, weights: Path) -> tuple[list[str], list[str]]:
    """Load a MedicalNet checkpoint. Returns the missing and the unexpected keys."""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)  # use trusted files only
    state = checkpoint.get("state_dict", checkpoint)
    state = {name.removeprefix("module."): value for name, value in state.items()}
    if not state.keys() & model.state_dict().keys():
        raise ValueError(f"{weights} has no weights of this network; check --depth")
    missing, unexpected = model.load_state_dict(state, strict=False)
    return list(missing), list(unexpected)


def expand_input_channels(conv: nn.Conv3d, channels: int) -> nn.Conv3d:
    """Repeat a one-channel convolution so that identical channels give the original activation."""
    expanded = nn.Conv3d(
        channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        expanded.weight.copy_(conv.weight.repeat(1, channels, 1, 1, 1) / channels)
        if conv.bias is not None:
            expanded.bias.copy_(conv.bias)
    return expanded


class PooledLayer4(nn.Module):
    """Global average of the last residual stage."""

    def __init__(self, resnet: nn.Module):
        super().__init__()
        self.resnet = resnet
        self.output = None
        resnet.layer4.register_forward_hook(self._keep_output)

    def _keep_output(self, _module, _inputs, output) -> None:
        self.output = output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.resnet(x)
        return F.adaptive_avg_pool3d(self.output, 1).flatten(1)


# ------------------------------------------------------------------------------------ command line


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--medicalnet-root", type=Path, required=True, help="clone of Tencent/MedicalNet")
    parser.add_argument("--weights", type=Path, required=True, help="for example resnet_18_23dataset.pth")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_FEATURES.parent)
    parser.add_argument("--depth", type=int, default=18, choices=(10, 18, 34), help="depths with 512 output channels")
    parser.add_argument("--shortcut-type", default="B")
    parser.add_argument("--resize", type=int, default=112)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("Feature extraction runs in half precision and needs a CUDA GPU.")
    set_seed(args.seed)
    manifest = pd.read_csv(args.manifest)
    resnet = build_medicalnet(args.medicalnet_root, args.depth, args.shortcut_type)
    missing, unexpected = load_pretrained(resnet, args.weights)
    resnet.conv1 = expand_input_channels(resnet.conv1, len(MODALITIES))
    encoder = PooledLayer4(resnet).cuda().eval()

    loader = DataLoader(RegionVolumeDataset(manifest, args.resize), args.batch_size, num_workers=args.workers)
    features, empty = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for volumes, empty_regions in loader:
            encoded = encoder(volumes.flatten(0, 1).cuda()).float().cpu().numpy()
            features.append(encoded.reshape(len(volumes), len(REGIONS), -1))
            empty.append(empty_regions.numpy())
            print(f"{sum(map(len, features))}/{len(manifest)} patients", flush=True)
    save_features(np.concatenate(features), np.concatenate(empty), manifest, args.output)
    config = {name: value for name, value in vars(args).items() if not callable(value)}
    config |= {"regions": REGIONS, "missing_keys": missing, "unexpected_keys": unexpected}
    (args.output / "feature_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")


def save_features(features: np.ndarray, empty: np.ndarray, manifest: pd.DataFrame, output: Path) -> None:
    """The array that the experiments read, and a table of empty regions."""
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / DEFAULT_FEATURES.name, features.astype(np.float32))
    table = pd.DataFrame(empty, columns=[f"{region}_empty" for region in REGIONS])
    table.insert(0, "subject_id", manifest["subject_id"])
    table.to_csv(output / "empty_regions.csv", index=False)
