import csv
import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from sprig.cli import main
from sprig.preprocessing.medicalnet import RegionVolumeDataset, crop_to_mask, expand_input_channels, normalize

COLUMNS = ["BraTS_2019_subject_ID", "IDH_label", "TP53_x", "TP53_y", "IDH1_x", "mean"]


@pytest.fixture
def brats(tmp_path):
    """Two HGG and two LGG subjects with small volumes; the last one has no enhancing tumor."""
    rng = np.random.default_rng(0)
    for name in ("HGG/A", "HGG/B", "LGG/C", "LGG/D"):
        directory = tmp_path / name
        directory.mkdir(parents=True)
        segmentation = np.zeros((24, 24, 20), np.int16)
        segmentation[8:16, 8:16, 6:14] = 2
        segmentation[10:13, 10:13, 8:11] = 1
        if name != "LGG/D":
            segmentation[13:15, 13:15, 11:13] = 4
        images = {m: rng.integers(1, 500, segmentation.shape).astype(np.int16) for m in ("flair", "t1", "t1ce", "t2")}
        for suffix, volume in {**images, "seg": segmentation}.items():
            nib.save(nib.Nifti1Image(volume, np.eye(4)), directory / f"{directory.name}_{suffix}.nii.gz")
    _write_table(tmp_path / "genomic.csv", ["C", "D"])
    config = {"hgg_root": "HGG", "lgg_root": "LGG", "genomic_manifest": "genomic.csv"}
    (tmp_path / "dataset.json").write_text(json.dumps({key: str(tmp_path / value) for key, value in config.items()}))
    return tmp_path


def _write_table(path, subjects):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows([COLUMNS, *([subject, i % 2, 1, 1, i % 2, 0.5] for i, subject in enumerate(subjects))])


def test_prepare_cohort_excludes_leakage(brats):
    main(["prepare-cohort", "--config", str(brats / "dataset.json"), "--output", str(brats / "out")])
    target = pd.read_csv(brats / "out/target_2_idh_hgt.csv")
    external = pd.read_csv(brats / "out/external_2_segmentation.csv")
    assert target["subject_id"].tolist() == ["C", "D"]
    assert external["subject_id"].tolist() == ["A", "B"]
    assert "TP53_x" in target and not {"IDH1_x", "mean"} & set(target)


def test_merge_genomics_rejects_known_subjects(brats):
    options = ["merge-genomics", "--config", str(brats / "dataset.json"), "--external", str(brats / "new.csv")]
    _write_table(brats / "new.csv", ["A"])
    main([*options, "--output", str(brats / "merged.csv")])
    assert len(pd.read_csv(brats / "merged.csv")) == 3
    _write_table(brats / "new.csv", ["C"])
    with pytest.raises(ValueError, match="already"):
        main([*options, "--output", str(brats / "merged2.csv")])


def test_region_volumes_and_empty_regions(brats):
    main(["prepare-cohort", "--config", str(brats / "dataset.json"), "--output", str(brats / "out")])
    dataset = RegionVolumeDataset(pd.read_csv(brats / "out/target_2_idh_hgt.csv"), size=16)
    volumes, empty = dataset[0]
    assert volumes.shape == (3, 4, 16, 16, 16) and not empty.any()
    volumes, empty = dataset[1]
    assert empty.tolist() == [False, False, True]
    assert (volumes[2] == 0).all()


def test_normalize_uses_only_nonzero_voxels():
    image = np.array([0.0, 1.0, 2.0, 3.0])
    assert normalize(image)[1:].mean() == pytest.approx(0)


def test_crop_adds_a_margin_and_stays_inside_the_volume():
    mask = np.zeros((30, 30, 30), bool)
    mask[2:5, 14:16, 28:30] = True
    assert crop_to_mask(np.zeros((4, *mask.shape)), mask).shape == (4, 13, 18, 10)


def test_expanded_convolution_preserves_the_response_to_identical_channels():
    conv = nn.Conv3d(1, 8, 3, padding=1, bias=False)
    x = torch.randn(1, 1, 6, 6, 6)
    torch.testing.assert_close(expand_input_channels(conv, 4)(x.repeat(1, 4, 1, 1, 1)), conv(x))
