"""Synthetic inputs. The tests never need patient data."""

import numpy as np
import pandas as pd
import pytest

from sprig.data import load_cohort

PATIENTS, GENES, MRI_DIM = 40, 12, 16


@pytest.fixture(scope="session")
def data_files(tmp_path_factory):
    """Manifest with excluded columns, and region features that carry a little signal."""
    rng = np.random.default_rng(0)
    directory = tmp_path_factory.mktemp("data")
    labels = np.arange(PATIENTS) % 4 > 0
    manifest = pd.DataFrame({"subject_id": [f"P{i:02d}" for i in range(PATIENTS)], "IDH_label": labels.astype(int)})
    for g in range(1, GENES - 1):
        manifest[f"G{g}"] = rng.integers(0, 2, PATIENTS)
    manifest["G0_x"] = rng.integers(0, 5, PATIENTS)  # copy number
    manifest["G0_y"] = rng.integers(0, 2, PATIENTS)  # mutation status
    manifest["IDH1_x"], manifest["IDH1_y"] = 2, manifest["IDH_label"]
    manifest["mean"] = rng.normal(size=PATIENTS)
    manifest["note"] = "text"
    features = rng.normal(size=(PATIENTS, 3, MRI_DIM)) + labels[:, None, None]
    manifest.to_csv(directory / "manifest.csv", index=False)
    np.save(directory / "features.npy", features.astype(np.float32))
    return directory / "manifest.csv", directory / "features.npy"


@pytest.fixture(scope="session")
def cohort(data_files):
    return load_cohort(*data_files)
