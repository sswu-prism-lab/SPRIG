# MRI features with MedicalNet

Every patient is represented by one 512-dimensional vector per tumor region, not by one vector for the
whole scan, because the regions are the units that interact with the genes.

1. Clone [MedicalNet](https://github.com/Tencent/MedicalNet) and download its pretrained weights, for
   example `resnet_18_23dataset.pth`. Both have their own license.
2. Create the cohort manifest with `sprig prepare-cohort`.
3. Extract the features. This step needs a CUDA GPU; all later steps also run on a CPU.

```bash
sprig extract-features \
  --medicalnet-root PATH/MedicalNet \
  --weights PATH/resnet_18_23dataset.pth \
  --depth 18 --resize 112
```

For each patient, FLAIR, T1, T1ce, and T2 are z-scored over their nonzero voxels and masked with one region
of the segmentation. The crop around the region, with a margin of 8 voxels, is resized to 112³ and
encoded by the frozen network. The average of the last residual stage is the feature vector.

| Region | BraTS label |
|---|---|
| `core` (NCR/NET) | 1 |
| `edema` | 2 |
| `enhancing` | 4, or 3 if the labels were remapped |

If a region is empty, the network receives an all-zero volume. `empty_regions.csv` lists these cases.

Files in `outputs/medicalnet_region_512_features/`:

| File | Content |
|---|---|
| `medicalnet_region_512_features.npy` | array (patients, 3, 512), in the order of the manifest |
| `empty_regions.csv` | which regions are empty, per patient |
| `feature_config.json` | options and checkpoint keys that did not match |

To run the experiments on another computer, copy only the `.npy` file and the manifest. Both are derived
from patient data and must not be committed.
