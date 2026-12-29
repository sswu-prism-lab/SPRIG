# SPRIG

Official implementation of **SPRIG: Sparse Patient-Specific Region–Gene Interaction Selection for MRI–Genomic IDH Classification in Glioma** (Yunseo Kim, Jiho Lee, Wonjun Ko @ Dept. AI Convergence, Sungshin Women's University).

## Overview

**SPRIG** (**S**parse **P**atient-specific **R**eg**I**on–**G**ene interaction selection) is a residual bipartite fusion framework that integrates spatially localized multiparametric MRI tumor subregions (NCR/NET, peritumoral edema, and enhancing tumor) with patient-level genomic profiles (116 mutation and copy-number features across 106 genes):

- **Sparse patient- and region-specific Top-*k* routing:** Dynamically selects the *k* highest-scoring genes per patient and tumor subregion, compressing active cross-modal interactions by **95.7%** (from 348 to 15 pairs per patient at *k* = 5) with zero detectable loss in patient-level Ensemble AUC relative to dense Softmax attention.
- **Residual original-feature preservation:** Routes standardized MRI and genomic representations directly to the classifier while injecting bidirectional cross-modal messages through a learned scaled residual pathway ($\lambda_{\mathrm{M}}, \lambda_{\mathrm{G}}$).
- **Dense-to-sparse warm-start curriculum:** Mitigates early gradient starvation in hard Top-*k* masking by starting with dense attention and geometrically annealing the support to *k*, improving true-gene recovery in simulations and maximizing accuracy, F1-score, and cross-protocol robustness on BraTS 2019–TCGA.
- **Bayesian uncertainty & selective prediction:** Uses Monte Carlo (MC) dropout ($T = 30$) at inference without architectural changes to separate misclassified predictions ($3.36\times$ higher predictive variance, $p = 2.53 \times 10^{-13}$) and elevate patient-level Ensemble AUC to **0.979** when deferring the 30% most uncertain cases.

## Headline Results (BraTS 2019–TCGA, *N* = 59, 5-seed × 5-fold CV)

| Model | 5-seed AUC | Ensemble AUC | Brier ($\downarrow$) | Accuracy | F1 | Params | Active pairs | CPU latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SPRIG Top-5 (proposed)** | 0.866 ± 0.047 | **0.880** | **0.102** | 0.807 | 0.876 | 178,528 | **15.0** | **5.99 ms** |
| **SPRIG Top-5 (warm start)** | 0.865 ± 0.045 | 0.871 | 0.108 | **0.860** | **0.915** | 178,528 | **15.0** | **5.99 ms** |
| SPRIG Top-5 (MC Dropout, *T* = 30) | 0.874 ± 0.032 | **0.888** | **0.099** | 0.806 | 0.875 | 178,528 | **15.0** | — |
| SPRIG All (Softmax) | 0.847 ± 0.038 | 0.880 | 0.102 | 0.790 | 0.864 | 178,528 | 348.0 | 5.55 ms |
| Hybrid B | 0.877 ± 0.034 | 0.806 | 0.160 | 0.793 | 0.856 | 282,412 | 348.0 | 10.52 ms |
| Hybrid A | 0.866 ± 0.067 | 0.824 | 0.151 | 0.780 | 0.845 | 274,220 | 348.0 | 10.48 ms |
| Anchor | 0.764 ± 0.073 | 0.810 | 0.137 | 0.702 | 0.791 | 156,740 | 348.0 | 9.50 ms |
| HGT (complete) | 0.798 ± 0.032 | 0.735 | 0.162 | 0.698 | 0.785 | 93,844 | 348.0 | — |

## Repository Layout

| Path | Description |
|---|---|
| `src/sprig/models/` | Unified `SPRIG` variants (`TopKSprig`, `SparseSprig`, `GatedSprig`, `RandomSprig`, `NoMessageSprig`), `AnchorNet` (Anchor / Hybrid A / Hybrid B), and `HGTClassifier` |
| `src/sprig/training.py` | Fold training loop, geometric `WarmStart` curriculum, and RNG-isolated `predict_mc` (MC dropout) |
| `src/sprig/experiments/` | Linear LR baselines and neural cross-validation runners (`sprig baselines`, `sprig train`) |
| `src/sprig/analysis/` | Stratified bootstrap `performance`, permutation-null `selection`, MC dropout `uncertainty`, `complexity` benchmark, and manuscript `figures` |
| `src/sprig/preprocessing/` | BraTS 2019–TCGA cohort linking and frozen MedicalNet ResNet-18 3D regional feature extraction |
| `simulation/` | Synthetic benchmarks with known ground-truth region–gene interactions ([README](simulation/README.md)) |
| `tests/` | Unit and end-to-end CLI tests on synthetic data (no patient data required) |
| `docs/` | [MedicalNet extraction guide](docs/medicalnet_features.md) and [script-to-package map](docs/code_map.md) |
| `legacy/` | Unmodified exploratory scripts from earlier development stages |

> **Data privacy notice:** This repository contains **no patient data, MRI volumes, extracted features, or trained weights**. `.gitignore` excludes all data and model artifacts.

## Installation

Python 3.10 or later is required.

```bash
pip install -e ".[dev]"
pytest
```

Optional extras:
- `graph` (`pip install -e ".[graph]"`): installs `torch-geometric` for `hgt-complete` and `hgt-selected`.
- `simulation` (`pip install -e ".[simulation]"`): installs `jax` and `optax` for running `simulation/`.

For CUDA acceleration, install the matching [PyTorch build](https://pytorch.org/get-started/locally/) before `pip install -e .`.

## Data Preparation

1. Obtain multiparametric MRI volumes from [BraTS 2019](https://www.med.upenn.edu/cbica/brats2019/data.html) / [TCIA TCGA-LGG](https://www.cancerimagingarchive.net/) and linked somatic mutation / gene-level copy-number records from the [NCI Genomic Data Commons](https://portal.gdc.cancer.gov/).
2. Copy `configs/dataset.example.json` to `configs/dataset.json` and enter your local paths.
3. Verify data and extract regional MedicalNet embeddings:

```bash
sprig check
sprig prepare-cohort
sprig extract-features --medicalnet-root PATH/MedicalNet --weights PATH/resnet_18_23dataset.pth
```

`extract-features` produces an array of shape `(N, 3, 512)` ordered as `core` (NCR/NET), `edema`, and `enhancing`. `IDH1` and `IDH2` columns are excluded automatically by `genomic_feature_columns` in `src/sprig/data.py` (`sprig audit-genes` inspects the 116 retained features).

## Reproducing All Experiments and Figures

Run the complete BraTS pipeline (both balanced-accuracy and post-hoc validation-loss stopping, MC dropout uncertainty estimation, complexity benchmarking, and manuscript figures):

```bash
sprig pipeline --output outputs/paper --mc-passes 30
# Preview all commands without executing:
sprig pipeline --output outputs/paper --dry-run
```

### Individual CLI Commands

| Category | Command | Key outputs |
|---|---|---|
| Unimodal & concat LR | `sprig baselines --output DIR` | `predictions.csv`, `summary.csv` |
| SPRIG Top-*k* / All (+ MC) | `sprig train topk --k-values all,5,10,20,40 --mc-passes 30 --output DIR` | `predictions.csv`, `mc_predictions.csv`, `interaction_maps.csv` |
| SPRIG Warm Start (+ MC) | `sprig train warm-start --k-values 5,40 --mc-passes 30 --output DIR` | `predictions.csv`, `mc_predictions.csv`, `interaction_maps.csv` |
| Sparse / Gated SPRIG | `sprig train sparse`, `sprig train adaptive` | `predictions.csv`, `interaction_maps.csv` |
| Diagnostic controls | `sprig train no-messages`, `sprig train random`, `sprig train cut` | `predictions.csv` |
| Competing graph / hybrid | `sprig train anchor`, `sprig train hybrid-ab`, `sprig train hgt-complete`, `sprig train hgt-selected` | `predictions.csv` |
| Bootstrap performance | `sprig performance --run-root DIR` | `performance.csv`, `differences.csv` |
| Selection & permutation null | `sprig selection --run-root DIR` | `supports.csv`, `*_pairs.csv`, `permutation_tests.csv`, `overlap.csv` |
| MC dropout uncertainty | `sprig uncertainty --run-root DIR` | `mc_summary.csv`, `risk_coverage.csv` |
| Complexity & CPU latency | `sprig complexity --manifest CSV --output DIR` | `complexity.csv` |
| Manuscript figures | `sprig figures --run-root DIR` | `fig4_brats_main`, `fig4_performance`, `fig6_warmstart_gains`, `fig7_mc_uncertainty` |

## Reproducibility Notes

- **Deterministic seeding:** Each seed (`2026`–`2030`) fixes the global PyTorch RNG once across its five folds. Both `predict_mc` and control interaction collection run inside `torch.random.fork_rng()`, ensuring that enabling `--mc-passes 30` leaves deterministic `predictions.csv` bit-identical across folds.
- **Stopping criteria:** `main/` uses validation balanced accuracy; `loss_stopping/` uses validation class-weighted cross-entropy (`--criterion loss`).
- **Responsible interpretation:** The *k* selected genes define active cross-modal message-passing channels rather than an exclusive diagnostic gene panel, and small-cohort selections ($N = 59$) must be evaluated against the permutation null (`sprig selection`).

## Citation
This work is currently under reivew.
<!-- ```bibtex
@article{kim2026sprig,
  title   = {SPRIG: Sparse Patient-Specific Region--Gene Interaction Selection for MRI--Genomic IDH Classification in Glioma},
  author  = {Kim, Yunseo and Lee, Jiho and Ko, Wonjun},
  journal = {ACM Transactions on Computing for Healthcare},
  year    = {2026},
  note    = {Manuscript under review}
}
``` -->

## License

Released under the [MIT License](LICENSE). Third-party data (BraTS 2019, TCGA) and pretrained weights (MedicalNet) remain subject to their respective licenses.
