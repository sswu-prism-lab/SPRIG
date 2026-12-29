# From the original scripts to this package

| Original script | Now |
|---|---|
| `verify_gpu_and_data.py` | `sprig check` |
| `prepare_cohorts.py` | `sprig prepare-cohort` |
| `merge_external_genomic_manifest.py` | `sprig merge-genomics` |
| `audit_lgg_expansion_candidates.py` | `sprig list-candidates` |
| `extract_medicalnet_512_features.py` | `sprig extract-features` |
| `train_paper_baselines.py` | `sprig baselines` |
| `train_hybrid_c_region_selection.py` | `sprig train topk` |
| `train_hybrid_c_sparse_attention_selection.py` | `sprig train sparse` |
| `train_hybrid_c_adaptive_gene_selection.py` | `sprig train adaptive` |
| `train_hybrid_c_matched_concat.py` | `sprig train no-messages` |
| `train_anchor_crossmodal_interaction.py` | `sprig train anchor` |
| `train_anchor_hybrid_fusion.py` | `sprig train hybrid-ab` |
| `train_b3_medicalnet_gene_hgt.py` | `sprig train hgt-complete` |
| `train_b4_patient_gene_edge_weight_hgt.py` | `sprig train hgt-selected` |
| `run_paper_pipeline.ps1`, `run_full_experiment.ps1` | `sprig pipeline` |
| `analyze_paper_todos.ps1`, `run_primary_auc_bootstrap.ps1` | `sprig performance`, `sprig selection`, `sprig audit-genes` |
| all other scripts | `legacy/`, unchanged |

Scripts that were added for the revised BraTS experiments, in the `source/` folder of the manuscript:

| Script | Now |
|---|---|
| `brats/run_unified.py` | `sprig.models.sprig`; the unified network is the only version |
| `brats/run_extra.py` | `sprig train random`, `warm-start`, and `cut`; `trace` is part of `sprig train topk` |
| `brats/use_loss_stopping.py` | `--criterion loss` |
| `brats/analyze_brats.py` | `sprig performance`, `sprig selection` |
| `brats/maps_report.py`, `analysis/selection_null.py` | `sprig selection` |

## What differs from the original scripts

- **Features.** The scripts dropped the columns ending in `_y` as duplicates (106 features). They hold the mutation
  status of ten genes and are now kept (116 features).
- **Network.** The SPRIG models have single-layer tokens, a residual scale that starts at 0.95 instead of 0.05, and
  original features that go directly into the classifier. The simulation uses the same network. To give the
  published results for a seed, the constructor also advances the random generator by the layers that were removed.
- **Entmax-1.5.** The support size was computed incorrectly; the function is now exact.
- **Names.** The scripts called SPRIG "Hybrid C". `hybrid_C_base_all` is now `sprig_all`, `hybrid_C_region_top5` is
  `sprig_top5`, `hybrid_C_matched_neural_concat` is `sprig_no_messages`, and `early_fusion_lr` is `simple_concat_lr`.
- **HGT names.** B3 is now HGT (complete), `hgt_complete`, and B4 is HGT (selected edges, weighted), `hgt_selected`.
- **Defaults.** All neural models use 100 epochs and a patience of 15, as in the pipeline scripts. The two HGT
  scripts had 80 and 12 when they were started alone.
- **Output.** `summary.csv` has one row per experiment. `fold_metrics.csv` contains the best epoch and the residual
  scales. Tables with results typed in by hand are no longer written.

The first version of this package (commit `cb8116d`) has the original features and networks. The comparison of the IDH
groups, the MRI representation benchmark, and the logit fusion (Simple Concat with C = 0.05) are not part of the paper.
Their original scripts are in `legacy/`.

## Extensions added in v0.2.0

| Module / Option | CLI command | Purpose |
|---|---|---|
| `sprig.training.predict_mc` | `sprig train ... --mc-passes 30` | RNG-isolated Monte Carlo dropout inference ($T = 30$) writing `mc_predictions.csv` |
| `sprig.analysis.uncertainty` | `sprig uncertainty` | Predictive variance / entropy separation (Mann–Whitney $U$) and selective prediction (`risk_coverage.csv`) |
| `sprig.analysis.complexity` | `sprig complexity` | Trainable parameter counts, active region–gene pair counts, and CPU inference latency (`complexity.csv`) |
| `sprig.analysis.figures` | `sprig figures` | Publication-ready figures (`fig4_brats_main`, `fig4_performance`, `fig6_warmstart_gains`, `fig7_mc_uncertainty`) |
