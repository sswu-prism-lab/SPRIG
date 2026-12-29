# Legacy scripts

Earlier experiments that the paper does not use. The files are unchanged and are not maintained or tested. They
show how the study developed; for example, they include region nodes from a segmentation network,
homogeneous graphs, and residual fusion.

The scripts expect the manifest files in `outputs/manifests/`. Several need MONAI or PyTorch Geometric, which
are not all in the dependencies of this package. The `.ps1` files contain local Windows paths that have to be
adapted.

| Files | Purpose |
|---|---|
| `train_segmentation.py`, `extract_mri_nodes.py`, `run_after_segmentation*.ps1` | segmentation pretraining and region nodes |
| `train_mri_encoder_idh.py`, `train_mri_only_graph.py` | MRI-only models |
| `train_hgt_idh.py`, `train_b1_b2_hgt_ablation.py`, `train_homogeneous_graph_idh.py`, `train_controlled_message_passing.py` | earlier graph models |
| `train_mlp_baselines.py`, `train_tabular_baselines.py`, `train_residual_fusion.py` | earlier baselines and fusion |
| `train_medicalnet_snv_fusion.py`, `train_mri_representation_benchmark.py` | simple concatenation with C = 0.05, logit fusion, and MRI-only benchmark |
| `analyze_idh_group_interactions.py`, `summarize_full_experiment.py` | exploratory comparison of the IDH groups, common table of an earlier run |
| `analyze_feature_importance.py`, `summarize_gene_topology_ablation.py`, `make_notion_figures.ps1` | analyses and figures |
