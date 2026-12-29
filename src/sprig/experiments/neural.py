"""Cross-validation of the neural models: SPRIG and its controls, Anchor, Hybrid A/B, and HGT."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path

import pandas as pd
from torch import nn
from torch.utils.data import DataLoader

from ..analysis import interactions
from ..data import Cohort, FoldStatistics, RegionGeneDataset, load_cohort
from ..metrics import best_threshold, classification_metrics
from ..models import AnchorNet, GatedSprig, NoMessageSprig, RandomSprig, SparseSprig, TopKSprig
from ..models.sprig import gate_penalized_cross_entropy
from ..splits import cross_validation
from ..training import (
    CRITERIA,
    LossFunction,
    TrainingConfig,
    WarmStart,
    class_weights,
    default_device,
    fit,
    predict,
    predict_mc,
    set_seed,
    weighted_cross_entropy,
)
from .common import add_data_arguments, comma_separated, prediction_frame, write_config, write_summary


@dataclass(frozen=True)
class Variant:
    """One configuration of a model family. ``experiment`` identifies it in all output files."""

    experiment: str
    build: Callable[[Cohort], nn.Module]
    columns: dict = field(default_factory=dict)  # additional identifying columns, e.g. the method
    loss_function: LossFunction = weighted_cross_entropy
    warm_start: WarmStart | None = None
    cut_to: int | None = None  # after training, keep only this many genes per region and choose the threshold again


@dataclass(frozen=True)
class Family:
    """A command of ``sprig train``: its options, its variants, and how its interaction maps are analyzed."""

    help: str
    variants: Callable[[argparse.Namespace], list[Variant]]
    add_arguments: Callable[[argparse.ArgumentParser], None] = lambda parser: None
    dropout: float = 0.45
    graph: str | None = None  # "complete" or "altered": build PyG graphs with these region-gene edges
    collect: Callable | None = None  # (model, loader, genes, device) -> per-patient interaction rows
    analyze: Callable[[pd.DataFrame, Path], None] | None = None
    record_untrained: bool = False  # also record which pairs the network selects before training


def run_variants(
    cohort: Cohort,
    variants: list[Variant],
    seeds: list[int],
    config: TrainingConfig,
    output: Path,
    graph: str | None = None,
    collect: Callable | None = None,
    record_untrained: bool = False,
    mc_passes: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Train every variant on every seed and fold.

    Returns the fold metrics, the out-of-fold predictions, and the interaction rows. The first two
    and the training history are also written after every fold, so an interrupted run keeps them.
    """
    device = default_device()
    metric_rows, histories, predictions, mc_predictions, details = [], [], [], [], []
    for variant in variants:
        for seed in seeds:
            set_seed(seed)
            for split in cross_validation(cohort.labels, seed):
                ids = {"experiment": variant.experiment, **variant.columns, "seed": seed, "fold": split.fold}
                train_loader, validation_loader, test_loader = _loaders(cohort, split, config.batch_size, graph)
                model = variant.build(cohort).to(device)
                if record_untrained:
                    untrained = interactions.keep_random_state(collect)(model, test_loader, cohort.genes, device)
                weights = class_weights(cohort.labels[split.fit], device)
                result = fit(
                    model,
                    train_loader,
                    validation_loader,
                    weights,
                    config,
                    device,
                    variant.loss_function,
                    variant.warm_start,
                )
                threshold = result.threshold
                if variant.cut_to is not None:
                    model.k = variant.cut_to
                    threshold = best_threshold(*predict(model, validation_loader, device)[:2])
                labels, probabilities, _ = predict(model, test_loader, device)
                metrics = classification_metrics(labels, probabilities, threshold)

                scales = model.residual_scales() if hasattr(model, "residual_scales") else {}
                metric_rows.append({**ids, **metrics, "best_epoch": result.best_epoch, **scales})
                histories.extend({**ids, **row} for row in result.history)
                fold_predictions = prediction_frame(cohort, split, variant.experiment, probabilities, threshold)
                predictions.append(fold_predictions.assign(**variant.columns))
                if mc_passes > 0:
                    _, prob_mc, var_mc, ent_mc, mc_subjects = predict_mc(
                        model, test_loader, device, passes=mc_passes, seed=seed * 100 + split.fold
                    )
                    mc_frame = pd.DataFrame(
                        {
                            "experiment": variant.experiment,
                            "seed": split.seed,
                            "fold": split.fold,
                            "subject_id": mc_subjects,
                            "IDH_label": labels.astype(int),
                            "prob_det": probabilities.astype(float),
                            "pred_det": (probabilities >= probabilities.dtype.type(threshold)).astype(int),
                            "prob_mc": prob_mc.astype(float),
                            "pred_mc": (prob_mc >= prob_mc.dtype.type(threshold)).astype(int),
                            "var_mc": var_mc.astype(float),
                            "ent_mc": ent_mc.astype(float),
                            "threshold": threshold,
                            "best_epoch": result.best_epoch,
                        }
                    ).assign(**variant.columns)
                    mc_predictions.append(mc_frame)
                if collect is not None:
                    maps = collect(model, test_loader, cohort.genes, device).assign(**ids)
                    if record_untrained:
                        maps["selected_untrained"] = untrained["selected"]
                    details.append(maps)

                pd.DataFrame(metric_rows).to_csv(output / "fold_metrics.csv", index=False)
                pd.DataFrame(histories).to_csv(output / "training_history.csv", index=False)
                pd.concat(predictions).to_csv(output / "predictions.csv", index=False)
                if mc_predictions:
                    pd.concat(mc_predictions).to_csv(output / "mc_predictions.csv", index=False)
                print(json.dumps({**ids, "auc": round(metrics["auc"], 4)}), flush=True)
    return (
        pd.DataFrame(metric_rows),
        pd.concat(predictions, ignore_index=True),
        pd.concat(details, ignore_index=True) if details else None,
    )


def _loaders(cohort: Cohort, split, batch_size: int, graph: str | None):
    stats = FoldStatistics.fit(cohort, split.fit)
    datasets = [RegionGeneDataset(cohort, idx, stats) for idx in (split.fit, split.validation, split.test)]
    loader_class = DataLoader
    if graph is not None:
        from torch_geometric.loader import DataLoader as loader_class

        from ..models.hgt import PatientGraphDataset

        datasets = [PatientGraphDataset(dataset, altered_only=graph == "altered") for dataset in datasets]
    return [loader_class(dataset, batch_size, shuffle=i == 0) for i, dataset in enumerate(datasets)]


# ---------------------------------------------------------------------------------------- families


def _model_options(args: argparse.Namespace, *names: str) -> dict:
    return {name: getattr(args, name) for name in ("gene_embedding_dim", "hidden_dim", "dropout", *names)}


def _sizes(cohort: Cohort) -> dict:
    return {"num_genes": len(cohort.genes), "mri_dim": cohort.mri.shape[-1]}


def _builder(model_class: type[nn.Module], **options) -> Callable[[Cohort], nn.Module]:
    return lambda cohort: model_class(**_sizes(cohort), **options)


def parse_k(text: str) -> int | None:
    return None if text.lower() == "all" else int(text)


def _topk_variants(args) -> list[Variant]:
    options = _model_options(args, "residual_init")
    return [
        Variant("sprig_all" if k is None else f"sprig_top{k}", _builder(TopKSprig, k=k, **options))
        for k in args.k_values
    ]


def _random_variants(args) -> list[Variant]:
    options = _model_options(args, "residual_init")
    return [Variant(f"sprig_random{k}", _builder(RandomSprig, k=k, **options)) for k in args.k_values]


def _warm_start_variants(args) -> list[Variant]:
    build = _builder(TopKSprig, k=None, **_model_options(args, "residual_init"))
    return [Variant(f"sprig_top{k}_warm_start", build, warm_start=WarmStart(k)) for k in args.k_values]


def _cut_variants(args) -> list[Variant]:
    build = _builder(TopKSprig, k=None, **_model_options(args, "residual_init"))
    return [Variant(f"sprig_all_cut{k}", build, cut_to=k) for k in args.k_values]


def _sparse_variants(args) -> list[Variant]:
    options = _model_options(args, "residual_init")
    return [
        Variant(f"sprig_{method}", _builder(SparseSprig, method=method, **options), {"method": method})
        for method in args.methods
    ]


def _adaptive_variants(args) -> list[Variant]:
    options = _model_options(args, "residual_init", "gate_bias_init")
    return [
        Variant(
            f"sprig_adaptive_{penalty:g}".replace(".", "p").replace("-", "m"),
            _builder(GatedSprig, **options),
            {"penalty": penalty},
            gate_penalized_cross_entropy(penalty),
        )
        for penalty in args.penalties
    ]


def _no_message_variants(args) -> list[Variant]:
    return [Variant("sprig_no_messages", _builder(NoMessageSprig, **_model_options(args, "residual_init")))]


def _anchor_variants(args) -> list[Variant]:
    options = _model_options(args, "projection_dim", "heads", "gate_init")
    return [Variant("anchor", _builder(AnchorNet, readout="anchor", **options))]


def _hybrid_ab_variants(args) -> list[Variant]:
    options = _model_options(args, "projection_dim", "heads", "gate_init")
    return [Variant(f"hybrid_{version}", _builder(AnchorNet, readout=version, **options)) for version in args.versions]


def _hgt_variants(experiment: str, gated: bool) -> Callable[[argparse.Namespace], list[Variant]]:
    def variants(args) -> list[Variant]:
        from ..models.hgt import HGTClassifier

        options = _model_options(args, "projection_dim", "heads", "layers")
        return [Variant(experiment, _builder(HGTClassifier, gated=gated, **options))]

    return variants


def _add_residual_arguments(parser) -> None:
    parser.add_argument("--residual-init", type=float, default=3.0, help="initial logit of both residual scales")


def _add_topk_arguments(parser) -> None:
    parser.add_argument("--k-values", type=comma_separated(parse_k), default=[None, 5, 10, 20, 40], help="e.g. all,5")
    _add_residual_arguments(parser)


def _add_control_arguments(parser) -> None:
    parser.add_argument("--k-values", type=comma_separated(int), default=[5], help="e.g. 5,40")
    _add_residual_arguments(parser)


def _add_sparse_arguments(parser) -> None:
    parser.add_argument("--methods", type=comma_separated(str), default=["entmax15", "sparsemax"])
    _add_residual_arguments(parser)


def _add_adaptive_arguments(parser) -> None:
    parser.add_argument("--penalties", type=comma_separated(float), default=[1e-2, 1e-3, 1e-4, 0.0], help="eta")
    parser.add_argument("--gate-bias-init", type=float, default=-1.0)
    _add_residual_arguments(parser)


def _add_anchor_arguments(parser) -> None:
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--gate-init", type=float, default=-5.0, help="initial bias of the refinement gates")


def _add_hybrid_ab_arguments(parser) -> None:
    parser.add_argument("--versions", type=comma_separated(str), default=["A", "B"])
    _add_anchor_arguments(parser)


def _add_hgt_arguments(parser) -> None:
    parser.add_argument("--projection-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)


# In the published controls, computing the maps of a fold did not advance the random numbers of the next one.
_collect_control = interactions.keep_random_state(interactions.collect_selection)

FAMILIES = {
    "topk": Family(
        "SPRIG with the k highest-scoring genes per region, and with all genes",
        _topk_variants,
        _add_topk_arguments,
        collect=interactions.collect_selection,
        analyze=interactions.analyze_selection,
        record_untrained=True,
    ),
    "random": Family(
        "control: k genes per region drawn at random",
        _random_variants,
        _add_control_arguments,
        collect=_collect_control,
        analyze=interactions.analyze_selection,
    ),
    "warm-start": Family(
        "SPRIG trained with dense attention first; k shrinks during training",
        _warm_start_variants,
        _add_control_arguments,
        collect=_collect_control,
        analyze=interactions.analyze_selection,
    ),
    "cut": Family(
        "SPRIG trained with all genes and reduced to k genes per region after training",
        _cut_variants,
        _add_control_arguments,
        collect=_collect_control,
        analyze=interactions.analyze_selection,
    ),
    "no-messages": Family("control: SPRIG without interaction (k = 0)", _no_message_variants, _add_residual_arguments),
    "sparse": Family(
        "SPRIG with entmax-1.5 or sparsemax",
        _sparse_variants,
        _add_sparse_arguments,
        collect=interactions.collect_selection,
        analyze=interactions.analyze_selection,
    ),
    "adaptive": Family(
        "SPRIG with learned sigmoid gates",
        _adaptive_variants,
        _add_adaptive_arguments,
        collect=interactions.collect_gated,
        analyze=interactions.analyze_gated,
    ),
    "anchor": Family(
        "pseudo-node Anchor model",
        _anchor_variants,
        _add_anchor_arguments,
        collect=interactions.collect_anchor,
        analyze=interactions.analyze_anchor,
    ),
    "hybrid-ab": Family(
        "Hybrid A and Hybrid B",
        _hybrid_ab_variants,
        _add_hybrid_ab_arguments,
        collect=interactions.collect_anchor,
        analyze=interactions.analyze_anchor,
    ),
    "hgt-complete": Family(
        "heterogeneous graph transformer, complete region-gene edges",
        _hgt_variants("hgt_complete", gated=False),
        _add_hgt_arguments,
        dropout=0.5,
        graph="complete",
    ),
    "hgt-selected": Family(
        "heterogeneous graph transformer, gated edges to altered genes",
        _hgt_variants("hgt_selected", gated=True),
        _add_hgt_arguments,
        dropout=0.5,
        graph="altered",
        collect=interactions.collect_edge_gates,
        analyze=interactions.analyze_edge_gates,
    ),
}


# ------------------------------------------------------------------------------------ command line


def add_arguments(parser: argparse.ArgumentParser) -> None:
    families = parser.add_subparsers(dest="family", required=True, metavar="MODEL")
    for name, family in FAMILIES.items():
        sub = families.add_parser(name, help=family.help, description=family.help)
        add_data_arguments(sub)
        family.add_arguments(sub)
        sub.add_argument("--gene-embedding-dim", type=int, default=32)
        sub.add_argument("--hidden-dim", type=int, default=64)
        sub.add_argument("--dropout", type=float, default=family.dropout)
        sub.add_argument(
            "--mc-passes",
            type=int,
            default=0,
            help="Monte Carlo dropout passes at test time (0 disables; paper uses 30)",
        )
        add_training_arguments(sub, TrainingConfig())


def add_training_arguments(parser: argparse.ArgumentParser, defaults: TrainingConfig) -> None:
    for option in fields(TrainingConfig):
        default = getattr(defaults, option.name)
        choices = CRITERIA if option.name == "criterion" else None
        parser.add_argument(f"--{option.name.replace('_', '-')}", type=type(default), default=default, choices=choices)


def training_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(**{option.name: getattr(args, option.name) for option in fields(TrainingConfig)})


def run(args: argparse.Namespace) -> None:
    family = FAMILIES[args.family]
    args.output.mkdir(parents=True, exist_ok=True)
    cohort = load_cohort(args.manifest, args.mri_features)
    write_config(args.output, args, cohort, device=str(default_device()))
    fold_metrics, _, details = run_variants(
        cohort,
        family.variants(args),
        args.seeds,
        training_config(args),
        args.output,
        family.graph,
        family.collect,
        family.record_untrained,
        mc_passes=args.mc_passes,
    )
    write_summary(args.output, fold_metrics)
    if details is not None:
        family.analyze(details, args.output)
