"""Every experiment runs from the command line on synthetic data and writes consistent files."""

import dataclasses

import pandas as pd
import pytest

from sprig import cli
from sprig.experiments import neural
from sprig.pipeline import steps as pipeline_steps

FAST = ["--epochs", "2", "--patience", "1"]


@pytest.fixture
def options(data_files, tmp_path):
    manifest, features = data_files
    return ["--manifest", str(manifest), "--mri-features", str(features), "--seeds", "1", "--output", str(tmp_path)]


EXPERIMENTS = {  # command: (further options, expected experiments)
    "train topk": (["--k-values", "all,5", *FAST], ["sprig_all", "sprig_top5"]),
    "train random": (FAST, ["sprig_random5"]),
    "train warm-start": (["--epochs", "5", "--patience", "1"], ["sprig_top5_warm_start"]),
    "train cut": (FAST, ["sprig_all_cut5"]),
    "train no-messages": (FAST, ["sprig_no_messages"]),
    "train sparse": (["--methods", "entmax15", *FAST], ["sprig_entmax15"]),
    "train adaptive": (["--penalties", "1e-2", *FAST], ["sprig_adaptive_0p01"]),
    "train anchor": (FAST, ["anchor"]),
    "train hybrid-ab": (FAST, ["hybrid_A", "hybrid_B"]),
    "train hgt-complete": (FAST, ["hgt_complete"]),
    "train hgt-selected": (FAST, ["hgt_selected"]),
    "baselines": ([], ["mri_only_lr", "genomic_only_lr", "simple_concat_lr"]),
}


@pytest.mark.parametrize("command", EXPERIMENTS)
def test_every_patient_is_predicted_once_per_seed(command, options, tmp_path):
    if "hgt" in command:
        pytest.importorskip("torch_geometric")
    extra, experiments = EXPERIMENTS[command]
    cli.main([*command.split(), *options, *extra])
    predictions = pd.read_csv(tmp_path / "predictions.csv")
    assert list(predictions["experiment"].unique()) == experiments
    assert (predictions.groupby("experiment")["subject_id"].nunique() == 40).all()
    assert len(predictions) == 40 * len(experiments)
    assert predictions["prob_IDH_1"].between(0, 1).all()
    assert list(pd.read_csv(tmp_path / "summary.csv")["experiment"]) == experiments


def test_same_seed_gives_the_same_predictions(options, tmp_path):
    results = []
    for _ in range(2):
        cli.main(["train", "topk", *options, "--k-values", "5", *FAST])
        results.append(pd.read_csv(tmp_path / "predictions.csv"))
    pd.testing.assert_frame_equal(*results)


def test_analyses_read_the_files_of_the_experiments(options, tmp_path):
    data = [*options[:4], "--seeds", "1,2"]
    runs = {
        "baselines": ["baselines"],
        "topk": ["train", "topk", "--k-values", "all,5", *FAST],
        "cut": ["train", "cut", *FAST],
        "sparse": ["train", "sparse", *FAST],
    }
    for directory, command in runs.items():
        cli.main([*command, *data, "--output", str(tmp_path / directory)])
    cli.main(["performance", "--run-root", str(tmp_path), "--replicates", "50"])
    cli.main(["selection", "--run-root", str(tmp_path), "--permutations", "50"])
    assert len(pd.read_csv(tmp_path / "performance/performance.csv")) == 8
    assert len(pd.read_csv(tmp_path / "performance/differences.csv")) == 7 + 2
    supports = pd.read_csv(tmp_path / "selection/supports.csv", index_col="model")["support"]
    assert supports["sprig_all"] == 12 and supports["sprig_top5"] == supports["sprig_all_cut5"] == 5
    assert len(pd.read_csv(tmp_path / "selection/sprig_top5_pairs.csv")) == 3 * 12
    overlap = pd.read_csv(tmp_path / "selection/overlap.csv", index_col="model")
    assert 0 <= overlap.loc["sprig_top5", "shared_with_untrained"] <= 5


def test_collecting_maps_of_a_control_does_not_change_later_folds(options, tmp_path, monkeypatch):
    results = []
    for collect in (True, False):
        if not collect:
            family = dataclasses.replace(neural.FAMILIES["random"], collect=None)
            monkeypatch.setitem(neural.FAMILIES, "random", family)
        cli.main(["train", "random", *options, *FAST])
        results.append(pd.read_csv(tmp_path / "predictions.csv"))
    pd.testing.assert_frame_equal(*results)


def test_pipeline_steps_are_valid_commands(tmp_path, monkeypatch):
    steps = []
    for command, (help_text, add_arguments, _) in cli.COMMANDS.items():
        monkeypatch.setitem(cli.COMMANDS, command, (help_text, add_arguments, lambda args: steps.append(args.command)))
    cli.main(["pipeline", "--output", str(tmp_path / "run")])
    assert len(steps) == len(pipeline_steps(tmp_path, ["", ""], ["", ""]))
