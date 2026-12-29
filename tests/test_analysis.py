import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from sprig.analysis import performance
from sprig.analysis.selection import Maps, overlap_summary, permutation_test, selection_table

SEEDS, PATIENTS, REGIONS, GENES, K = 3, 20, 3, 30, 6


def predictions(probability_of_patient, experiment="a"):
    rows = [
        {"seed": seed, "fold": i % 2, "subject_id": f"P{i:02d}", "IDH_label": int(i >= 8), "prob_IDH_1": p}
        for seed in (1, 2)
        for i, p in enumerate(probability_of_patient)
    ]
    return pd.DataFrame(rows).assign(experiment=experiment, pred=lambda rows: (rows["prob_IDH_1"] >= 0.5).astype(int))


@pytest.fixture
def run_root(tmp_path):
    rng = np.random.default_rng(0)
    signal = np.where(np.arange(24) >= 8, 0.6, 0.4)
    for name, p in {"sprig_top5": signal + rng.normal(0, 0.2, 24), "other": rng.random(24).round(1)}.items():
        (tmp_path / name).mkdir()
        predictions(p, name).to_csv(tmp_path / name / "predictions.csv", index=False)
    return tmp_path


def test_bootstrap_equals_the_auc_of_resampled_patients(run_root):
    models = performance.load_predictions(run_root)
    replicates = performance.bootstrap_auc(models, replicates=5, seed=3)
    rng = np.random.default_rng(3)
    mutant, wildtype = rng.choice(16, (5, 16)), rng.choice(8, (5, 8))
    for name, rows in models.items():
        p = rows["prob_IDH_1"].loc[1].to_numpy()  # both seeds have the same predictions
        for i in range(5):
            sample = np.concatenate([p[8:][mutant[i]], p[:8][wildtype[i]]])
            assert replicates[name][i] == pytest.approx(roc_auc_score([1] * 16 + [0] * 8, sample))


def test_a_model_does_not_differ_from_itself(run_root):
    models = performance.load_predictions(run_root)
    models["copy"] = models["sprig_top5"]
    table, replicates = performance.performance(models), performance.bootstrap_auc(models, 200)
    result = performance.differences(table, replicates, [("sprig_top5", "copy"), ("sprig_top5", "other")])
    assert result.loc[0, ["difference", "ci_low", "ci_high"]].tolist() == [0, 0, 0]
    assert result.loc[1, "ci_low"] <= result.loc[1, "difference"] <= result.loc[1, "ci_high"]


def test_models_with_other_folds_are_rejected(run_root):
    path = run_root / "other" / "predictions.csv"
    rows = pd.read_csv(path)
    rows.assign(fold=1 - rows["fold"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="different patients, folds, or labels"):
        performance.load_predictions(run_root)


def make_maps(selected: np.ndarray) -> Maps:
    return Maps(
        weight=selected / K,
        score=selected.astype(float),
        selected=selected,
        selected_untrained=None,
        fold=np.tile(np.arange(PATIENTS) % 2, (SEEDS, 1)),
        value=np.zeros((PATIENTS, GENES)),
        subjects=np.array([f"P{i:02d}" for i in range(PATIENTS)]),
        genes=np.array([f"G{g:02d}" for g in range(GENES)]),
    )


def random_selection(rng, *shape) -> np.ndarray:
    return rng.random((*shape, GENES)).argsort(-1) < K


def test_selection_that_recurs_in_every_model_is_detected():
    recurrent = np.broadcast_to(np.arange(GENES) < K, (SEEDS, PATIENTS, REGIONS, GENES))
    maps = make_maps(recurrent)
    test = permutation_test(maps, 200).set_index("statistic")
    assert test.loc["seed-consistent pairs", "observed"] == selection_table(maps)["seed_consistent"].sum() == 3 * K
    assert test["p_one_sided"]["seed-consistent pairs"] < 0.01
    overlap = overlap_summary(maps)
    assert overlap["shared_between_seeds"] == K and overlap["jaccard_between_seeds"] == 1


def test_agreement_within_one_model_is_not_recurrence():
    """All patients of a fold get the same genes, but every trained model draws its own."""
    maps = make_maps(np.zeros((SEEDS, PATIENTS, REGIONS, GENES), dtype=bool))
    models = random_selection(np.random.default_rng(1), SEEDS, 2, REGIONS)
    selected = np.stack([models[s, maps.fold[s]] for s in range(SEEDS)])
    maps = dataclasses.replace(maps, selected=selected, weight=selected / K)
    test = permutation_test(maps, 200).set_index("statistic")
    assert test["p_one_sided"].min() > 0.05
    assert overlap_summary(maps)["jaccard_patients_of_one_model"] == 1


def test_empty_regions_can_be_left_out():
    selected = random_selection(np.random.default_rng(2), SEEDS, PATIENTS, REGIONS)
    empty = np.zeros((PATIENTS, REGIONS), dtype=bool)
    empty[:5, 2] = True
    table = selection_table(make_maps(selected), empty)
    expected = selected[:, 5:, 2].mean((0, 1))
    np.testing.assert_allclose(table.loc["enhancing", "pooled_nonempty"].sort_index(), expected)
    np.testing.assert_allclose(table.loc["core", "pooled_nonempty"], table.loc["core", "pooled"])
