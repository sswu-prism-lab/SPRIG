import csv

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")

import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402
from benchmark import run_condition  # noqa: E402
from model import Hyperparameters, ModelSpec, entmax15, forward, init_parameters, select, sparsemax  # noqa: E402
from run import (  # noqa: E402
    GENERAL_REPETITIONS,
    GENERAL_SEED,
    MATCHED_SEED,
    REGULARIZATION,
    REPRESENTATIVE,
    RESULTS,
    _case_study,
    matched_repetitions,
)
from settings import GeneralSetting, MatchedSetting  # noqa: E402

from sprig.models import NoMessageSprig, SparseSprig, TopKSprig  # noqa: E402

SETTINGS = {
    "general_n60_rho1": (GeneralSetting(), GENERAL_SEED, GENERAL_REPETITIONS, (1.0,)),
    "matched_n60": (MatchedSetting(), MATCHED_SEED, matched_repetitions(60), REGULARIZATION),
}


@pytest.mark.parametrize("setting", [GeneralSetting(), MatchedSetting()], ids=["general", "matched"])
def test_only_the_true_genes_change_the_logit(setting):
    rng = np.random.default_rng(0)
    task = setting.draw_task(rng)
    patients = setting.draw_patients(task, 300, rng)
    assert (patients.truth.sum(-1) == setting.genes_per_state).all()
    irrelevant = np.setdiff1d(np.arange(setting.genes), task["active"])
    assert not patients.truth[..., irrelevant].any()
    z = (patients.genes - task["frequency"]) / np.sqrt(task["frequency"] * (1 - task["frequency"]))
    expected = 3 * (patients.truth * z[:, None]).sum((1, 2)) / np.sqrt(3 * setting.genes_per_state)
    np.testing.assert_allclose(patients.logit, expected)


def test_selection():
    scores = jax.random.normal(jax.random.key(0), (4, 3, 20))
    for normalizer in (sparsemax, entmax15):
        weights = normalizer(scores)
        np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-5)
        assert (weights == 0).any()
    weights, to_genes = select(scores, "topk", 5, jax.random.key(1))
    assert ((weights > 0).sum(-1) == 5).all()
    assert (np.sort(np.argsort(-scores, -1)[..., :5]) == np.nonzero(weights)[2].reshape(4, 3, 5)).all()
    assert ((to_genes > 0) == (weights > 0)).all()


PYTORCH_MODELS = {
    ModelSpec("none"): lambda **sizes: NoMessageSprig(**sizes),
    ModelSpec("softmax"): lambda **sizes: TopKSprig(k=None, **sizes),
    ModelSpec("topk", 5): lambda **sizes: TopKSprig(k=5, **sizes),
    ModelSpec("entmax15"): lambda **sizes: SparseSprig(method="entmax15", **sizes),
    ModelSpec("sparsemax"): lambda **sizes: SparseSprig(method="sparsemax", **sizes),
}


def pytorch_state(p: dict) -> dict[str, torch.Tensor]:
    """The JAX parameters under the names of the PyTorch model."""
    state = {"region_embedding.weight": p["region_embedding"], "gene_embedding.weight": p["gene_embedding"]}

    def linear(name, weights):
        state[f"{name}.weight"], state[f"{name}.bias"] = weights["w"].T, weights["b"]

    linear("region_projection", p["region_projection"])
    linear("gene_projection", p["gene_projection"])
    for name in ("classifier", "region_message", "gene_message"):
        if name in p:
            linear(f"{name}.0", p[name]["hidden"])
            linear(f"{name}.3", p[name]["output"])
    if "query" in p:
        state |= {"query.weight": p["query"].T, "key.weight": p["key"].T, "pair_bias": p["pair_bias"]}
        state |= {"rho_mri": p["rho_mri"], "rho_gene": p["rho_gene"]}
        for name in ("region_norm", "gene_norm"):
            state |= {f"{name}.weight": p[name]["scale"], f"{name}.bias": p[name]["shift"]}
    return {name: torch.tensor(np.asarray(value)) for name, value in state.items()}


@pytest.mark.parametrize("spec", PYTORCH_MODELS, ids=lambda spec: spec.selection)
def test_simulation_and_brats_use_the_same_network(spec):
    rng = np.random.default_rng(0)
    mri, genes = rng.normal(size=(6, 3, 16)).astype("f4"), rng.normal(size=(6, 20)).astype("f4")
    gene_mean = rng.random(20).astype("f4")
    parameters = init_parameters(jax.random.key(0), spec.selection, 16, 20)
    noise = iter(jax.random.split(jax.random.key(1), 100))
    parameters = jax.tree.map(lambda w: w + 0.3 * jax.random.normal(next(noise), jnp.shape(w)), parameters)
    logits, _ = forward(parameters, mri, genes, gene_mean, spec.selection, spec.k, jax.random.key(2))

    model = PYTORCH_MODELS[spec](num_genes=20, mri_dim=16).eval()
    missing, unexpected = model.load_state_dict(pytorch_state(parameters), strict=False)
    assert not unexpected and (not missing or spec.selection == "none")
    tokens = np.stack([genes, np.broadcast_to(gene_mean, genes.shape)], -1)
    with torch.no_grad():
        output = model(torch.from_numpy(mri), torch.from_numpy(tokens))
    np.testing.assert_allclose(logits, output[:, 1] - output[:, 0], atol=2e-5)


@pytest.mark.parametrize("name", SETTINGS)
def test_simulated_data_and_linear_baselines_reproduce_the_paper(name):
    setting, seed, repetitions, regularization = SETTINGS[name]
    rows, _ = run_condition(setting, 60, repetitions, seed, {}, regularization=regularization)
    with (RESULTS / f"{name}.csv").open(newline="") as handle:
        stored = {(int(row["rep"]), row["model"]): float(row["auc"]) for row in csv.DictReader(handle)}
    for row in rows:
        # The oracle has tied scores, which the stored results rank in patient order.
        tolerance = 5e-4 if row["model"] == "Oracle" else 1e-6
        assert row["auc"] == pytest.approx(stored[row["rep"], row["model"]], abs=tolerance)


def test_training_runs_for_every_kind_of_model():
    fast = Hyperparameters(steps=50)
    models = {
        "Neural concat": (ModelSpec("none"), fast),
        "All (Softmax)": (ModelSpec("softmax"), fast),
        "Top-5": (ModelSpec("topk", 5), fast),
        "Top-5 warm start": (ModelSpec("topk", 5, warm_start=True), fast),
    }
    rows, maps = run_condition(
        MatchedSetting(), 60, 2, 1, models, keep_maps=("Top-5",), dense_cuts={"All (Softmax)": 5}
    )
    by_model = {row["model"]: row for row in rows if row["rep"] == 0}
    assert len(rows) == 2 * (len(models) + 1 + 3)
    assert by_model["Top-5"]["support"] == by_model["Top-5 warm start"]["support"] == 5
    assert by_model["All (Softmax), cut to 5"]["support"] == 5
    assert by_model["All (Softmax)"]["support"] == 106
    assert maps["Top-5|alpha_0"].shape == (2000, 3, 106)


def test_case_study_takes_the_first_repetition_with_the_highest_and_lowest_recall():
    recall = [0.2, 0.0, 0.6, 0.0, 0.6]
    rows = [{"rep": r, "model": REPRESENTATIVE, "recall": value} for r, value in enumerate(recall)]
    maps = {f"{REPRESENTATIVE}|{name}_{r}": np.full(3, r) for name in ("alpha", "logit") for r in range(5)}
    maps |= {f"{name}_{r}": np.full((6, 1), r) for name in ("y", "truth", "active") for r in range(5)}
    cases = _case_study(rows, maps)
    assert cases["success_rep"] == 2 and cases["failure_rep"] == 1
    assert (cases["success_alpha"] == 2).all() and cases["failure_active"].shape == (6,)
