"""Train and test all models on the same simulated repetitions."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from model import Hyperparameters, ModelSpec, evaluate, fit, forward
from settings import standardize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

TEST_PATIENTS = 2000
RECOVERY = ("precision", "mass", "recall", "support")
COLUMNS = ("n", "rho", "rep", "model", "auc", "val_loss", *RECOVERY)


def draw_repetition(setting, n: int, seed: int, repetition: int):
    """Ground truth, mutation rates, and the standardized fitting (80%), validation (20%), and test patients."""
    rng = np.random.default_rng([seed, n, int(setting.rho * 100), repetition])
    task = setting.draw_task(rng)
    train = setting.draw_patients(task, n, rng)
    test = setting.draw_patients(task, TEST_PATIENTS, rng)
    split = round(0.8 * n)
    gene_mean, parts = standardize(train.subset(slice(split)), train.subset(slice(split, None)), test)
    return task, gene_mean, parts


def training_keys(n: int, seed: int, repetitions: int):
    """One random key per repetition. The keys depend on the number of repetitions."""
    return jax.random.split(jax.random.key(seed + n), repetitions)


def run_condition(
    setting,
    n: int,
    repetitions: int,
    seed: int,
    models: Mapping[str, tuple[ModelSpec, Hyperparameters]],
    keep_maps: Iterable[str] = (),
    dense_cuts: Mapping[str, int] | None = None,
    regularization: tuple[float, ...] = (1.0,),
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Result rows of one sample size and, for the models in ``keep_maps``, weights and logits.

    ``dense_cuts`` maps a trained dense model to k: it is also tested with only its k highest-scoring
    genes per region. ``regularization`` lists the values of C for logistic regression, which are
    compared by validation loss.
    """
    tasks, data, rows = [], [], []
    for r in range(repetitions):
        task, gene_mean, parts = draw_repetition(setting, n, seed, r)
        test = parts[-1]
        tasks.append(task)
        data.append((gene_mean, *parts))
        rows += [{"rep": r, **row} for row in _linear_baselines(*parts, regularization)]
        rows.append({"rep": r, "model": "Oracle", "auc": roc_auc_score(test.labels, test.logit)})

    gene_mean = jnp.array(np.stack([d[0] for d in data]), jnp.float32)
    fitting, validation, test = (_stack([d[i] for d in data]) for i in (1, 2, 3))
    truth = jnp.array(np.stack([d[3].truth for d in data]))
    keys = training_keys(n, seed, repetitions)
    maps: dict[str, np.ndarray] = {}

    for name, (spec, hp) in models.items():
        train_all = jax.jit(partial(jax.lax.map, lambda repetition, spec=spec, hp=hp: fit(*repetition, spec, hp)))
        parameters, losses = train_all((keys, fitting, validation, gene_mean))

        def test_rows(label: str, tested: ModelSpec, parameters=parameters) -> tuple[list[dict], np.ndarray]:
            def evaluate_one(repetition):
                return evaluate(*repetition, spec=tested, genes_per_state=setting.genes_per_state)

            logits, recovery = jax.lax.map(evaluate_one, (parameters, *test[:2], gene_mean, truth, keys))
            result = []
            for r in range(repetitions):
                row = {"rep": r, "model": label, "auc": roc_auc_score(data[r][3].labels, np.asarray(logits[r]))}
                if tested.selection != "none":
                    row |= dict(zip(RECOVERY, map(float, recovery[r])))
                result.append(row)
            return result, np.asarray(logits)

        if k := (dense_cuts or {}).get(name):
            rows += test_rows(f"{name}, cut to {k}", ModelSpec("topk", k))[0]
        model_rows, logits = test_rows(name, spec)
        rows += [{**row, "val_loss": float(loss)} for row, loss in zip(model_rows, losses)]
        if name in keep_maps:
            for r in range(repetitions):
                one = jax.tree.map(lambda w, r=r: w[r], parameters)
                _, weights = forward(one, test[0][r], test[1][r], gene_mean[r], spec.selection, spec.k, keys[r])
                maps[f"{name}|alpha_{r}"] = np.asarray(weights)
                maps[f"{name}|logit_{r}"] = logits[r]
    if maps:
        for r in range(repetitions):
            maps |= {f"active_{r}": tasks[r]["active"], f"truth_{r}": data[r][3].truth, f"y_{r}": data[r][3].labels}
    return [{"n": n, "rho": setting.rho, **row} for row in rows], maps


def _stack(patients) -> tuple[jnp.ndarray, ...]:
    return tuple(
        jnp.array(np.stack([getattr(p, name) for p in patients]), jnp.float32) for name in ("mri", "genes", "labels")
    )


def _linear_baselines(fitting, validation, test, regularization) -> list[dict]:
    """Logistic regression on the concatenated inputs, fitted without and with the validation patients."""

    def inputs(p):
        return np.concatenate([p.mri.reshape(len(p.labels), -1), p.genes], 1)

    def model(c, x, y):
        return LogisticRegression(C=c, max_iter=2000).fit(x, y)

    def validation_loss(c):
        score = model(c, inputs(fitting), fitting.labels).decision_function(inputs(validation))
        return np.logaddexp(0, -(2 * validation.labels - 1) * score).mean()

    c = min(regularization, key=validation_loss) if len(regularization) > 1 else regularization[0]
    x_all = np.concatenate([inputs(fitting), inputs(validation)])
    y_all = np.concatenate([fitting.labels, validation.labels])
    fits = {
        "Concat LR": model(c, inputs(fitting), fitting.labels),
        "Concat LR (fit + validation data)": model(c, x_all, y_all),
    }
    return [
        {"model": name, "auc": roc_auc_score(test.labels, fitted.decision_function(inputs(test)))}
        for name, fitted in fits.items()
    ]


def save(rows: list[dict], maps: dict[str, np.ndarray], results: Path, name: str) -> None:
    results.mkdir(parents=True, exist_ok=True)
    with (results / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if maps:
        np.savez_compressed(results / f"{name}_maps.npz", **maps)
