"""JAX implementation of the SPRIG network, for training many repetitions in one program.

It is the same network as ``sprig.models.TopKSprig`` and its variants, which are used on BraTS:
``tests/test_simulation.py`` copies the weights and compares the outputs. Only the numbers of genes and
MRI features differ, and the output is the difference of the two class logits.

Shapes: B patients, R regions, G genes, H hidden units.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from settings import REGIONS

HIDDEN_DIM = 64
GENE_EMBEDDING_DIM = 32
RESIDUAL_INIT = 3.0  # initial rho; the residual scale is lambda = sigmoid(rho)
EXCLUDED = -1e9


@dataclass(frozen=True)
class ModelSpec:
    """``selection``: none (no messages), softmax, entmax15, sparsemax, topk, or random.

    ``warm_start`` applies to top-k: training begins with dense attention, the support shrinks to k between
    20% and 60% of the steps, and only checkpoints from the last 40% are eligible.
    """

    selection: str
    k: int = 0
    warm_start: bool = False


@dataclass(frozen=True)
class Hyperparameters:
    lr: float = 2e-3
    dropout: float = 0.45
    weight_decay: float = 1e-2
    steps: int = 1500
    validate_every: int = 25
    batch_size: int = 64


# --------------------------------------------------------------------------------------- selection


def sparsemax(scores):
    z = -jnp.sort(-scores, -1)
    rank = jnp.arange(1, scores.shape[-1] + 1)
    excess = jnp.cumsum(z, -1) - 1
    support = (z * rank > excess).sum(-1, keepdims=True)
    return jnp.maximum(scores - jnp.take_along_axis(excess, support - 1, -1) / support, 0)


def entmax15(scores):
    s = scores / 2
    z = -jnp.sort(-s, -1)
    rank = jnp.arange(1, s.shape[-1] + 1)
    mean = jnp.cumsum(z, -1) / rank
    spread = rank * (jnp.cumsum(z**2, -1) / rank - mean**2)
    tau = mean - jnp.sqrt(jnp.maximum((1 - spread) / rank, 1e-12))
    support = (tau <= z).sum(-1, keepdims=True)
    return jnp.maximum(s - jnp.take_along_axis(tau, support - 1, -1), 0) ** 2


def select(scores, selection: str, k, key):
    """Weights over the genes and over the regions, both (B, R, G). ``k`` may be traced."""
    if selection in ("topk", "random"):
        ranking = scores if selection == "topk" else jax.random.uniform(key, scores.shape)
        threshold = -jnp.sort(-ranking, -1)[..., k - 1][..., None]
        mask = ranking >= jax.lax.stop_gradient(threshold)
        masked = jnp.where(mask, scores, EXCLUDED)
        # A gene that no region selected receives no message.
        to_genes = jnp.where(mask.any(1, keepdims=True), jax.nn.softmax(masked, 1), 0) * mask
        return jax.nn.softmax(masked, -1), to_genes
    normalize = {"softmax": jax.nn.softmax, "sparsemax": sparsemax, "entmax15": entmax15}[selection]
    return normalize(scores), normalize(scores.swapaxes(1, 2)).swapaxes(1, 2)


# ----------------------------------------------------------------------------------------- network


def _init_linear(key, in_dim: int, out_dim: int) -> dict:
    """The default initialization of ``torch.nn.Linear``."""
    weight_key, bias_key = jax.random.split(key)
    bound = 1 / np.sqrt(in_dim)
    return {
        "w": jax.random.uniform(weight_key, (in_dim, out_dim), minval=-bound, maxval=bound),
        "b": jax.random.uniform(bias_key, (out_dim,), minval=-bound, maxval=bound),
    }


def _linear(p: dict, x):
    return x @ p["w"] + p["b"]


def _layer_norm(p: dict, x):
    x = x - x.mean(-1, keepdims=True)
    return x / jnp.sqrt((x**2).mean(-1, keepdims=True) + 1e-5) * p["scale"] + p["shift"]


def _gelu(x):
    return jax.nn.gelu(x, approximate=False)


def init_parameters(key, selection: str, mri_dim: int, genes: int) -> dict:
    keys = iter(jax.random.split(key, 40))  # the order below fixes the initialization
    h, e = HIDDEN_DIM, GENE_EMBEDDING_DIM

    def mlp(in_dim: int, out_dim: int) -> dict:
        return {"hidden": _init_linear(next(keys), in_dim, h), "output": _init_linear(next(keys), h, out_dim)}

    parameters = {
        "region_projection": _init_linear(next(keys), mri_dim, h),
        "region_embedding": jax.random.normal(next(keys), (REGIONS, h)),
        "gene_embedding": jax.random.normal(next(keys), (genes, e)),
        "gene_projection": _init_linear(next(keys), e + 2, h),
        "classifier": mlp(REGIONS * mri_dim + genes + 2 * h, 2),
    }
    if selection != "none":
        parameters |= {
            "query": _init_linear(next(keys), h, h)["w"],
            "key": _init_linear(next(keys), h, h)["w"],
            "pair_bias": jnp.zeros((REGIONS, genes)),
            "region_message": mlp(h, h),
            "gene_message": mlp(h, h),
            "region_norm": {"scale": jnp.ones(h), "shift": jnp.zeros(h)},
            "gene_norm": {"scale": jnp.ones(h), "shift": jnp.zeros(h)},
            "rho_mri": jnp.array(RESIDUAL_INIT),
            "rho_gene": jnp.array(RESIDUAL_INIT),
        }
    return parameters


def forward(p: dict, mri, genes, gene_mean, selection: str, k, key, dropout: float = 0.0):
    """Logits (B,) and attention weights (B, R, G), or None without messages."""
    batch = mri.shape[0]
    keys = iter(jax.random.split(key, 12))

    def drop(x):
        return x * jax.random.bernoulli(next(keys), 1 - dropout, x.shape) / (1 - dropout) if dropout > 0 else x

    def mlp(p, x, activation):
        return _linear(p["output"], drop(activation(_linear(p["hidden"], x))))

    regions = jnp.tanh(_linear(p["region_projection"], mri)) + p["region_embedding"]
    # Only the value of a gene differs between patients, so its contribution to the token is added last.
    shared = jnp.concatenate([p["gene_embedding"], jnp.zeros((len(gene_mean), 1)), gene_mean[:, None]], -1)
    value = genes[..., None] * p["gene_projection"]["w"][GENE_EMBEDDING_DIM]
    tokens = jnp.tanh(_linear(p["gene_projection"], shared) + value)
    weights = None
    if selection != "none":
        scores = jnp.einsum("brh,bgh->brg", regions @ p["query"], tokens @ p["key"])
        scores = scores / np.sqrt(HIDDEN_DIM) + p["pair_bias"]
        weights, to_genes = select(scores, selection, k, next(keys))
        # Both messages use the tokens from before the update.
        region_input, gene_input = weights @ tokens, jnp.einsum("brg,brh->bgh", to_genes, regions)
        region_update = jax.nn.sigmoid(p["rho_mri"]) * mlp(p["region_message"], region_input, _gelu)
        gene_update = jax.nn.sigmoid(p["rho_gene"]) * mlp(p["gene_message"], gene_input, _gelu)
        regions = _layer_norm(p["region_norm"], regions + region_update)
        tokens = _layer_norm(p["gene_norm"], tokens + gene_update)
    features = jnp.concatenate([mri.reshape(batch, -1), genes, regions.mean(1), tokens.mean(1)], -1)
    logits = mlp(p["classifier"], drop(features), jax.nn.relu)
    return logits[:, 1] - logits[:, 0], weights


# ---------------------------------------------------------------------------------------- training


def _cross_entropy(logits, labels):
    return optax.sigmoid_binary_cross_entropy(logits, labels).mean()


def _support_size(spec: ModelSpec, step, steps: int, genes: int):
    """k at a training step. A warm start interpolates geometrically from all genes to k."""
    if not spec.warm_start:
        return spec.k
    progress = jnp.clip((step / steps - 0.2) / 0.4, 0, 1)
    return jnp.round(jnp.exp((1 - progress) * jnp.log(genes * 1.0) + progress * jnp.log(spec.k * 1.0))).astype(int)


def fit(key, train: tuple, validation: tuple, gene_mean, spec: ModelSpec, hp: Hyperparameters):
    """Train one repetition; ``jax.lax.map`` runs several. Data are (mri, genes, labels).

    Returns the parameters with the lowest validation loss, and that loss.
    """
    mri, genes, labels = train
    n = mri.shape[0]
    init_key, key = jax.random.split(key)
    parameters = init_parameters(init_key, spec.selection, mri.shape[-1], genes.shape[-1])
    optimizer = optax.adamw(hp.lr, weight_decay=hp.weight_decay)
    first_eligible_step = 0.6 * hp.steps if spec.warm_start else 0

    def loss(parameters, key, k):
        batch_key, forward_key = jax.random.split(key)
        i = jax.random.randint(batch_key, (min(hp.batch_size, n),), 0, n)
        logits, _ = forward(parameters, mri[i], genes[i], gene_mean, spec.selection, k, forward_key, hp.dropout)
        return _cross_entropy(logits, labels[i])

    def train_step(carry, inputs):
        parameters, state = carry
        key, step = inputs
        gradient = jax.grad(loss)(parameters, key, _support_size(spec, step, hp.steps, genes.shape[-1]))
        updates, state = optimizer.update(gradient, state, parameters)
        return (optax.apply_updates(parameters, updates), state), None

    def train_and_validate(carry, inputs):
        parameters, state, best_loss, best = carry
        key, block = inputs
        steps = block * hp.validate_every + jnp.arange(hp.validate_every)
        keys = jax.random.split(key, hp.validate_every)
        (parameters, state), _ = jax.lax.scan(train_step, (parameters, state), (keys, steps))
        logits, _ = forward(parameters, *validation[:2], gene_mean, spec.selection, spec.k, key)
        value = _cross_entropy(logits, validation[2])
        better = (value < best_loss) & ((block + 1) * hp.validate_every >= first_eligible_step)
        best = jax.tree.map(lambda new, old: jnp.where(better, new, old), parameters, best)
        return (parameters, state, jnp.where(better, value, best_loss), best), None

    blocks = hp.steps // hp.validate_every
    start = (parameters, optimizer.init(parameters), jnp.inf, parameters)
    (_, _, best_loss, best), _ = jax.lax.scan(
        train_and_validate, start, (jax.random.split(key, blocks), jnp.arange(blocks))
    )
    return best, best_loss


def evaluate(parameters, mri, genes, gene_mean, truth, key, spec: ModelSpec, genes_per_state: int):
    """Test logits and how well the weights recover the true genes.

    The recovery metrics are: share of true genes among the Q largest weights (Q true genes per
    region), total weight on true genes, share of true genes in the support, and support size.
    """
    logits, weights = forward(parameters, mri, genes, gene_mean, spec.selection, spec.k, key)
    if weights is None:
        return logits, jnp.zeros(4)
    tie_break = 1e-9 * jax.random.uniform(key, weights.shape)
    largest = jax.lax.top_k(weights + tie_break, genes_per_state)[1]
    support = weights > 0
    recovery = [
        jnp.take_along_axis(truth, largest, -1).mean(),
        (weights * truth).sum(-1).mean(),
        (support & truth).sum() / truth.sum(),
        support.sum(-1).mean(),
    ]
    return logits, jnp.array(recovery)
