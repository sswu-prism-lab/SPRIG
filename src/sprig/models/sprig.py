"""SPRIG and its variants.

The network scores all region-gene pairs of a patient, selects some of them, and exchanges messages in
both directions along the selected pairs. The classifier receives the refined tokens together with the
original MRI and genomic features. The simulation study uses the same network (``simulation/model.py``).
The variants differ only in ``interact``:

====================  ======================================================================
``TopKSprig``         the k genes with the highest score in each region (k = None: all genes)
``RandomSprig``       k genes drawn at random (control)
``SparseSprig``       support learned by a sparse normalizer (entmax-1.5, sparsemax) or softmax
``GatedSprig``        softmax weights multiplied by a learned sigmoid gate per pair
``NoMessageSprig``    no interaction, k = 0 (control)
====================  ======================================================================

Shapes: B patients, R regions, G genes, H hidden units.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from ..data import REGIONS
from ..normalizers import NORMALIZERS
from .layers import lookup_all, mlp


@dataclass
class Interaction:
    region_to_gene: torch.Tensor  # (B, R, G) weights of the genes that inform a region
    gene_to_region: torch.Tensor  # (B, G, R) weights of the regions that inform a gene
    details: dict[str, torch.Tensor] = field(default_factory=dict)  # further (B, R, G) maps


def _skip_initialization(*sizes: tuple[int, int]) -> None:
    """Advance the random generator by the initialization of linear layers of these (input, output) sizes."""
    for in_dim, out_dim in sizes:
        nn.Linear(in_dim, out_dim)


class SprigBase(nn.Module):
    def __init__(
        self,
        num_genes: int,
        mri_dim: int = 512,
        gene_embedding_dim: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.45,
        residual_init: float = 3.0,
    ):
        super().__init__()
        h, regions = hidden_dim, len(REGIONS)
        self.hidden_dim = h
        self.num_genes = num_genes

        # The published models were initialized by way of an earlier version with more layers. Skipping
        # those layers and keeping the order below gives a seed the same initial weights as in the paper.
        _skip_initialization((regions * mri_dim, h), (h, h), (num_genes, h), (h, h))
        self.region_projection = nn.Linear(mri_dim, h)
        _skip_initialization((h, h))
        self.region_embedding = nn.Embedding(regions, h)
        self.gene_embedding = nn.Embedding(num_genes, gene_embedding_dim)
        self.gene_projection = nn.Linear(gene_embedding_dim + 2, h)
        _skip_initialization(*[(h, h)] * 5)

        self.query = nn.Linear(h, h, bias=False)
        self.key = nn.Linear(h, h, bias=False)
        self.pair_bias = nn.Parameter(torch.zeros(regions, num_genes))
        self.build_selector(h, dropout)

        self.region_message = mlp(h, h, h, dropout, nn.GELU)
        self.gene_message = mlp(h, h, h, dropout, nn.GELU)
        self.region_norm = nn.LayerNorm(h)
        self.gene_norm = nn.LayerNorm(h)
        # Residual scales: lambda = sigmoid(rho), one per direction. sigmoid(3) = 0.95.
        self.rho_mri = nn.Parameter(torch.tensor(float(residual_init)))
        self.rho_gene = nn.Parameter(torch.tensor(float(residual_init)))

        _skip_initialization((4 * h, h))
        output = nn.Linear(h, 2)
        self.region_projection.reset_parameters()
        self.gene_projection.reset_parameters()
        self.dropout = nn.Dropout(dropout)
        original_dim = regions * mri_dim + num_genes
        self.classifier = nn.Sequential(nn.Linear(original_dim + 2 * h, h), nn.ReLU(), nn.Dropout(dropout), output)

    def build_selector(self, hidden_dim: int, dropout: float) -> None:
        """Create the parameters of the selection mechanism, if it has any."""

    def interact(self, scores: torch.Tensor, regions: torch.Tensor, genes: torch.Tensor) -> Interaction:
        raise NotImplementedError

    def encode(self, mri: torch.Tensor, gene: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Region tokens (B, R, H) and gene tokens (B, G, H)."""
        regions = self.region_projection(mri).tanh() + lookup_all(self.region_embedding, mri.size(0))
        identity = lookup_all(self.gene_embedding, gene.size(0))
        return regions, self.gene_projection(torch.cat([identity, gene], dim=-1)).tanh()

    def compatibility(self, regions: torch.Tensor, genes: torch.Tensor) -> torch.Tensor:
        """Score of every region-gene pair, (B, R, G)."""
        dot = torch.einsum("brh,bgh->brg", self.query(regions), self.key(genes))
        return dot / math.sqrt(self.hidden_dim) + self.pair_bias

    def forward(self, mri: torch.Tensor, gene: torch.Tensor, return_details: bool = False):
        regions, genes = self.encode(mri, gene)
        scores = self.compatibility(regions, genes)
        interaction = self.interact(scores, regions, genes)

        # Both messages use the tokens from before the update.
        to_regions = torch.einsum("brg,bgh->brh", interaction.region_to_gene, genes)
        refined_mri = self.region_norm(regions + self.rho_mri.sigmoid() * self.region_message(to_regions))
        to_genes = torch.einsum("bgr,brh->bgh", interaction.gene_to_region, regions)
        refined_gene = self.gene_norm(genes + self.rho_gene.sigmoid() * self.gene_message(to_genes))

        logits = self.classify(mri, gene, refined_mri, refined_gene)
        return (logits, {"score": scores, **interaction.details}) if return_details else logits

    def classify(self, mri, gene, regions, genes) -> torch.Tensor:
        """Classify the original features, (B, R * D) and (B, G), together with the mean tokens."""
        fused = torch.cat([mri.flatten(1), gene[:, :, 0], regions.mean(dim=1), genes.mean(dim=1)], dim=-1)
        return self.classifier(self.dropout(fused))

    def residual_scales(self) -> dict[str, float]:
        return {"lambda_mri": self.rho_mri.sigmoid().item(), "lambda_gene": self.rho_gene.sigmoid().item()}


class TopKSprig(SprigBase):
    """Proposed model: patient-specific Top-k gene selection in every region."""

    def __init__(self, num_genes: int, k: int | None, **kwargs):
        super().__init__(num_genes, **kwargs)
        self.k = k

    def select(self, scores: torch.Tensor) -> torch.Tensor:
        if self.k is None or self.k >= scores.size(-1):
            return torch.ones_like(scores, dtype=torch.bool)
        top = scores.topk(self.k, dim=-1).indices
        return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True)

    def interact(self, scores, regions, genes) -> Interaction:
        selected = self.select(scores)
        masked = scores.masked_fill(~selected, -1e9)
        region_to_gene = masked.softmax(dim=-1)
        # A gene that no region selected receives no message.
        gene_to_region = masked.transpose(1, 2).softmax(dim=-1) * selected.any(dim=1).unsqueeze(-1)
        return Interaction(region_to_gene, gene_to_region, {"weight": region_to_gene, "selected": selected})


class RandomSprig(TopKSprig):
    """Control: k genes drawn at random for each patient and region, in every forward pass."""

    def select(self, scores: torch.Tensor) -> torch.Tensor:
        return super().select(torch.rand_like(scores))


class SparseSprig(SprigBase):
    """Support chosen by the normalizer: ``softmax`` (dense control), ``entmax15``, or ``sparsemax``."""

    def __init__(self, num_genes: int, method: str, **kwargs):
        super().__init__(num_genes, **kwargs)
        self.normalize = NORMALIZERS[method]

    def interact(self, scores, regions, genes) -> Interaction:
        region_to_gene = self.normalize(scores, dim=-1)
        gene_to_region = self.normalize(scores.transpose(1, 2), dim=-1)
        return Interaction(region_to_gene, gene_to_region, {"weight": region_to_gene, "selected": region_to_gene > 0})


class GatedSprig(SprigBase):
    """Softmax attention multiplied by a learned sigmoid gate ("Adaptive sigmoid").

    Train it with ``gate_penalized_cross_entropy``, which adds the mean gate value to the loss.
    """

    def __init__(self, num_genes: int, gate_bias_init: float = -1.0, **kwargs):
        self.gate_bias_init = gate_bias_init
        super().__init__(num_genes, **kwargs)

    def build_selector(self, hidden_dim, dropout) -> None:
        self.gate = mlp(2 * hidden_dim, hidden_dim, 1, dropout)
        nn.init.constant_(self.gate[-1].bias, self.gate_bias_init)

    def interact(self, scores, regions, genes) -> Interaction:
        attention = scores.softmax(dim=-1)
        shape = (*scores.shape, self.hidden_dim)
        pairs = torch.cat([regions.unsqueeze(2).expand(shape), genes.unsqueeze(1).expand(shape)], dim=-1)
        gate = self.gate(pairs).squeeze(-1).sigmoid()
        weight = attention * gate
        gene_to_region = scores.transpose(1, 2).softmax(dim=-1) * gate.transpose(1, 2)
        return Interaction(weight, gene_to_region, {"attention": attention, "gate": gate, "weight": weight})


def gate_penalized_cross_entropy(penalty: float):
    """Loss function of ``GatedSprig``: weighted cross-entropy + penalty * mean gate value."""

    def loss_function(model, inputs, labels, weights):
        logits, details = model(*inputs, return_details=True)
        cross_entropy = F.cross_entropy(logits, labels, weight=weights)
        gate_mean = details["gate"].mean()
        return cross_entropy + penalty * gate_mean, {"train_ce": cross_entropy, "train_gate_mean": gate_mean}

    return loss_function


class NoMessageSprig(SprigBase):
    """Control without interaction (k = 0): the initial tokens go straight to the classifier.

    The unused interaction parameters are kept so that a seed gives the same initialization as for SPRIG.
    """

    def forward(self, mri, gene):
        return self.classify(mri, gene, *self.encode(mri, gene))
