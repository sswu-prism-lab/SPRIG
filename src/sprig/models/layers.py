"""Building blocks shared by the networks."""

from __future__ import annotations

import torch
from torch import nn


def mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float, activation=nn.ReLU) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim), activation(), nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim)
    )


def norm_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float, activation=nn.ReLU) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(in_dim), *mlp(in_dim, hidden_dim, out_dim, dropout, activation))


class RegionTokens(nn.Module):
    """Projected MRI features plus a learned region embedding."""

    def __init__(self, num_regions: int, mri_dim: int, projection_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.project = norm_mlp(mri_dim, projection_dim, hidden_dim, dropout)
        self.identity = nn.Embedding(num_regions, hidden_dim)

    def forward(self, mri: torch.Tensor) -> torch.Tensor:
        return self.project(mri) + lookup_all(self.identity, mri.size(0))


class GeneTokens(nn.Module):
    """Learned gene embedding combined with the patient value and the cohort mean of the gene."""

    def __init__(self, num_genes: int, embedding_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.identity = nn.Embedding(num_genes, embedding_dim)
        self.project = mlp(embedding_dim + 2, hidden_dim, hidden_dim, dropout)

    def forward(self, gene: torch.Tensor) -> torch.Tensor:
        return self.project(torch.cat([lookup_all(self.identity, gene.size(0)), gene], dim=-1))


def lookup_all(embedding: nn.Embedding, batch_size: int) -> torch.Tensor:
    """All embeddings for every patient, (B, entries, dim).

    Broadcasting ``embedding.weight`` is equivalent, but accumulates the gradient in another order.
    The lookup keeps training identical, bit for bit, to the code that produced the paper's results.
    """
    ids = torch.arange(embedding.num_embeddings, device=embedding.weight.device)
    return embedding(ids.expand(batch_size, -1))
