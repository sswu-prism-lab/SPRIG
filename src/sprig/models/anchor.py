"""Pseudo-node ("anchor") models: Anchor, Hybrid A, and Hybrid B.

Each modality is summarized by an anchor. Region-gene cross-attention updates the anchors, which
then refine the nodes of the *other* modality through gates that start almost closed.

============  =====================================================================
``readout``   classifier input
============  =====================================================================
``anchor``    refined nodes + anchors
``A``         original features + anchors
``B``         original features + anchors + refined nodes
============  =====================================================================
"""

from __future__ import annotations

import torch
from torch import nn

from ..data import REGIONS
from .layers import GeneTokens, RegionTokens, mlp, norm_mlp

READOUTS = ("anchor", "A", "B")


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        weights = self.score(nodes).squeeze(-1).softmax(dim=-1)
        return torch.sum(nodes * weights.unsqueeze(-1), dim=1)


class AnchorNet(nn.Module):
    def __init__(
        self,
        num_genes: int,
        readout: str = "anchor",
        mri_dim: int = 512,
        projection_dim: int = 64,
        gene_embedding_dim: int = 32,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.45,
        gate_init: float = -5.0,
    ):
        super().__init__()
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
        self.readout = readout
        # The order of the modules fixes the random initialization of a given seed.
        if readout != "anchor":
            self.raw_mri = norm_mlp(len(REGIONS) * mri_dim, hidden_dim, hidden_dim, dropout)
            self.raw_gene = norm_mlp(num_genes, hidden_dim, hidden_dim, dropout)
        self.region_tokens = RegionTokens(len(REGIONS), mri_dim, projection_dim, hidden_dim, dropout)
        self.gene_tokens = GeneTokens(num_genes, gene_embedding_dim, hidden_dim, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            hidden_dim, heads, dim_feedforward=2 * hidden_dim, dropout=dropout, batch_first=True, activation="gelu"
        )
        self.region_local = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.gene_local = norm_mlp(hidden_dim, hidden_dim, hidden_dim, dropout, nn.GELU)
        self.region_pool = AttentionPool(hidden_dim)
        self.gene_pool = AttentionPool(hidden_dim)
        self.region_to_gene = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.gene_to_region = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.region_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.gene_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        nn.init.constant_(self.region_gate.bias, gate_init)
        nn.init.constant_(self.gene_gate.bias, gate_init)
        self.dropout = nn.Dropout(dropout)
        self.classifier = mlp(hidden_dim * (6 if readout == "B" else 4), hidden_dim, 2, dropout)

    def forward(self, mri: torch.Tensor, gene: torch.Tensor, return_details: bool = False):
        original = []
        if self.readout != "anchor":
            original = [self.raw_mri(mri.flatten(1)), self.raw_gene(gene[:, :, 0])]

        regions = self.region_tokens(mri)
        genes = self.gene_tokens(gene)
        regions = self.region_local(regions)
        genes = genes + self.gene_local(genes)

        region_anchor = self.region_pool(regions)
        gene_anchor = self.gene_pool(genes)
        region_update, attention = self.region_to_gene(regions, genes, genes)  # attention: (B, R, G), mean over heads
        gene_update, _ = self.gene_to_region(genes, regions, regions)

        # Each modality is refined by the anchor of the other one.
        anchor_for_regions = gene_anchor + gene_update.mean(dim=1)
        anchor_for_genes = region_anchor + region_update.mean(dim=1)
        refined_regions, region_gate = _gated_refinement(self.region_gate, regions, anchor_for_regions)
        refined_genes, gene_gate = _gated_refinement(self.gene_gate, genes, anchor_for_genes)

        anchors = [anchor_for_regions, anchor_for_genes]
        refined = [refined_regions.mean(dim=1), refined_genes.mean(dim=1)]
        parts = {"anchor": refined + anchors, "A": original + anchors, "B": original + anchors + refined}[self.readout]
        logits = self.classifier(self.dropout(torch.cat(parts, dim=-1)))
        if not return_details:
            return logits
        return logits, {
            "weight": attention,
            "region_gate": region_gate.mean(dim=-1).unsqueeze(2).expand_as(attention),
            "gene_gate": gene_gate.mean(dim=-1).unsqueeze(1).expand_as(attention),
        }


def _gated_refinement(gate_layer: nn.Linear, nodes: torch.Tensor, anchor: torch.Tensor):
    anchor = anchor.unsqueeze(1).expand_as(nodes)
    gate = gate_layer(torch.cat([nodes, anchor], dim=-1)).sigmoid()
    return (1.0 - gate) * nodes + gate * anchor, gate
