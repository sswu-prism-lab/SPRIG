"""Heterogeneous graph transformer (HGT) baselines. Requires PyTorch Geometric.

Both build one graph per patient with three region nodes and one node per gene, run a single HGT
layer, and classify the mean-pooled region and gene nodes.

HGT (complete): every region is connected to every gene in every patient.
HGT (selected edges, weighted): a region-gene edge exists only for genes that are altered in the
    patient, and each message is multiplied by a learned gate, ``sigmoid(MLP([source, target]))``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense import HeteroDictLinear, HeteroLinear
from torch_geometric.nn.inits import ones
from torch_geometric.nn.parameter_dict import ParameterDict
from torch_geometric.utils import softmax
from torch_geometric.utils.hetero import construct_bipartite_edge_index

from ..data import RegionGeneDataset
from .layers import mlp

REGION_TO_GENE = ("mri", "to", "gene")
GENE_TO_REGION = ("gene", "to", "mri")
REGION_TO_REGION = ("mri", "self", "mri")
GENE_TO_GENE = ("gene", "self", "gene")
CROSS_MODAL = (REGION_TO_GENE, GENE_TO_REGION)
METADATA = (["mri", "gene"], [*CROSS_MODAL, REGION_TO_REGION, GENE_TO_GENE])


class PatientGraphDataset(torch.utils.data.Dataset):
    """Turn the samples of a ``RegionGeneDataset`` into graphs.

    Regions are fully connected and genes have only self-loops. ``altered_only`` restricts the
    region-gene edges to genes whose raw value exceeds 0.5.
    """

    def __init__(self, samples: RegionGeneDataset, altered_only: bool):
        self.samples = samples
        self.altered_only = altered_only

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, item: int) -> HeteroData:
        sample = self.samples[item]
        regions = torch.arange(sample["mri"].size(0))
        genes = torch.arange(sample["gene"].size(0))
        linked = genes[sample["gene_raw"] > 0.5] if self.altered_only else genes

        data = HeteroData()
        data["mri"].x = sample["mri"]
        data["gene"].x = sample["gene"]
        data["gene"].node_id = genes
        data[REGION_TO_GENE].edge_index = _all_pairs(regions, linked)
        data[GENE_TO_REGION].edge_index = _all_pairs(linked, regions)
        data[REGION_TO_REGION].edge_index = _all_pairs(regions, regions)
        data[GENE_TO_GENE].edge_index = torch.stack([genes, genes])
        data.y = sample["label"]
        data.subject_id = sample["subject_id"]
        return data


def _all_pairs(source: Tensor, target: Tensor) -> Tensor:
    return torch.cartesian_prod(source, target).t().contiguous()


class HGTClassifier(nn.Module):
    """HGT (complete) if ``gated`` is false, otherwise HGT (selected edges, weighted)."""

    def __init__(
        self,
        num_genes: int,
        gated: bool,
        mri_dim: int = 512,
        projection_dim: int = 64,
        gene_embedding_dim: int = 32,
        hidden_dim: int = 64,
        heads: int = 4,
        layers: int = 1,
        dropout: float = 0.5,
    ):
        super().__init__()
        # The order of the modules fixes the random initialization of a given seed.
        self.region_project = nn.Sequential(
            nn.LayerNorm(mri_dim), nn.Linear(mri_dim, projection_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.region_in = nn.Linear(projection_dim, hidden_dim)
        self.gene_embedding = nn.Embedding(num_genes, gene_embedding_dim)
        self.gene_in = nn.Sequential(nn.Linear(gene_embedding_dim + 2, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.edge_gate = mlp(2 * hidden_dim, hidden_dim, 1, dropout) if gated else None
        conv = GatedHGTConv if gated else HGTConv
        self.convs = nn.ModuleList([conv(hidden_dim, hidden_dim, METADATA, heads=heads) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.classifier = mlp(2 * hidden_dim, hidden_dim, 2, dropout)

    def forward(self, data: HeteroData, return_edge_gates: bool = False):
        gene_input = torch.cat([self.gene_embedding(data["gene"].node_id), data["gene"].x], dim=-1)
        nodes = {
            "mri": F.relu(self.region_in(self.region_project(data["mri"].x))),
            "gene": self.gene_in(gene_input),
        }
        edges = data.edge_index_dict
        gates = None
        for conv in self.convs:
            if self.edge_gate is None:
                nodes = conv(nodes, edges)
            else:
                gates = {edge_type: self._gate(nodes, edge_type, edges) for edge_type in CROSS_MODAL}
                nodes = conv(nodes, edges, gates)
            nodes = {node_type: F.relu(x) for node_type, x in nodes.items()}
        pooled = [_mean_pool(nodes[node_type], data[node_type].batch) for node_type in ("mri", "gene")]
        logits = self.classifier(self.dropout(torch.cat(pooled, dim=-1)))
        return (logits, gates) if return_edge_gates else logits

    def _gate(self, nodes: dict[str, Tensor], edge_type: tuple, edges: dict) -> Tensor:
        source, target = edges[edge_type]
        if source.numel() == 0:
            return nodes[edge_type[0]].new_zeros(0)
        pairs = torch.cat([nodes[edge_type[0]][source], nodes[edge_type[-1]][target]], dim=-1)
        return self.edge_gate(pairs).sigmoid().view(-1)


def _mean_pool(x: Tensor, batch: Tensor) -> Tensor:
    size = int(batch.max()) + 1
    total = x.new_zeros((size, x.size(-1))).index_add_(0, batch, x)
    return total / torch.bincount(batch, minlength=size).clamp_min(1).to(x.dtype).view(-1, 1)


class GatedHGTConv(MessagePassing):
    """``HGTConv`` of PyTorch Geometric with one extra input: a multiplicative gate per edge."""

    def __init__(self, in_channels: int, out_channels: int, metadata, heads: int = 1):
        super().__init__(aggr="add", node_dim=0)
        if out_channels % heads != 0:
            raise ValueError("'out_channels' must be divisible by 'heads'")
        node_types, self.edge_types = metadata
        self.out_channels, self.heads, self.head_dim = out_channels, heads, out_channels // heads
        self.edge_type_index = {edge_type: i for i, edge_type in enumerate(self.edge_types)}
        self.kqv_lin = HeteroDictLinear({node_type: in_channels for node_type in node_types}, 3 * out_channels)
        self.out_lin = HeteroDictLinear(out_channels, out_channels, types=node_types)
        num_relations = heads * len(self.edge_types)
        self.k_rel = HeteroLinear(self.head_dim, self.head_dim, num_relations, bias=False, is_sorted=True)
        self.v_rel = HeteroLinear(self.head_dim, self.head_dim, num_relations, bias=False, is_sorted=True)
        self.skip = ParameterDict({node_type: nn.Parameter(torch.empty(1)) for node_type in node_types})
        self.p_rel = ParameterDict({"__".join(t): nn.Parameter(torch.empty(1, heads)) for t in self.edge_types})
        self.reset_parameters()

    def reset_parameters(self) -> None:
        super().reset_parameters()
        for layer in (self.kqv_lin, self.out_lin, self.k_rel, self.v_rel):
            layer.reset_parameters()
        ones(self.skip)
        ones(self.p_rel)

    def forward(self, x_dict: dict[str, Tensor], edge_index_dict: dict, gate_dict: dict) -> dict[str, Tensor]:
        """Edge types that are missing in ``gate_dict`` are not gated."""
        keys, queries, values = {}, {}, {}
        for node_type, kqv in self.kqv_lin(x_dict).items():
            k, q, v = torch.tensor_split(kqv, 3, dim=1)
            shape = (-1, self.heads, self.head_dim)
            keys[node_type], queries[node_type], values[node_type] = k.view(shape), q.view(shape), v.view(shape)

        target_offset, start = {}, 0
        for node_type, q in queries.items():
            target_offset[node_type] = start
            start += q.size(0)
        q = torch.cat(list(queries.values()))
        k, v, source_offset = self._relation_specific_sources(keys, values, edge_index_dict)

        gates = {
            edge_type: gate_dict[edge_type].view(-1, 1)
            if edge_type in gate_dict
            else q.new_ones((edge_index.size(1), 1))
            for edge_type, edge_index in edge_index_dict.items()
        }
        edge_index, relation_prior = construct_bipartite_edge_index(
            edge_index_dict, source_offset, target_offset, edge_attr_dict=self.p_rel, num_nodes=k.size(0)
        )
        _, gate = construct_bipartite_edge_index(
            edge_index_dict, source_offset, target_offset, edge_attr_dict=gates, num_nodes=k.size(0)
        )
        out = self.propagate(edge_index, k=k, q=q, v=v, edge_attr=relation_prior, gate=gate)

        messages = {t: F.gelu(out[start : start + queries[t].size(0)]) for t, start in target_offset.items()}
        result = {}
        for node_type, update in self.out_lin(messages).items():
            alpha = self.skip[node_type].sigmoid()
            result[node_type] = alpha * update + (1 - alpha) * x_dict[node_type]
        return result

    def _relation_specific_sources(self, keys: dict, values: dict, edge_index_dict: dict):
        """Transform keys and values once per edge type. Returns them stacked, with the offset of each type."""
        offset, start = {}, 0
        k_parts, v_parts, relations = [], [], []
        for edge_type in edge_index_dict:
            k = keys[edge_type[0]]
            offset[edge_type] = start
            start += k.size(0)
            head = torch.arange(self.heads, device=k.device).view(-1, 1).expand(-1, k.size(0))
            relations.append(head * len(self.edge_types) + self.edge_type_index[edge_type])
            k_parts.append(k)
            v_parts.append(values[edge_type[0]])
        relation = torch.cat(relations, dim=1).flatten()

        def transform(parts: list[Tensor], linear: HeteroLinear) -> Tensor:
            stacked = torch.cat(parts).transpose(0, 1).reshape(-1, self.head_dim)
            return linear(stacked, relation).view(self.heads, -1, self.head_dim).transpose(0, 1)

        return transform(k_parts, self.k_rel), transform(v_parts, self.v_rel), offset

    def message(self, k_j, q_i, v_j, edge_attr, gate, index, ptr, size_i) -> Tensor:
        alpha = (q_i * k_j).sum(dim=-1) * edge_attr / math.sqrt(self.head_dim)
        alpha = softmax(alpha, index, ptr, size_i)
        return (v_j * alpha.view(-1, self.heads, 1) * gate.view(-1, 1, 1)).view(-1, self.out_channels)
