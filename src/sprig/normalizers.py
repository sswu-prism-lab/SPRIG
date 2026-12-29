"""Score normalizers with full (softmax) or learned sparse (entmax-1.5, sparsemax) support."""

from __future__ import annotations

import torch


def _ranks_like(x: torch.Tensor, dim: int) -> torch.Tensor:
    """1, 2, ... along ``dim``, broadcastable to ``x``."""
    shape = [1] * x.dim()
    shape[dim] = -1
    return torch.arange(1, x.size(dim) + 1, device=x.device, dtype=x.dtype).view(shape)


def sparsemax(scores: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Euclidean projection of the scores onto the simplex (Martins and Astudillo, 2016)."""
    z = scores - scores.max(dim=dim, keepdim=True).values
    z_sorted = torch.sort(z, descending=True, dim=dim).values
    cumulative = z_sorted.cumsum(dim)
    support = 1 + _ranks_like(z, dim) * z_sorted > cumulative
    k = support.sum(dim=dim, keepdim=True).clamp(min=1)
    tau = (cumulative.gather(dim, k - 1) - 1) / k.to(z.dtype)
    return torch.clamp(z - tau, min=0.0)


def entmax15(scores: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact entmax with alpha = 1.5 (Peters et al., 2019). The factor 1/2 belongs to the closed form."""
    x = scores / 2
    x = x - x.max(dim=dim, keepdim=True).values
    x_sorted = torch.sort(x, descending=True, dim=dim).values
    rank = _ranks_like(x, dim)
    mean = x_sorted.cumsum(dim) / rank
    mean_square = (x_sorted**2).cumsum(dim) / rank
    delta = (1 - rank * (mean_square - mean**2)) / rank
    # Threshold for every possible support size. The support is the set of scores above their own threshold.
    tau = mean - torch.sqrt(delta.clamp(min=0))
    k = (tau <= x_sorted).sum(dim=dim, keepdim=True)
    return torch.clamp(x - tau.gather(dim, k - 1), min=0.0) ** 2


NORMALIZERS = {"softmax": torch.softmax, "entmax15": entmax15, "sparsemax": sparsemax}
