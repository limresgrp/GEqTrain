"""Checkpoint-compatible invariant attention logits with equivariant token values.

This is not nanoPET: rotations/reflections remain exact symmetries. Attention
connects edges sharing their source node, without increasing the graph radius.
"""

import math
from typing import Dict

import torch
from e3nn import o3
from ._graph_mixin import GraphModuleMixin
from .readout import ReadoutModule


class _TokenLayer(torch.nn.Module):
    def __init__(self, irreps, field, num_heads, head_dim):
        super().__init__()
        self.field = field
        self.heads = num_heads
        self.head_dim = head_dim
        self.dim = irreps.dim
        scalar_indices = [i for (_, ir), section in zip(irreps, irreps.slices())
                          if ir == o3.Irrep("0e")
                          for i in range(section.start, section.stop)]
        if len(scalar_indices) < 2:
            raise ValueError("Token attention requires at least two invariant channels")
        self.register_buffer("scalar_indices", torch.tensor(scalar_indices))
        self.scalar_norm = torch.nn.LayerNorm(len(scalar_indices))
        self.query_key = torch.nn.Linear(len(scalar_indices), 2 * num_heads * head_dim, bias=False)
        self.values = o3.Linear(irreps, irreps * num_heads)
        self.output = o3.Linear(irreps * num_heads, irreps)
        self.feedforward = ReadoutModule(
            irreps_in={field: irreps}, field=field, out_field=field,
            out_irreps=irreps, strict_irreps=False,
            readout_latent_kwargs={"mlp_latent_dimensions": [2 * len(scalar_indices)],
                                   "mlp_nonlinearity": "silu"})

    def _pad(self, tensor: torch.Tensor, flat: torch.Tensor, order: torch.Tensor,
             groups: int, width: int, dim: int) -> torch.Tensor:
        padded = tensor.new_zeros((groups * width, self.heads * dim))
        padded[flat] = tensor[order]
        return padded.reshape(groups, width, self.heads, dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        _, inverse, counts = torch.unique(centers, sorted=True, return_inverse=True, return_counts=True)
        order = torch.argsort(inverse, stable=True)
        offsets = counts.cumsum(0) - counts
        slots = torch.arange(len(x), device=x.device) - torch.repeat_interleave(offsets, counts)
        width = int(counts.max())
        flat = inverse[order] * width + slots
        q, k = self.query_key(self.scalar_norm(x[:, self.scalar_indices])).chunk(2, dim=-1)
        # A shared invariant RMS keeps all irrep components on the same scale.
        normalized = x * x.square().mean(-1, keepdim=True).clamp_min(1e-8).rsqrt()
        values = self.values(normalized)

        valid = torch.arange(width, device=x.device)[None, :] < counts[:, None]
        attended = torch.nn.functional.scaled_dot_product_attention(
            self._pad(q, flat, order, len(counts), width, self.head_dim),
            self._pad(k, flat, order, len(counts), width, self.head_dim),
            self._pad(values, flat, order, len(counts), width, self.dim),
            attn_mask=valid[:, None, None, :], dropout_p=0.0)
        attended = attended.transpose(1, 2).reshape(len(counts) * width, -1)[flat]
        restored = torch.empty_like(attended)
        restored[order] = attended
        x = (x + self.output(restored)) / math.sqrt(2)
        update = self.feedforward({self.field: x})[self.field]
        return (x + update) / math.sqrt(2)


class EquivariantEdgeTransformer(GraphModuleMixin, torch.nn.Module):
    def __init__(self, irreps_in, field="edge_features", num_layers=1, num_heads=2, head_dim=16):
        super().__init__()
        if min(num_layers, num_heads, head_dim) < 1:
            raise ValueError("Attention dimensions and layer count must be positive")
        irreps = o3.Irreps(irreps_in[field])
        self._init_irreps(irreps_in=irreps_in, required_irreps_in=[field],
                          irreps_out={field: irreps})
        self.field = field
        self.layers = torch.nn.ModuleList([
            _TokenLayer(irreps, field, num_heads, head_dim) for _ in range(num_layers)])

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = data[self.field]
        for layer in self.layers:
            x = layer(x, data["edge_index"][0])
        data[self.field] = x
        return data
