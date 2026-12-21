"""O(3)-equivariant attention between directed edges with a common source."""

import math
from typing import Dict

import torch
from e3nn import o3

from ._graph_mixin import GraphModuleMixin
from .readout import ReadoutModule


class _TensorQueryKey(torch.nn.Module):
    def __init__(self, start, stop, multiplicity, dimension, heads, channels):
        super().__init__()
        self.start, self.stop = start, stop
        self.multiplicity, self.dimension = multiplicity, dimension
        self.heads, self.channels = heads, channels
        self.query = torch.nn.Linear(multiplicity, heads * channels, bias=False)
        self.key = torch.nn.Linear(multiplicity, heads * channels, bias=False)

    def forward(self, features):
        block = features[:, self.start:self.stop].reshape(-1, self.multiplicity, self.dimension)
        block = block.transpose(1, 2)
        query = self.query(block).reshape(-1, self.dimension, self.heads, self.channels)
        key = self.key(block).reshape(-1, self.dimension, self.heads, self.channels)
        scale = (self.channels * self.dimension) ** -0.25
        query = query.permute(0, 2, 3, 1).flatten(2) * scale
        key = key.permute(0, 2, 3, 1).flatten(2) * scale
        return query, key


class _EdgeAttentionLayer(torch.nn.Module):
    def __init__(self, irreps, field, heads, head_dim, tensor_channels, attention_mode):
        super().__init__()
        self.field, self.heads, self.dim = field, heads, irreps.dim
        self.head_dim = head_dim
        scalar_indices = []
        tensor_blocks = []
        for (mul, ir), section in zip(irreps, irreps.slices()):
            if ir == o3.Irrep("0e"):
                scalar_indices.extend(range(section.start, section.stop))
            elif ir.l > 0 and attention_mode == "scalar_tensor":
                tensor_blocks.append(_TensorQueryKey(
                    section.start, section.stop, mul, ir.dim, heads, tensor_channels))
        if len(scalar_indices) < 2:
            raise ValueError("Edge attention requires at least two 0e channels")
        self.register_buffer("scalar_indices", torch.tensor(scalar_indices))
        self.tensor_blocks = torch.nn.ModuleList(tensor_blocks)
        self.scalar_norm = torch.nn.LayerNorm(len(scalar_indices))
        self.query_key = torch.nn.Linear(len(scalar_indices), 2 * heads * head_dim, bias=False)
        self.values = o3.Linear(irreps, irreps * heads)
        self.output = o3.Linear(irreps * heads, irreps)
        self.feedforward = ReadoutModule(
            irreps_in={field: irreps}, field=field, out_field=field,
            out_irreps=irreps, strict_irreps=False,
            readout_latent_kwargs={"mlp_latent_dimensions": [2 * len(scalar_indices)],
                                   "mlp_nonlinearity": "silu"})

    def _pad(self, tensor: torch.Tensor, flat: torch.Tensor, order: torch.Tensor,
             groups: int, width: int) -> torch.Tensor:
        padded = tensor.new_zeros((groups * width, self.heads, tensor.shape[-1]))
        padded[flat] = tensor[order]
        return padded.reshape(groups, width, self.heads, -1).transpose(1, 2)

    def forward(self, features: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        if features.shape[0] == 0:
            return features
        _, inverse, counts = torch.unique(centers, sorted=True, return_inverse=True, return_counts=True)
        order = torch.argsort(inverse, stable=True)
        offsets = counts.cumsum(0) - counts
        slots = torch.arange(len(features), device=features.device) - torch.repeat_interleave(offsets, counts)
        width = int(counts.max())
        flat = inverse[order] * width + slots
        normalized = features * features.square().mean(-1, keepdim=True).clamp_min(1e-8).rsqrt()
        query, key = self.query_key(self.scalar_norm(features[:, self.scalar_indices])).chunk(2, -1)
        queries = [query.reshape(-1, self.heads, self.head_dim) * self.head_dim ** -0.25]
        keys = [key.reshape(-1, self.heads, self.head_dim) * self.head_dim ** -0.25]
        for block in self.tensor_blocks:
            q, k = block(normalized)
            queries.append(q)
            keys.append(k)
        # Each same-parity irrep contraction is invariant; never mix its m components arbitrarily.
        sector_scale = len(queries) ** -0.25
        query = torch.cat(queries, -1) * sector_scale
        key = torch.cat(keys, -1) * sector_scale
        values = self.values(normalized).reshape(-1, self.heads, self.dim)

        valid = torch.arange(width, device=features.device)[None, :] < counts[:, None]
        attended = torch.nn.functional.scaled_dot_product_attention(
            self._pad(query, flat, order, len(counts), width),
            self._pad(key, flat, order, len(counts), width),
            self._pad(values, flat, order, len(counts), width), attn_mask=valid[:, None, None, :],
            dropout_p=0.0, scale=1.0)
        attended = attended.transpose(1, 2).reshape(len(counts) * width, -1)[flat]
        restored = torch.empty_like(attended)
        restored[order] = attended
        features = (features + self.output(restored)) / math.sqrt(2)
        update = self.feedforward({self.field: features})[self.field]
        return (features + update) / math.sqrt(2)


class EquivariantEdgeAttention(GraphModuleMixin, torch.nn.Module):
    """Update each neighbor token, with scalar or scalar-plus-tensor logits.

    Complete irreps are transported as values in both modes. Tensor logits
    contract matching angular degree AND parity, preserving O(3), not just SO(3).
    This local operation alone does not expand the spatial receptive field.
    """

    def __init__(self, irreps_in, field="edge_features", num_layers=1, num_heads=2,
                 head_dim=16, tensor_channels=4, attention_mode="scalar"):
        super().__init__()
        if attention_mode not in ("scalar", "scalar_tensor"):
            raise ValueError("attention_mode must be scalar or scalar_tensor")
        if min(num_layers, num_heads, head_dim, tensor_channels) < 1:
            raise ValueError("Attention dimensions and layer count must be positive")
        irreps = o3.Irreps(irreps_in[field])
        if any(ir == o3.Irrep("0o") for _, ir in irreps):
            raise ValueError("The scalar feed-forward path does not support pseudoscalars")
        self._init_irreps(irreps_in=irreps_in, required_irreps_in=[field],
                          irreps_out={field: irreps})
        self.field = field
        self.layers = torch.nn.ModuleList([
            _EdgeAttentionLayer(irreps, field, num_heads, head_dim, tensor_channels, attention_mode)
            for _ in range(num_layers)])

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        features = data[self.field]
        for layer in self.layers:
            features = layer(features, data["edge_index"][0])
        data[self.field] = features
        return data
