"""Compose local interactions into explicitly multi-hop message passing."""

import math
from typing import Dict

import torch

from ._graph_mixin import GraphModuleMixin
from ._edgewise import EdgewiseReduce
from .edge_transformer import EquivariantEdgeAttention
from .interaction import InteractionModule
from .readout import ReadoutModule


class _MessagePassingStage(torch.nn.Module):
    def __init__(self, interaction, attention, pool, projection, state_field,
                 scalar_field, residual):
        super().__init__()
        self.interaction, self.attention = interaction, attention
        self.pool, self.projection = pool, projection
        self.state_field, self.scalar_field = state_field, scalar_field
        self.residual = residual

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        previous = data[self.state_field] if self.residual else None
        data = self.interaction(data)
        if self.attention is not None:
            data = self.attention(data)
        data = self.pool(data)
        if previous is not None:
            data[self.state_field] = (data[self.state_field] + previous) / math.sqrt(2)
        if self.projection is not None:
            data = self.projection(data)
        return data


class MessagePassingInteractionModule(GraphModuleMixin, torch.nn.Module):
    """Local edge processing followed by synchronous neighbor-environment exchange.

    A stage pools its edges to nodes. The next stage reads the completed node
    state at BOTH ends of each edge. Thus S stages have at most an S-hop
    receptive field; local_layers_per_step does not change this hop count.

    Requires full neighbor environments for intermediate nodes. Inference chunks
    must include an S-hop halo, not merely the requested output centers' edges.
    """

    def __init__(self, irreps_in, num_message_passing_steps=2,
                 local_layers_per_step=2, latent_dim=128, eq_latent_multiplicity=12,
                 attention_mode="scalar", attention_layers=1, num_heads=2,
                 head_dim=16, tensor_channels=4, avg_num_neighbors=10.0,
                 node_invariant_field="node_attrs", node_equivariant_field="node_eq_attrs",
                 out_field="node_features", edge_out_field="edge_features",
                 interaction_kwargs=None):
        super().__init__()
        if num_message_passing_steps < 1 or avg_num_neighbors <= 0:
            raise ValueError("Positive message-passing steps and avg_num_neighbors are required")
        if attention_mode not in ("none", "scalar", "scalar_tensor"):
            raise ValueError("attention_mode must be none, scalar, or scalar_tensor")
        if out_field == edge_out_field:
            raise ValueError("Node and edge output fields must differ")
        depths = ([local_layers_per_step] * num_message_passing_steps
                  if isinstance(local_layers_per_step, int) else list(local_layers_per_step))
        if len(depths) != num_message_passing_steps or any(n < 1 for n in depths):
            raise ValueError("Provide a positive local depth for every message-passing stage")
        scalar_field = f"_{out_field}_mp_scalars"
        if out_field in (node_invariant_field, scalar_field):
            raise ValueError("Output field must not overwrite input scalar attributes")
        current = dict(irreps_in)
        stages = []
        kwargs = dict(interaction_kwargs or {})
        reserved = {"irreps_in", "num_layers", "latent_dim", "eq_latent_multiplicity",
                    "node_invariant_field", "node_equivariant_field", "out_field"}
        if reserved.intersection(kwargs):
            raise ValueError(f"Set stage options on the wrapper, not interaction_kwargs: {reserved.intersection(kwargs)}")
        for index, depth in enumerate(depths):
            interaction = InteractionModule(
                irreps_in=current, num_layers=depth, latent_dim=latent_dim,
                eq_latent_multiplicity=eq_latent_multiplicity,
                node_invariant_field=node_invariant_field if index == 0 else scalar_field,
                node_equivariant_field=node_equivariant_field if index == 0 else out_field,
                out_field=edge_out_field, **kwargs)
            current = interaction.irreps_out
            attention = None
            if attention_mode != "none":
                attention = EquivariantEdgeAttention(
                    irreps_in=current, field=edge_out_field, num_layers=attention_layers,
                    num_heads=num_heads, head_dim=head_dim, tensor_channels=tensor_channels,
                    attention_mode=attention_mode)
                current = attention.irreps_out
            pool = EdgewiseReduce(irreps_in=current, field=edge_out_field,
                                  out_field=out_field, avg_num_neighbors=avg_num_neighbors)
            current = pool.irreps_out
            if index and current[out_field] != previous_irreps:
                raise ValueError("All stages must produce identical state irreps for residual updates")
            previous_irreps = current[out_field]
            projection = None
            if index + 1 < num_message_passing_steps:
                projection = ReadoutModule(
                    irreps_in=current, field=out_field, out_field=scalar_field,
                    out_irreps=f"{latent_dim}x0e", strict_irreps=False,
                    readout_latent_kwargs={"mlp_latent_dimensions": []})
                current = projection.irreps_out
            stages.append(_MessagePassingStage(interaction, attention, pool, projection,
                                               out_field, scalar_field, index > 0))
        self.stages = torch.nn.ModuleList(stages)
        self.num_message_passing_steps = num_message_passing_steps
        self.requires_full_graph = num_message_passing_steps > 1
        self.out_field = out_field
        self._init_irreps(irreps_in=irreps_in, irreps_out=current)

    def forward(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Do not mutate the caller's field mapping or recycle an old final state.
        data = dict(data)
        for stage in self.stages:
            data = stage(data)
        return data
