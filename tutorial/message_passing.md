# Explicit Message-Passing Interactions

`geqtrain.nn.MessagePassingInteractionModule` is an alternative to the strictly
local `InteractionModule`; it does not replace or change that module's defaults.
`geqtrain.nn.EquivariantEdgeAttention` is also exported independently for use in
other graph stacks.

## Receptive Field

Every stage performs local directed-edge interactions, optional neighbor-token
attention, and edge-to-node reduction. Starting at stage two, each edge reads
the completed previous-stage node state at both endpoints. State updates are
synchronous: no node depends on the order in which its neighbors are processed.
Later stages combine their pooled node proposal with the previous state using
`(previous + proposal) / sqrt(2)`, then project the mixed state to invariant
node features for the next local interaction. No unused projection is created
after the final stage.

`num_message_passing_steps: 2` therefore permits two-hop dependencies.
At a five-Angstrom edge cutoff, information can travel up to ten Angstrom along
two edges; this does not mean that every atom within ten Angstrom is reachable.
The edge list and radial cutoff are supplied by the preceding graph/embedding
modules. This module does not construct or prune neighbor lists.

`local_layers_per_step` controls processing within each stage. Increasing this
depth alone does not add graph hops. A one-stage model remains strictly local,
even if it has multiple local layers or multiple token-attention layers.

## Attention and Equivariance

`attention_mode` accepts:

- `none`: local interactions and normalized edge-to-node sums only.
- `scalar`: invariant scalar queries and keys; complete equivariant irreps as values.
- `scalar_tensor`: scalar queries/keys plus contractions of non-scalar queries/keys;
  the same equivariant value path as `scalar`.

For query edge `(i,j)` and key edge `(i,k)`, each head computes an invariant
logit from dot products within matching `(angular degree, parity)` sectors.
Each sector contribution is divided by the square root of its projected
dimension; their sum is divided by the square root of the number of sectors.
Softmax is taken over neighbors `k` with the same source `i`. Each query edge
retains its own attended value, rather than immediately summing over queries.

Tensor query/key projections mix multiplicities, not magnetic components.
`tensor_channels` sets the query/key multiplicity per non-scalar input block and
head. Distinct parity sectors are never contracted with one another.
Scalar queries/keys use layer normalization over `0e` channels only. Tensor
queries/keys and values use a shared, rotation-invariant feature RMS, not
component-wise layer normalization. Whole irreps are multiplied by the same
attention weight within a head. Linear value/output projections and gated
feed-forward updates preserve O(3) equivariance.

At least two `0e` channels are required for attention. Hidden pseudoscalars
(`0o`) are rejected because ordinary scalar nonlinearities are not parity-aware.
No output tensor is split into direction and norm, and no unit-norm projection
is applied to output targets or predictions.

## Example Stack Entry

Place this after the normal node embeddings, radial basis, and spherical
harmonic edge embeddings. Independent readout heads can then consume
`node_features`.

```yaml
- _target_: geqtrain.nn.MessagePassingInteractionModule
  name: message_passing
  num_message_passing_steps: 2
  local_layers_per_step: [2, 1]
  latent_dim: 128
  eq_latent_multiplicity: 12
  attention_mode: scalar_tensor
  attention_layers: 1
  num_heads: 2
  head_dim: 16
  tensor_channels: 4
  avg_num_neighbors: 40.0  # use the training-set graph statistic
  out_field: node_features
  edge_out_field: edge_features
  interaction_kwargs:
    use_attention: false
    equivariant_hidden_irreps: "0e+1o+1e+2e+2o"
```

The scalar versus tensor-logit comparison changes only `attention_mode`.
Tensor logits add query/key parameters, so equal widths do not imply exactly
equal parameter counts. `interaction_kwargs` configures the wrapped local
module; stage count, local depth, fields, and widths belong on the wrapper.
The first stage uses `node_attrs` and optional `node_eq_attrs` by default;
both names can be configured. An internal scalar projection of `node_features`
is exposed as `_node_features_mp_scalars` in the output mapping; it is an
intermediate stage input, not a projection of the final output. Use distinct
output fields when stacking multiple wrappers.

For antisymmetric rank-two tensor targets, the axial `1e` sector must be
available in the hidden representation. The optional
`equivariant_hidden_irreps` setting makes it possible to populate this sector
through tensor products even when it is absent from geometric edge inputs.
Omitting this option retains the original local module's irrep inference.

## Chunking, Periodicity, and Export

Set `chunking: false` for multi-stage models. Existing center-only GEqTrain
chunks retain the requested centers' edges but omit some intermediate nodes'
environments. They are therefore not valid inputs for multi-hop models.
Eager `run_inference` rejects this combination instead of silently returning
different predictions. Supporting chunked multi-hop inference requires a halo
of sufficient graph depth and a loss/readout mask restricted to core centers;
that halo implementation is not included here. Do not center-chunk a serialized
model either, even if its export no longer exposes the eager guard attribute.

Periodic images remain distinct directed edges. Keep periodic shift vectors
consistent with atom wrapping when constructing geometric edge embeddings.

Tests cover rotation/reflection and translation behavior, two-hop influence,
absence of third-hop influence for a two-stage model, node/edge permutations,
periodic wrapping, disconnected-graph batching, attention gradients, empty
attention inputs, repeated calls, checkpoint loading, and TorchScript
scripting/freezing/save/reload for all attention modes.
