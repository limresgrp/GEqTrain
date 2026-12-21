"""Numerical contracts for explicitly multi-hop equivariant interactions."""

import copy

import pytest
import torch
from e3nn import o3

from geqtrain.nn import EquivariantEdgeAttention, MessagePassingInteractionModule


SH = o3.Irreps("1x0e+1x1o+1x2e")
INPUT = {"node_attrs": "8x0e", "radial_emb": "4x0e", "spharms_emb": SH}


def geometry(data):
    src, dst = data["edge_index"]
    delta = data["pos"][dst] - data["pos"][src] + data["edge_cell_shift"] @ data["cell"]
    radius = delta.norm(dim=-1, keepdim=True)
    data["radial_emb"] = torch.cat([radius, radius.square(), radius.exp().reciprocal(),
                                            torch.ones_like(radius)], -1)
    data["spharms_emb"] = o3.spherical_harmonics(SH, delta, normalize=True,
                                                         normalization="component")
    return data


def graph():
    torch.set_num_threads(1)
    torch.manual_seed(3)
    return geometry({"pos": torch.tensor([[0., 0., 0.], [1., .1, 0.], [2., .2, .2], [3., .4, .1]]),
                     "node_attrs": torch.randn(4, 8),
                     "edge_index": torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]]),
                     "cell": torch.eye(3) * 10,
                     "edge_cell_shift": torch.zeros(6, 3)})


def module(steps=2, mode="scalar_tensor"):
    torch.manual_seed(9)
    return MessagePassingInteractionModule(
        INPUT, num_message_passing_steps=steps, local_layers_per_step=2,
        latent_dim=8, eq_latent_multiplicity=2, avg_num_neighbors=2,
        attention_mode=mode, head_dim=4, tensor_channels=2,
        interaction_kwargs={"equivariant_hidden_irreps": "0e+1o+1e+2e+2o"})


@pytest.mark.parametrize("mode", ["none", "scalar", "scalar_tensor"])
def test_message_passing_rotation_inversion_and_translation(mode):
    data = graph()
    model = module(mode=mode).eval()
    expected = model(copy.deepcopy(data))["node_features"]
    irreps = model.irreps_out["node_features"]
    for matrix in [o3.rand_matrix(), -torch.eye(3)]:
        moved = copy.deepcopy(data)
        moved["pos"] = moved["pos"] @ matrix.T + torch.tensor([3., -1., 2.])
        moved["cell"] = moved["cell"] @ matrix.T
        actual = model(geometry(moved))["node_features"]
        torch.testing.assert_close(actual, expected @ irreps.D_from_matrix(matrix).T,
                                   atol=2e-4, rtol=2e-4)


def test_explicit_hops_not_local_depth_determine_receptive_field():
    data = graph()
    moved = copy.deepcopy(data)
    moved["pos"][2] += torch.tensor([.1, .2, -.1])
    geometry(moved)
    for steps in [1, 2]:
        model = module(steps=steps).eval()
        original = model(copy.deepcopy(data))["node_features"][0]
        changed = model(copy.deepcopy(moved))["node_features"][0]
        if steps == 1:
            torch.testing.assert_close(original, changed, atol=1e-7, rtol=0)
        else:
            assert (original - changed).abs().max() > 1e-6
    # A node three hops away must not affect a two-stage output.
    far = copy.deepcopy(data)
    far["node_attrs"][3] += 2
    model = module(steps=2).eval()
    torch.testing.assert_close(model(data)["node_features"][0], model(far)["node_features"][0])


def test_node_and_edge_permutations_periodic_images_and_batches():
    data = geometry({key: value.double() if value.is_floating_point() else value
                     for key, value in graph().items()})
    model = module().double().eval()
    original = model(copy.deepcopy(data))["node_features"]
    permutation = torch.tensor([2, 0, 3, 1])
    inverse = torch.argsort(permutation)
    shuffled = copy.deepcopy(data)
    for field in ["pos", "node_attrs"]:
        shuffled[field] = shuffled[field][permutation]
    edge_order = torch.tensor([5, 2, 3, 0, 4, 1])
    shuffled["edge_index"] = inverse[shuffled["edge_index"][:, edge_order]]
    shuffled["edge_cell_shift"] = shuffled["edge_cell_shift"][edge_order]
    torch.testing.assert_close(model(geometry(shuffled))["node_features"], original[permutation],
                               atol=2e-5, rtol=2e-5)
    wrapped = copy.deepcopy(data)
    wrapped["pos"][1] += wrapped["cell"][0]
    wrapped["edge_cell_shift"][:, 0] += (data["edge_index"][0] == 1).float()
    wrapped["edge_cell_shift"][:, 0] -= (data["edge_index"][1] == 1).float()
    torch.testing.assert_close(model(geometry(wrapped))["node_features"], original,
                               atol=3e-5, rtol=3e-5)
    batch = copy.deepcopy(data)
    for field in ["pos", "node_attrs"]:
        batch[field] = torch.cat([data[field], data[field]])
    for field in ["radial_emb", "spharms_emb", "edge_cell_shift"]:
        batch[field] = torch.cat([data[field], data[field]])
    batch["edge_index"] = torch.cat([data["edge_index"], data["edge_index"] + 4], 1)
    torch.testing.assert_close(model(batch)["node_features"], torch.cat([original, original]),
                               atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("mode", ["scalar", "scalar_tensor"])
def test_attention_tensor_values_and_logits_have_gradients(mode):
    torch.set_num_threads(1)
    torch.manual_seed(10)
    irreps = o3.Irreps("8x0e+2x1o+2x1e+2x2e")
    model = EquivariantEdgeAttention({"edge_features": irreps}, attention_mode=mode).double()
    x = torch.randn(7, irreps.dim, dtype=torch.float64, requires_grad=True)
    edges = torch.tensor([[0, 2, 0, 2, 0, 3, 0], [1, 1, 2, 0, 3, 2, 1]])
    out = model({"edge_features": x, "edge_index": edges})["edge_features"]
    out.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        if ".tensor_blocks." in name:
            assert parameter.grad.norm() > 0, name
    assert bool(model.layers[0].tensor_blocks) == (mode == "scalar_tensor")
    empty = model({"edge_features": x[:0], "edge_index": edges[:, :0]})["edge_features"]
    assert empty.shape == (0, irreps.dim)


def test_repeated_calls_and_state_dict_reload(tmp_path):
    data = graph()
    model = module().eval()
    expected = model(data)["node_features"]
    assert "node_features" not in data
    torch.testing.assert_close(model(data)["node_features"], expected)
    path = tmp_path / "weights.pth"
    torch.save(model.state_dict(), path)
    other = module().eval()
    other.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(other(data)["node_features"], expected)


def test_center_only_chunking_is_rejected():
    from geqtrain.train.components.inference import run_inference

    model = module()
    with pytest.raises(ValueError, match="multi-hop"):
        run_inference(model, None, torch.device("cpu"), {"chunking": True})


@pytest.mark.parametrize("mode", ["none", "scalar", "scalar_tensor"])
def test_message_passing_deployment(mode, tmp_path):
    from tests.utils.deployability import assert_module_deployable

    torch.set_num_threads(1)
    assert_module_deployable(module(mode=mode), (graph(),), tmp_path=tmp_path,
                             atol=3e-5, rtol=3e-5)
