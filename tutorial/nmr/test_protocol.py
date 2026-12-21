"""Scientific checks for the standalone NMR shielding protocol."""

import copy
import math
from pathlib import Path
import sys

import torch
from e3nn import o3
from e3nn.io import CartesianTensor

sys.path.insert(0, str(Path(__file__).parent))
from run import FIELDS, fit_scaling, graph_dataset, input_dict, model_config
from geqtrain.data.dataloader import DataLoader
from geqtrain.model import model_from_config
from geqtrain.utils import Config
from geqtrain.nn import EquivariantEdgeTransformer


def toy_graph():
    return {
        "pos": torch.tensor([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [10., 0., 0.]]),
        "cell": torch.eye(3) * 30,
        "node_types": torch.tensor([[1], [6], [7], [8]]),
        "edge_index": torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
        "edge_cell_shift": torch.zeros(4, 3),
        "center_atoms_mask": torch.ones(4, 1, dtype=torch.bool),
        "cs_iso": torch.tensor([[2.], [4.], [6.], [8.]]),
        "cs_l1": torch.ones(4, 3),
        "cs_l2": torch.ones(4, 5),
    }


def test_scaling_preserves_rotation_and_inversion():
    torch.set_num_threads(1)
    graph = toy_graph()
    stats = fit_scaling([graph])
    transformed = graph_dataset([graph], stats, 1.5)[0]
    for matrix in [o3.rand_matrix(), -torch.eye(3)]:
        rotated = copy.deepcopy(graph)
        for field in ["cs_l1", "cs_l2"]:
            representation = o3.Irreps(FIELDS[field][1]).D_from_matrix(matrix)
            rotated[field] = graph[field] @ representation.T
        rotated_scaled = graph_dataset([rotated], stats, 1.5)[0]
        for field in ["cs_l1", "cs_l2"]:
            representation = o3.Irreps(FIELDS[field][1]).D_from_matrix(matrix)
            torch.testing.assert_close(rotated_scaled[field], transformed[field] @ representation.T)


def test_cartesian_metrics_have_the_correct_denominator():
    torch.set_num_threads(1)
    torch.manual_seed(8)
    coefficients = torch.randn(100, 9, dtype=torch.float64)
    converter = CartesianTensor("ij")
    cartesian = converter.to_cartesian(coefficients)
    symmetric = (cartesian + cartesian.transpose(-1, -2)) / 2
    antisymmetric = (cartesian - cartesian.transpose(-1, -2)) / 2
    expected_sym_mse = (coefficients[:, 0].square().mean() +
                        coefficients[:, 4:].square().sum(1).mean()) / 9
    expected_anti_mse = coefficients[:, 1:4].square().sum(1).mean() / 9
    torch.testing.assert_close(symmetric.square().mean(), expected_sym_mse)
    torch.testing.assert_close(antisymmetric.square().mean(), expected_anti_mse)
    offdiag = ~torch.eye(3, dtype=torch.bool)
    torch.testing.assert_close(antisymmetric[:, offdiag].square().mean(), expected_anti_mse * 1.5)


def test_context_extends_receptive_field_and_inputs_exclude_targets():
    torch.set_num_threads(1)
    graph = toy_graph()
    stats = fit_scaling([graph])
    graph2 = copy.deepcopy(graph)
    graph2["pos"][2, 0] += 0.2
    batches = [next(iter(DataLoader(graph_dataset([g], stats, 1.5), batch_size=1)))
               for g in [graph, graph2]]
    for batch in batches:
        assert not set(input_dict(batch)).intersection(FIELDS)
    changes = {}
    for context in [False, True]:
        torch.manual_seed(123)
        settings = {"fields": ["cs_iso"], "width": 16, "eq_width": 2,
                    "cutoff": 1.5, "context": context}
        model, _ = model_from_config(Config(model_config(settings, 1.0)), initialize=False)
        model.eval()
        with torch.no_grad():
            outputs = [model(input_dict(batch))["cs_iso"][0] for batch in batches]
        changes[context] = float((outputs[0] - outputs[1]).abs().max())
    assert changes[False] < 1e-6
    assert changes[True] > 1e-6


def test_token_attention_equivariance_permutation_and_gradients():
    torch.set_num_threads(1)
    torch.manual_seed(24)
    irreps = o3.Irreps("8x0e+2x1o+2x1e+2x2e")
    model = EquivariantEdgeTransformer({"edge_features": irreps}, num_layers=2).double()
    features = torch.randn(7, irreps.dim, dtype=torch.float64, requires_grad=True)
    centers = torch.tensor([0, 2, 0, 2, 0, 3, 0])
    edges = torch.stack([centers, torch.zeros_like(centers)])

    def call(x, e=edges):
        return model({"edge_features": x, "edge_index": e})["edge_features"]

    expected = call(features)
    for matrix in [o3.rand_matrix(dtype=torch.float64), -torch.eye(3, dtype=torch.float64)]:
        representation = irreps.D_from_matrix(matrix)
        torch.testing.assert_close(call(features @ representation.T), expected @ representation.T,
                                   atol=2e-6, rtol=2e-6)
    permutation = torch.randperm(len(features))
    torch.testing.assert_close(call(features[permutation], edges[:, permutation]), expected[permutation])
    expected.square().mean().backward()
    assert torch.isfinite(features.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.layers[0].query_key.weight.grad.norm() > 0


def test_refinement_configuration_wiring():
    cfg = model_config({"fields": ["cs_iso", "cs_l2"], "context": True,
                        "context_layers": 2, "edge_transformer_layers": 1,
                        "species_readout": True, "radial_basis": 24}, 10)
    layers = cfg["model"]["stack"]
    assert next(x for x in layers if x["name"] == "context")["num_layers"] == 2
    assert sum(x["_target_"].endswith("EquivariantEdgeTransformer") for x in layers) == 2
    assert all(x["conditioning_fields"] == ["node_input_attrs"]
               for x in layers if x["name"].startswith("head_"))
