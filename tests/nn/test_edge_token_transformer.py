"""Deployment contracts for the exact transformer used by the paper models."""
import copy

import torch

from geqtrain.nn import EquivariantEdgeTransformer


def test_script_save_reload_and_empty_edges(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(4)
    module = EquivariantEdgeTransformer({'edge_features': '8x0e+2x1o+2x2e'}, head_dim=4).eval()
    data = {'edge_features': torch.randn(5, 24),
            'edge_index': torch.tensor([[0, 0, 1, 1, 1], [1, 2, 0, 2, 3]])}
    expected = module(copy.deepcopy(data))['edge_features']
    scripted = torch.jit.script(module)
    path = tmp_path / 'token.pth'
    torch.jit.save(scripted, str(path))
    restored = torch.jit.load(str(path))
    torch.testing.assert_close(restored(copy.deepcopy(data))['edge_features'], expected)
    empty = {'edge_features': torch.empty(0, 24), 'edge_index': torch.empty(2, 0, dtype=torch.long)}
    assert restored(empty)['edge_features'].shape == (0, 24)
