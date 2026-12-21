"""Check an exported paper model against cached physical-unit reference predictions."""
import argparse
import json
from pathlib import Path

import torch
import yaml

from run import Config, DataLoader, graph_dataset, input_dict, model_from_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--member', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = Path(__file__).parent / 'configs'
    config = yaml.safe_load((base / 'models' / (args.member + '.yaml')).read_text())
    scaling = json.loads((base / 'scaling.json').read_text())
    graphs = torch.load(args.data / 'valid.pth', weights_only=False)[:4]
    batch = next(iter(DataLoader(graph_dataset(graphs, scaling, config['r_max']), batch_size=4)))
    model, _ = model_from_config(Config(config), initialize=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    model.to(args.device).eval()
    batch = batch.to(args.device)
    with torch.inference_mode():
        predicted = model(input_dict(batch))
    expected = torch.load(args.reference, weights_only=True)
    z = batch['node_types'].flatten()
    errors = {}
    for field in ['cs_iso', 'cs_l2']:
        scale = torch.tensor(scaling[field]['scale'], device=args.device)[z]
        mean = torch.tensor(scaling[field]['mean'], device=args.device)[z]
        physical = (predicted[field] * scale + mean).cpu().double()
        ref = expected[field][:len(physical)]
        torch.testing.assert_close(physical, ref, atol=2e-4, rtol=2e-6)
        errors[field] = float((physical - ref).abs().max())
    args.output.write_text(json.dumps({'member': args.member, 'structures': 4,
                                      'physical_prediction_max_abs_error_ppm': errors,
                                      'state_dict_loading': 'strict', 'status': 'passed'}, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
