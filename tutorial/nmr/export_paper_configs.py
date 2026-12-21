"""Export portable paper settings and provenance from a frozen reporting snapshot."""
import argparse
import json
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'configs')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'models').mkdir()
    plan = json.loads((args.snapshot / 'plan.json').read_text())
    names = plan['committees']['four_member_committee']
    provenance = {'members': {}, 'single_model': 'token_no_warmup',
                  'framework_base_revision': '5d642c47873959f0350d2c0a9c62cd4f423196b7',
                  'framework_additions': ['InteractionModule.equivariant_hidden_irreps',
                                          'EquivariantEdgeTransformer'],
                  'fields': ['cs_iso', 'cs_l2'], 'weights': [0.25] * 4,
                  'note': 'Experiment settings are inputs to run.py train, not geqtrain-train. Resolved model stacks are for model_from_config/checkpoint inference.'}
    prefix = Path('tutorial/nmr')
    common_scaling = None
    for name in names:
        source = args.snapshot / 'models' / name
        settings = yaml.safe_load((source / 'experiment.yaml').read_text())
        settings.update(data=str(prefix / 'cache'), output=str(prefix / 'runs' / name))
        (args.output / (name + '.yaml')).write_text(yaml.safe_dump(settings, sort_keys=False))
        model = yaml.safe_load((source / 'config.yaml').read_text())
        model.update(experiment=settings, chunking=False)
        for layer in model['model']['stack']:
            if layer['_target_'].endswith('.EquivariantEdgeTransformer'):
                layer['_target_'] = 'geqtrain.nn.EquivariantEdgeTransformer'
        (args.output / 'models' / (name + '.yaml')).write_text(yaml.safe_dump(model, sort_keys=False))
        scaling = json.loads((source / 'scaling.json').read_text())
        if common_scaling is not None and scaling != common_scaling:
            raise ValueError('Members have different train-fitted scales')
        common_scaling = scaling
        provenance['members'][name] = {k: v for k, v in plan['checkpoints'][name].items()
                                       if k != 'training_directory'}
    (args.output / 'scaling.json').write_text(json.dumps(common_scaling, indent=2) + '\n')
    (args.output / 'paper_manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    results = json.loads((args.snapshot / 'results.json').read_text())
    selected = {split: {name: values[name] for name in names + ['four_member_committee']}
                for split, values in results.items()}
    (args.output / 'paper_results.json').write_text(json.dumps(selected, indent=2) + '\n')


if __name__ == '__main__':
    main()
