"""Combine two compatible supervised onset heads into one causal detector."""
import argparse
from pathlib import Path

import torch


def combine(primary, alternate):
    if 'optimizer' in primary or 'optimizer' in alternate:
        raise ValueError('Use supervised checkpoints without optimizer state')
    if any(primary[key] != alternate[key] for key in ('version', 'geometry')):
        raise ValueError('Different model version or sensor geometry')
    a, b = primary['model'], alternate['model']
    weight, bias = 'onset.motion.head.weight', 'onset.motion.head.bias'
    key = 'onset.motion.alternate_delta'
    if key in a or a.keys() != b.keys() or any(
            not torch.equal(a[k], b[k]) for k in a if k not in (weight, bias)):
        raise ValueError('Only the two motion output layers may differ')
    delta = torch.cat((b[weight] - a[weight], (b[bias] - a[bias])[:, None]), 1)
    if not torch.isfinite(delta).all():
        raise ValueError('Invalid motion parameters')
    return dict(primary, model={**a, key: delta})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('primary', 'alternate', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    state = combine(*(torch.load(path, weights_only=True, map_location='cpu')
                      for path in (args.primary, args.alternate)))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('xb') as stream:
        torch.save(state, stream)
