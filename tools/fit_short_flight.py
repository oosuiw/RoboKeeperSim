"""Supervise the optional direction correction for very early ball returns.

Supply a warm checkpoint with an existing direction head and a text manifest
with one training capture per line. The final zone, point count and acquisition
times are training labels/weights only. Keep all validation shots separate.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rl.early_direction import EarlyDirection
from rl.p2 import Trainer, VERSION
from tools.fit_early_zones import shot_keys


@torch.no_grad()
def examples(net, paths):
    frames, targets, times, counts = [], [], [], []
    for path in paths:
        rows = torch.load(path, map_location="cpu", weights_only=True)
        first = next((i for i, r in enumerate(rows) if r['moving_count']), None)
        if first is None or not rows[first].get('acquired') or not 0 <= rows[first]['target'] < 12:
            raise ValueError(f'Missing movement or crossing label in {path}')
        first_row = rows[first]
        targets.append(first_row['target'])
        times.append(min(first_row['acquired']))
        counts.append(first_row['moving_count'])
        frames.extend(rows[max(0, i)]['points'] for i in range(first - 8, first + 1))
    points = torch.cat(frames)
    index = torch.arange(len(frames)).repeat_interleave(torch.tensor(list(map(len, frames))))
    pooled, _ = net.pool(points, index, len(frames))
    context = EarlyDirection.pool(points, index, len(frames))
    history = torch.cat((pooled[:, 64:], context), 1).reshape(len(paths), 9, -1)
    features = EarlyDirection.features(history)
    return features, torch.tensor(targets), torch.tensor(times), torch.tensor(counts)


def fit(data, context_only, epochs, seed):
    x, y, dt, n = data
    torch.manual_seed(seed)
    early = EarlyDirection(3)
    both = torch.cat([x, early.reflect(x)])
    early.center.copy_(both.mean(0))
    early.scale.copy_(both.std(0).clamp_min(.0003))
    inputs = torch.stack([x, early.reflect(x)], 1)
    inputs = ((inputs - early.center) / early.scale).clamp(-4, 4)
    if context_only:
        inputs[..., -16:] = 0
        with torch.no_grad():
            for model in early.models:
                model[0].weight[:, -16:] = 0
    opt = torch.optim.AdamW(early.parameters(), lr=.005, weight_decay=.05)
    weight = torch.where(n < 3, .2, 1.) * torch.where(dt <= 10, 1.8, 1.)
    target = (y.float() - 5.5) / 5.5
    for _ in range(epochs):
        opt.zero_grad()
        masked = inputs * F.dropout(torch.ones_like(inputs[:, :1]), .2, True)
        outputs = torch.stack([m(masked).squeeze(-1) for m in early.models])
        v = .5 * (outputs[:, :, 0] - outputs[:, :, 1])
        ce = F.binary_cross_entropy_with_logits(v * 2, (y >= 6).float().expand_as(v), reduction='none')
        loss = ((ce + .9 * (v.tanh() - target).square()) * weight).mean()
        loss.backward()
        opt.step()
    return early


@torch.no_grad()
def combine(context, joint):
    # Scale the output layers once so inference needs only a single ensemble.
    early = EarlyDirection(6)
    early.center.copy_(joint.center)
    early.scale.copy_(joint.scale)
    for i, (head, weight) in enumerate(((context, .67), (joint, .33))):
        for k, model in enumerate(head.models):
            dest = early.models[3*i + k]
            dest.load_state_dict(model.state_dict())
            dest[-1].weight.mul_(2 * weight)
            dest[-1].bias.mul_(2 * weight)
    early.strength.fill_(.75)
    early.extent.fill_(.26)
    early.gain.fill_(2.5)
    return early


def run(source, output, paths, seed=129):
    if not paths or output.exists() or len(shot_keys(paths)) != len(paths):
        raise ValueError("Need distinct seed/index pairs and a new output checkpoint")
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if len(set(hashes)) != len(paths):
        raise ValueError("Repeated training capture")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if (state['version'] != VERSION or 'optimizer' in state
            or 'direction.model.0.weight' not in state['model']
            or any(k.startswith('direction.early.') for k in state['model'])):
        raise ValueError("Need a warm direction model without a short-flight correction")
    with tempfile.TemporaryDirectory() as directory:
        trainer = Trainer(directory, evaluate=True, checkpoint=source, write_log=False)
        try:
            chunks = [examples(trainer.net, paths[i:i+48]) for i in range(0, len(paths), 48)]
        finally:
            trainer.close()
    data = [torch.cat(x) for x in zip(*chunks)]
    head = combine(fit(data, True, 25, seed), fit(data, False, 55, seed))
    state['model'].update({'direction.early.' + k: v for k, v in head.state_dict().items()})
    state['first10_supervision'] = dict(seed=seed, train=len(paths),
        source_sha=hashlib.sha256(source.read_bytes()).hexdigest(),
        train_sha=hashlib.sha256(''.join(hashes).encode()).hexdigest())
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    args.output = output_path(args.output, 'fit_short_flight', 'warm.pt', group='experiments/학습')
    torch.set_num_threads(1)
    run(args.source, args.output, [Path(p) for p in args.manifest.read_text().splitlines() if p])
