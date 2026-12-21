#!/usr/bin/env python3
"""Fit only the causal zone direction head. Never load evaluation shots here."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rl.direction import DirectionHead
from rl.p2 import Trainer, VERSION
from tools.fit_early_zones import batch, metrics, mirror, prepare, rank, shot_keys, zone_costs


@torch.no_grad()
def encode(net, head, episodes):
    """Precompute frozen causal inputs. Labels select training rows only."""
    examples, moments = [], []
    for rows in episodes:
        examples.append(prepare(net, rows))
        pts = [r['points'] for r in rows]
        points = torch.cat(pts)
        index = torch.arange(len(rows)).repeat_interleave(torch.tensor(list(map(len, pts))))
        logits = net.ball(net.encoder(points)).flatten()
        moments.append(head.pool(points, logits, index, len(rows)))
    x, dt, valid, y, steps, _ = batch(examples)
    base = net(x, interval=dt)[0][valid][:, 1:].log_softmax(1)
    features, _ = head.features(pad_sequence(moments, batch_first=True))
    return features[valid], base, y, steps


def fit(head, train, dev, epochs, lr, partial_credit):
    x, base, y, steps = train
    inputs, prior, truth, age = dev
    weights = 1. + 3. * (steps == 0) + (steps == 1)

    @torch.no_grad()
    def score(logits):
        loss = zone_costs(logits, truth, age, partial_credit)
        return dict(loss=float(loss.mean()), **metrics(logits.argmax(-1), truth, age))

    baseline = score(prior)
    best, selected, saved = None, 0, None
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        # Learn the new signal independently, then evaluate the fused logits.
        costs = zone_costs(head(x, torch.zeros_like(base)), y, steps, partial_credit)
        loss = (costs * weights).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if epoch % 10 == 0 or epoch == epochs:
            with torch.no_grad():
                current = score(head(inputs, prior))
            if best is None or rank(current) > rank(best):
                best, selected = current, epoch
                saved = copy.deepcopy(head.state_dict())
    head.load_state_dict(saved)
    return dict(baseline=baseline, selected=best, epoch=selected)


def run(source, out, train, dev, epochs=240, lr=.01, partial_credit=False, seed=0):
    if not train or not dev or epochs < 1 or lr <= 0:
        raise ValueError('Need training and development shots, positive epochs and learning rate')
    if out.resolve() in {p.resolve() for p in [source, *train, *dev]}:
        raise ValueError('Use a separate output checkpoint')
    overlap = shot_keys(train) & shot_keys(dev)
    if overlap:
        raise ValueError(f'Duplicate training/development seed and index: {min(overlap)}')
    raw = torch.load(source, weights_only=True, map_location='cpu')
    if raw['version'] != VERSION or 'optimizer' in raw or any(
            k.startswith('direction.') for k in raw['model']):
        raise ValueError('Provide a current warm start without optimizer or direction head')
    with tempfile.TemporaryDirectory() as directory:
        trainer = Trainer(directory, evaluate=True, checkpoint=source, write_log=False)
        net = trainer.net
        trainer.close()
    seen = set()

    def read(paths, augment=False):
        for path in paths:
            key = hashlib.sha256(path.read_bytes()).hexdigest()
            if key in seen:
                raise ValueError(f'Duplicate training or development shot: {path}')
            seen.add(key)
            rows = torch.load(path, weights_only=True, map_location='cpu')
            yield rows
            if augment:
                yield mirror(rows)

    torch.manual_seed(seed)
    head = DirectionHead()
    training = encode(net, head, read(train, True))
    train_hashes = seen.copy()
    development = encode(net, head, read(dev))
    stats = fit(head, training, development, epochs, lr, partial_credit)
    stats.update(training_shots=len(train), development_shots=len(dev), seed=seed,
                 epochs=epochs, lr=lr, partial_credit=partial_credit, augmentation='mirror',
                 training_sha256=hashlib.sha256(''.join(sorted(train_hashes)).encode()).hexdigest(),
                 development_sha256=hashlib.sha256(''.join(sorted(seen - train_hashes)).encode()).hexdigest(),
                 source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    raw['direction_supervision'] = stats
    net.direction = head
    raw['model'] = net.state_dict()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        tmp = Path(staging) / 'warm.pt'
        torch.save(raw, tmp)
        tmp.replace(out)
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--train', nargs='+', type=Path, required=True)
    parser.add_argument('--dev', nargs='+', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=240)
    parser.add_argument('--lr', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--partial-credit', action='store_true')
    args = parser.parse_args()
    args.out = output_path(args.out, 'fit_direction', 'warm.pt', group='experiments/학습')
    run(**vars(args))
