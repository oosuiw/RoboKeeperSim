#!/usr/bin/env python3
"""Supervise zone predictions on recorded simulator shots, keeping onset frozen.

Each .pt file holds one ordered list of ROI scans, with target = gt_zone - 1
from the first in-flight return and -1 until then. Separate development shots
select an epoch. Keep the final evaluation shots out of both lists.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rl.p2 import Trainer, VERSION, weight


@torch.no_grad()
def prepare(net, rows):
    """Encode the full causal history. Only the loss uses the onset and zone labels."""
    first = next((i for i, r in enumerate(rows) if r['moving_count'] > 0), None)
    if first is None:
        raise ValueError('Missing moving ball return')
    zone = rows[first]['target']
    if not 0 <= zone < 12 or any(
            r['target'] != (-1 if i < first else zone) for i, r in enumerate(rows)):
        raise ValueError('Expected a single physics zone from the first moving return')
    points = [r['points'] for r in rows]
    index = torch.arange(len(rows)).repeat_interleave(torch.tensor(list(map(len, points))))
    x, _ = net.pool(torch.cat(points), index, len(rows))
    if 'ms' in rows[0]:
        intervals = [.05] + [(b['ms'] - a['ms']) / 1000 for a, b in zip(rows, rows[1:])]
    else:
        intervals = [r['interval'] for r in rows]
    dt = torch.tensor(intervals, dtype=x.dtype)
    if not dt.isfinite().all() or (dt < 0).any():
        raise ValueError('Invalid scan intervals')
    return x, dt, torch.arange(len(rows)) - first, zone


def mirror(rows):
    """Training-only approximate lateral reflection of both sensors and the goal."""
    result = []
    for row in rows:
        points = row['points'].clone()
        # base_link y and sensor side change sign. Ranges, |y| and local
        # spans do not. This is augmentation, not a new physical raycast.
        points[:, [1, 5]] *= -1
        target = row['target']
        result.append(dict(row, points=points, target=11-target if target >= 0 else -1))
    return result


def batch(examples):
    features, dt, age, zones = zip(*examples)
    ages = pad_sequence(age, batch_first=True, padding_value=-1)
    valid = ages >= 0
    targets = torch.tensor(zones)[:, None].expand_as(ages)[valid]
    steps = ages[valid]
    weights = torch.tensor([weight(i) for i in steps.tolist()])
    return (pad_sequence(features, batch_first=True), pad_sequence(dt, batch_first=True),
            valid, targets, steps, weights)


def partial_credit(steps):
    """Zero-based scan age is known only to the loss and evaluation."""
    return .5 * (steps == 0) + .25 * (steps == 1)


def zone_costs(zones, y, steps, partial=False):
    exact = F.cross_entropy(zones, y, reduction='none')
    if not partial:
        return exact
    # Mix exact CE with the negative log of expected partial credit. An
    # exact hit is always preferable. No wrap between zones 1 and 12.
    distance = (torch.arange(zones.shape[1], device=y.device) - y[:, None]).abs()
    credit = (distance == 0) + (distance == 1) * partial_credit(steps)[:, None]
    log_scores = zones.log_softmax(1) + credit.log()
    relaxed = -log_scores.logsumexp(1)
    return torch.where(steps < 2, .5 * (exact + relaxed), exact)


def metrics(predictions, y, steps):
    error = (predictions - y).abs()
    exact = error == 0
    near = error == 1
    first, second, late = steps == 0, steps == 1, steps >= 2
    value = exact + near * partial_credit(steps)

    def rate(values, mask):
        return float(values[mask].sum()) / max(1, int(mask.sum()))

    # The same development criterion applies to the control and treatment.
    # Count the first exact hit separately so near misses cannot replace it.
    quality = (rate(exact, first) + rate(value, first | second) + rate(exact, late)) / 3
    return dict(quality=quality,
                first=int(exact[first].sum()), first_adjacent=int(near[first].sum()),
                shots=int(first.sum()), first_credit=rate(value, first),
                second=int(exact[second].sum()), second_adjacent=int(near[second].sum()),
                second_scans=int(second.sum()), second_credit=rate(value, second),
                late=int(exact[late].sum()), late_scans=int(late.sum()),
                early=int(exact[steps < 3].sum()), early_scans=int((steps < 3).sum()),
                correct=int(exact.sum()), scans=len(y))


def score(net, data, partial=False):
    x, dt, valid, y, steps, weights = data
    logits, _, _ = net(x, interval=dt)
    # The first output represents silence. Score the zone distribution even
    # if the independent onset detector missed the first moving point.
    zones = logits[valid][:, 1:]
    costs = zone_costs(zones, y, steps, partial)
    loss = (costs * weights).sum() / weights.sum()
    stats = metrics(zones.detach().argmax(1), y, steps)
    return loss, dict(loss=float(loss.detach()), **stats)


def rank(stats):
    return stats['quality'], stats['first'], -stats['loss']


def fit(net, train, dev, epochs, lr, partial_credit=False):
    net.requires_grad_(False)
    for layer in (net.dynamics, net.memory, net.zone):
        layer.requires_grad_(True)
    parameters = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(parameters, lr=lr)
    with torch.no_grad():
        _, baseline = score(net, dev)
    best = baseline
    chosen = 0
    original = [p.detach().clone() for p in parameters]
    saved = original
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        loss, _ = score(net, train, partial_credit)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            _, current = score(net, dev)
        # Both variants are scored with the same exact CE on development
        # data. Keep a full update around for interpolation with the source.
        if chosen == 0 or rank(current) > rank(best):
            best, chosen = current, epoch
            saved = [p.detach().clone() for p in parameters]
    # A full update can hurt the first command despite a lower overall loss.
    # Select the step size on development data only. A zero step preserves the
    # original zone policy when every candidate sacrifices early accuracy.
    fraction, selected = 0., baseline
    with torch.no_grad():
        for i in range(1, 21) if chosen else ():
            for p, old, trained in zip(parameters, original, saved):
                p.copy_(torch.lerp(old, trained, i / 20.))
            _, trial = score(net, dev)
            if rank(trial) > rank(selected):
                fraction, selected = i / 20., trial
        for p, old, trained in zip(parameters, original, saved):
            p.copy_(torch.lerp(old, trained, fraction))
    return dict(baseline=baseline, full_update=best, selected=selected,
                fraction=fraction, epoch=chosen)


def shot_keys(paths):
    """Recover episode identity even when a paired foot or file name differs."""
    keys = set()
    for path in paths:
        sidecar = path.with_suffix('.json')
        if sidecar.is_file():
            meta = json.loads(sidecar.read_text())
            if isinstance(meta, dict) and 'seed' in meta and 'index' in meta:
                keys.add((int(meta['seed']), int(meta['index'])))
                continue
        # Earlier captures had only <seed>_<index>.pt. New captures can
        # have a case and a foot prefix. Leave arbitrary file names alone.
        fields = path.stem.rsplit('_', 2)
        if len(fields) >= 2 and all(field.isdigit() for field in fields[-2:]):
            keys.add(tuple(map(int, fields[-2:])))
    return keys


def run(source, out, train, dev, epochs=40, lr=.0005, augment=False, partial_credit=False):
    if out.resolve() in {p.resolve() for p in [source, *train, *dev]}:
        raise ValueError('Use a separate output checkpoint')
    overlap = shot_keys(train) & shot_keys(dev)
    if overlap:
        raise ValueError(f'Duplicate training/development seed and index: {min(overlap)}')
    raw = torch.load(source, weights_only=True, map_location='cpu')
    if raw['version'] != VERSION or 'optimizer' in raw:
        raise ValueError('Provide a current warm start without optimizer state')
    seen = set()
    with tempfile.TemporaryDirectory() as d:
        trainer = Trainer(d, evaluate=True, checkpoint=source, write_log=False)
        net = trainer.net
        trainer.close()

    def load(paths, reflect=False):
        data = []
        for p in paths:
            fingerprint = hashlib.sha256(p.read_bytes()).hexdigest()
            if fingerprint in seen:
                raise ValueError(f'Duplicate training or development shot: {p}')
            seen.add(fingerprint)
            rows = torch.load(p, weights_only=True, map_location='cpu')
            data.append(prepare(net, rows))
            if reflect:
                data.append(prepare(net, mirror(rows)))
        return batch(data)

    data = load(train, augment)
    train_sha = hashlib.sha256(''.join(sorted(seen)).encode()).hexdigest()
    stats = fit(net, data, load(dev), epochs, lr, partial_credit)
    stats.update(training_shots=len(train), epochs=epochs, lr=lr, augment=augment,
                 partial_credit=partial_credit, training_sha256=train_sha,
                 source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    raw['zone_supervision'] = stats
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
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--lr', type=float, default=.0005)
    parser.add_argument('--augment', action='store_true', help='Add reflected training shots')
    parser.add_argument('--partial-credit', action='store_true',
                        help='Give adjacent zones half and quarter credit on scans 1 and 2')
    args = parser.parse_args()
    args.out = output_path(args.out, 'fit_early_zones', 'warm.pt', group='experiments/학습')
    run(**vars(args))
