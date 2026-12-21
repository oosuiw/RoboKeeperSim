"""Train point membership and direction separately. Use physical labels only offline."""
import argparse
import copy
import hashlib
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl.ball_direction import BallDirection
from rl.p2 import VERSION, geometry_id
from tools.fit_early_zones import shot_keys, zone_costs


def collect(paths):
    episodes = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
    lengths = list(map(len, episodes))
    rows = [r for episode in episodes for r in episode]
    points = torch.cat([r['points'] for r in rows])
    labels = torch.cat([r['labels'] for r in rows])
    index = torch.arange(len(rows)).repeat_interleave(torch.tensor([len(r['points']) for r in rows]))
    age = torch.cat([torch.arange(len(ep)) - next(i for i, r in enumerate(ep) if r['moving_count'])
                     for ep in episodes])
    zones = torch.tensor([r['target'] for r in rows])
    if not torch.equal(age >= 0, zones >= 0) or not torch.all((labels == 0) | (labels == 1)):
        raise ValueError('Inconsistent onset or point labels')
    return points, labels, index, age, zones, lengths


def fit_selector(head, data, steps=2001):
    points, labels, index, age, _, _ = data
    weight = torch.where(age[index] == 0, 4., 1.)
    opt = torch.optim.AdamW(head.selector.parameters(), lr=.009)
    for _ in range(steps):
        ids = torch.randint(len(points), (4096,))
        logits = head.classify(points[ids])
        loss = (F.binary_cross_entropy_with_logits(logits, labels[ids], reduction='none') * weight[ids]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def fit_depth_filter(head, data, steps):
    points, labels, index, age, _, _ = data
    with torch.no_grad():
        x = head.depth_features(points, index, len(age))
    weight = torch.where(age[index] == 0, 5., 1.)
    opt = torch.optim.AdamW(head.depth_filter.parameters(), lr=.02)
    for _ in range(steps):
        ids = torch.randint(len(points), (4096,))
        logits = head.depth_filter(x[ids]).flatten()
        loss = (F.binary_cross_entropy_with_logits(logits, labels[ids], reduction='none') * weight[ids]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


@torch.no_grad()
def examples(head, data, *, teacher):
    points, labels, index, age, zones, lengths = data
    # No rejected point, object label, kick time, or whole-ROI embedding is
    # passed into the zone model. Development always uses predicted masks.
    selected = labels.bool() if teacher else head.select(points, index, len(age))
    moments = head.summarize(points, selected, index, len(age))
    padded = pad_sequence(moments.split(lengths), batch_first=True)
    out, _ = head.features(padded)
    valid = torch.arange(padded.shape[1])[None] < torch.tensor(lengths)[:, None]
    moving = age >= 0
    return out[valid][moving], zones[moving], age[moving]


@torch.no_grad()
def metrics(head, data):
    x, y, age = data
    pred = head(x).argmax(1)
    err = (pred - y).abs()
    def rate(hit, subset):
        return float(hit[subset].float().mean())
    return dict(side=rate((pred < 6) == (y < 6), age == 0),
                near=rate(err <= 1, age == 0), exact=rate(err == 0, age == 0),
                second=rate(err == 0, age == 1), later=rate(err == 0, age >= 2))


def train(train_data, dev_data, seed=21, epochs=240, steps=2001):
    torch.manual_seed(seed)
    head = BallDirection()

    fit_selector(head, train_data, steps)
    head.selector.requires_grad_(False)
    torch.manual_seed(2)
    for layer in head.depth_filter:
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    fit_depth_filter(head, train_data, min(steps, 1400))
    head.depth_filter.requires_grad_(False)
    x, y, age = examples(head, train_data, teacher=True)
    dev = examples(head, dev_data, teacher=False)
    opt = torch.optim.AdamW(head.model.parameters(), lr=.006)
    weight = 1. + 5. * (age == 0) + 2. * (age == 1)
    best = -1.
    for epoch in range(1, epochs + 1):
        logits = head(x)
        halves = logits.reshape(-1, 2, 6).logsumexp(-1)
        side = F.cross_entropy(halves, y // 6, reduction='none')
        loss = (weight * (zone_costs(logits, y, age, True) + .65 * (age == 0) * side)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        if epoch % 10 == 0 or epoch == epochs:
            result = metrics(head, dev)
            rank = sum(result[k] * w for k, w in zip(
                ('side', 'near', 'exact', 'second', 'later'), (.3, .2, .2, .1, .2)))
            if rank > best:
                best = rank
                selected = copy.deepcopy(head.state_dict())
                stats = dict(seed=seed, epochs=epoch, steps=steps, dev=result)
    return selected, stats


def run(source, output, train_paths, dev_paths, **kwargs):
    paths = train_paths + dev_paths
    if not train_paths or not dev_paths or output.exists():
        raise ValueError('Need training and development data and a new output file')
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if len(set(hashes)) != len(paths) or len(shot_keys(paths)) != len(paths):
        raise ValueError('Duplicate shot or overlapping seed and index')
    state = torch.load(source, weights_only=True, map_location='cpu')
    if (state['version'] != VERSION or state['geometry'] != geometry_id() or 'optimizer' in state
            or 'onset.motion.head.weight' not in state['model']):
        raise ValueError('Need a matching warm checkpoint with an independent onset detector')
    weights, stats = train(collect(train_paths), collect(dev_paths), **kwargs)
    state['model'] = {k: v for k, v in state['model'].items() if not k.startswith('direction.')}
    state['model'].update({'direction.' + k: v for k, v in weights.items()})
    for key in ('direction_supervision', 'first10_supervision'):
        state.pop(key, None)
    stats.update(train_shots=len(train_paths), dev_shots=len(dev_paths),
                 source_sha=hashlib.sha256(source.read_bytes()).hexdigest(),
                 dataset_sha=hashlib.sha256(''.join(hashes).encode()).hexdigest())
    state['ball_direction_supervision'] = stats
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        torch.save(state, stream)
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['source', 'output', 'train', 'dev']:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    def manifest(path):
        return [Path(p) for p in path.read_text().splitlines() if p]
    print(run(args.source, args.output, manifest(args.train), manifest(args.dev)))
