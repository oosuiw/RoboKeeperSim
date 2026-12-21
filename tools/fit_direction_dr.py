"""Supervised domain randomization for a frozen ball selector and motion gate."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl.ball_direction import BallDirection
from rl.p2 import VERSION, geometry_id
from tools.direction_augment import augment_episode
from tools.fit_early_zones import shot_keys, zone_costs


def load_head(state):
    if state['geometry'] != geometry_id() or state['version'] != VERSION or 'optimizer' in state:
        raise ValueError('Expected a matching supervised checkpoint')
    if any(k.startswith('direction.extra.') for k in state['model']):
        raise ValueError('Start from a single ball-only readout before ensembling')
    head = BallDirection()
    head.load_state_dict({k[len('direction.'):]: v for k, v in state['model'].items()
                          if k.startswith('direction.')})
    head.requires_grad_(False)
    head.model.requires_grad_(True)
    return head


def crop(rows):
    # Eight past frames fully determine the current direction features.
    first = next((i for i, row in enumerate(rows) if row['moving_count']), None)
    if first is None:
        raise ValueError('No observed shot')
    zone = rows[first]['target']
    if not 0 <= zone < 12 or any(row['target'] != (-1 if i < first else zone)
                                 for i, row in enumerate(rows)):
        raise ValueError('Expected the physical goal zone after first motion')
    return rows[max(0, first - BallDirection.history):first + 9]


@torch.no_grad()
def encode(head, episodes, mode, seed):
    """Keep timing and labels out of the forward path, even during training."""
    if mode not in ('clean', 'mild', 'deep'):
        raise ValueError('Unknown randomization mode')
    windows = [crop(ep) for ep in episodes]
    if mode != 'clean':
        windows = [augment_episode(ep, seed + i, deep=mode == 'deep')
                   for i, ep in enumerate(windows)]
    points = [row['points'] for ep in windows for row in ep]
    index = torch.arange(len(points)).repeat_interleave(torch.tensor(list(map(len, points))))
    moments = head.pool(torch.cat(points), None, index, len(points))
    lengths = list(map(len, windows))
    features, _ = head.features(pad_sequence(moments.split(lengths), batch_first=True))
    ages = [torch.arange(len(ep)) - next(i for i, row in enumerate(ep) if row['moving_count'])
            for ep in windows]
    age = torch.cat(ages)
    target = torch.tensor([row['target'] for ep in windows for row in ep])
    valid = torch.arange(features.shape[1])[None] < torch.tensor(lengths)[:, None]
    moving = age >= 0
    return features[valid][moving], target[moving], age[moving]


def concatenate(batches):
    return tuple(torch.cat(tensors) for tensors in zip(*batches))


@torch.no_grad()
def measure(head, batch):
    x, y, age = batch
    z = head(x).argmax(1)
    error = (z - y).abs()
    first = age == 0
    def rate(hit, mask):
        return float(hit[mask].float().mean()) if mask.any() else 0.
    return dict(side=rate(z // 6 == y // 6, first), near=rate(error <= 1, first),
                exact=rate(error == 0, first), second=rate(error == 0, age == 1),
                third=rate(error == 0, age == 2), later=rate(error == 0, age >= 3))


def objective(metrics):
    return sum(metrics[k] * w for k, w in zip(('side','near','exact','second','third','later'),
                                             (.3, .2, .2, .12, .1, .08)))


def fit(head, train, dev, *, seed=41, steps=1600, mirror=False, side_weight=.65,
        progress=None, fixed_step=None):
    """Fit the zone readout only. Protect clean second and third scan accuracy."""
    if steps < 1:
        raise ValueError('Expected a positive number of updates')
    if fixed_step is not None and not 1 <= fixed_step <= steps:
        raise ValueError('Fixed update must lie inside the training schedule')
    gen = torch.Generator().manual_seed(seed)
    x, y, age = concatenate(train)
    if not (age == 0).any():
        raise ValueError('No first-motion supervision')
    base = {name: measure(head, d) for name, d in dev.items()}
    def rank(scores):
        clean = scores['clean']
        floor = base['clean']
        safe = all(clean[k] >= floor[k] - .015 for k in ('side','near','exact','second','third'))
        return (safe, .5 * objective(clean) + .5 * sum(map(objective, scores.values())) / len(scores))
    best, chosen, report = rank(base), copy.deepcopy(head.model.state_dict()), dict(step=0, scores=base)
    opt = torch.optim.AdamW(head.model.parameters(), lr=.0018)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00012)
    for step in range(1, steps + 1):
        ids = torch.randint(len(x), (768,), generator=gen)
        feat, target, tick = x[ids], y[ids], age[ids]
        if mirror:
            # Reflect transformed lateral features and sensor side together.
            flip = torch.rand(len(ids), generator=gen) < .5
            sign = torch.where(flip, -1., 1.)
            feat[:, [2, 4, 6, 12, 14, 18]] *= sign[:, None]
            target = torch.where(flip, 11 - target, target)
        scores = head(feat)
        halves = scores.reshape(-1, 2, 6).logsumexp(-1)
        side = F.cross_entropy(halves, target // 6, reduction='none')
        cost = zone_costs(scores, target, tick, partial=True)
        weight = 1. + 5. * (tick == 0) + 2. * (tick == 1)
        loss = (weight * (cost + side_weight * (tick == 0) * side)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        decay.step()
        if step % 80 == 0 or step == steps or step == fixed_step:
            result = {name: measure(head, d) for name, d in dev.items()}
            score = rank(result)
            if (fixed_step is None and score > best) or step == fixed_step:
                best, chosen = score, copy.deepcopy(head.model.state_dict())
                report = dict(step=step, scores=result)
            if progress:
                progress(step, float(loss.detach()), report['step'])
            if step == fixed_step:
                break
    head.model.load_state_dict(chosen)
    return dict(baseline=base, best=report, rank=best, seed=seed, steps=steps,
                mirror=mirror, side_weight=side_weight)


def export(state, head, stats, output):
    output = Path(output)
    model = dict(state['model'])
    for key, value in head.state_dict().items():
        if key.startswith(('model.', 'extra.')):
            model['direction.' + key] = value
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        torch.save(dict(state, model=model, direction_randomization=stats), stream)


def check_splits(train, dev):
    paths = train + dev
    if not train or not dev:
        raise ValueError('Training and development lists must both be nonempty')
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if len(set(hashes)) != len(paths) or shot_keys(train) & shot_keys(dev):
        raise ValueError('Repeated capture or shared training/development shot')
    return hashlib.sha256(''.join(hashes).encode()).hexdigest()


def assemble(heads, dev):
    """Use development results only. The detector and ball selector are shared."""
    from itertools import combinations
    reference = {k: measure(heads['base'], batch) for k, batch in dev.items()}
    candidates = []
    for n in range(1, len(heads) + 1):
        for names in combinations(heads, n):
            head = copy.deepcopy(heads[names[0]])
            for name in names[1:]:
                head.extra.append(copy.deepcopy(heads[name].model))
            scores = {k: measure(head, batch) for k, batch in dev.items()}
            safe = all(values[key] >= reference[k][key] - .015
                       for k, values in scores.items() for key in values)
            rank = .5 * objective(scores['clean']) + .5 * sum(map(objective, scores.values())) / len(scores)
            candidates.append(((safe, rank, -n), names, head, scores))
    rank, members, head, scores = max(candidates, key=lambda c: c[0])
    return head, dict(members=members, baseline=reference, selected=scores, rank=rank)


def run(source, output, train, dev, steps=1600):
    """Train two randomized readouts, then select single/averaged scores."""
    if output.exists():
        raise FileExistsError(output)
    dataset_digest = check_splits(train, dev)
    state = torch.load(source, weights_only=True, map_location='cpu')
    base = load_head(state)

    def prepare(paths, initial_seed):
        pieces = {k: [] for k in ('clean', 'mild', 'deep')}
        for i in range(0, len(paths), 40):
            episodes = [torch.load(p, weights_only=True, map_location='cpu') for p in paths[i:i+40]]
            for mode, parts in pieces.items():
                parts.append(encode(base, episodes, mode, initial_seed + i))
        return {k: concatenate(v) for k, v in pieces.items()}

    training = prepare(train, 727000)
    validation = prepare(dev, 841000)
    heads = {'base': base}
    trials = {}
    for key, seed, mirror in [('random', 41, False), ('mirror', 73, True)]:
        head = copy.deepcopy(base)
        trials[key] = fit(head, list(training.values()), validation, seed=seed, steps=steps,
                          mirror=mirror)
        heads[key] = head
    chosen, result = assemble(heads, validation)
    result.update(train=len(train), dev=len(dev), trials=trials, dataset_sha256=dataset_digest,
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    export(state, chosen, result, output)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'output', 'train', 'dev'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--steps', type=int, default=1600)
    args = parser.parse_args()
    torch.set_num_threads(1)

    def manifest(path):
        return [Path(line.strip()) for line in path.read_text().splitlines() if line.strip()]

    print(json.dumps(run(args.source, args.output, manifest(args.train), manifest(args.dev),
                         args.steps), indent=2))
