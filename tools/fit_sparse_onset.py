#!/usr/bin/env python3
"""Fine-tune first-motion detection on ordered simulator ROI captures.

Usage: python3 tools/fit_sparse_onset.py --source warm.pt --out candidate.pt
       --train training/*.pt

Each input file is a single episode from capture_onset_cases.py. Optionally pass
--dev dev/*.pt to choose the calibration with the fewest false starts before
maximizing immediate detection. Both splits may include entire no-kick episodes
(target=-1 and moving_count=0). Reserve separate captures for final testing.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rl.p2 import Trainer, VERSION, _onset_examples
from rl.p2_input import CHANNELS
from tools.fit_early_zones import shot_keys


def feature_mask(gate):
    # MotionGate.summarize packs four pools per time slice. Adjust the learned
    # ball-weighted mean and the raw extrema, keeping the unweighted body
    # features and the original recurrent reference coefficient frozen.
    chosen = torch.zeros_like(gate.mean, dtype=torch.bool)
    pools = chosen.view(4, 4, -1)
    pools[:, 0, CHANNELS:] = True
    pools[:, 2:, :CHANNELS] = True
    return chosen


def training_weights(episodes):
    """Use simulator counts only for supervision, never as inference inputs."""
    weights = []
    for rows in episodes:
        first = next((i for i, r in enumerate(rows) if r['moving_count'] > 0), len(rows))
        if any((r['target'] >= 0) != (i >= first) for i, r in enumerate(rows)):
            raise ValueError('Motion and target labels disagree')
        # Match the gate history and two positive training scans in _onset_examples.
        for i in range(4, min(first + 2, len(rows))):
            if i < first:
                # A false start latches every remaining scan in the episode.
                weights.append(75.)
            elif i == first and rows[i]['moving_count'] <= 2:
                weights.append(4.)
            else:
                weights.append(1.)
    return torch.tensor(weights)


def solve(design, initial, target, weights):
    """Fit an additive logit correction, preserving all other weights."""
    delta = torch.nn.Parameter(torch.zeros(design.shape[1]))
    opt = torch.optim.LBFGS([delta], max_iter=80, line_search_fn='strong_wolfe',
                            tolerance_change=1.e-10)

    def closure():
        opt.zero_grad()
        logits = initial + design @ delta
        loss = F.binary_cross_entropy_with_logits(logits, target, weight=weights, reduction='sum')
        loss = loss + delta.square().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite onset loss')
        loss.backward()
        return loss

    opt.step(closure)
    return delta.detach()


@torch.no_grad()
def design_matrix(net, episodes, mask, *, require_both=True):
    batch = _onset_examples(net, episodes)
    if batch is None or (require_both and batch[2].unique().numel() != 2):
        raise ValueError('Need both stationary and moving examples after warm-up')
    x, base, target, _, support = batch
    gate = net.onset.motion
    initial = gate(x, base, support).flatten()
    normalized = ((x - gate.mean) / gate.scale).clamp(-4., 4.)
    design = torch.cat((normalized[:, mask], torch.ones_like(base)), dim=1)
    return design, initial, target


def validation_rows(episodes):
    """Index only the mature detector. Scans 0..3 use an unchanged startup head."""
    training_weights(episodes)  # Validate the label sequence before indexing.
    kinds, episode_ids, visible = [], [], []
    for j, rows in enumerate(episodes):
        first = next((i for i, r in enumerate(rows) if r['moving_count']), len(rows))
        for i in range(4, min(first + 2, len(rows))):
            kinds.append(0 if i < first else rows[i]['moving_count'] if i == first else -1)
            episode_ids.append(j)
            visible.append(bool((rows[i]['points'][:, 5] != 0).any()))
    return torch.tensor(kinds), torch.tensor(episode_ids), torch.tensor(visible), len(episodes)


def validation_score(logits, rows):
    kind, ids, visible, count = rows
    issued = (logits >= 0) & visible
    false = torch.zeros(count, dtype=torch.bool)
    false[ids[(kind == 0) & issued]] = True
    timely = issued & ~false[ids]
    sparse = (kind == 1) | (kind == 2)
    ordinary = kind > 2
    return dict(false_starts=int(false.sum()), sparse=int(sparse.sum()),
                sparse_on_time=int((sparse & timely).sum()), ordinary=int(ordinary.sum()),
                ordinary_on_time=int((ordinary & timely).sum()))


def validation_key(score, baseline=None):
    # Prioritize avoiding false starts. Allow at most 1 percentage point of
    # ordinary on-time recall loss before comparing gains on sparse scans.
    minimum = 0 if baseline is None else baseline['ordinary_on_time'] - baseline['ordinary'] // 100
    return (-score['false_starts'], min(0, score['ordinary_on_time'] - minimum),
            2 * score['sparse_on_time'] + score['ordinary_on_time'])


def calibration_masks(gate):
    # Only point summaries are used. Exclude unweighted averages dominated by
    # the kicker, and try emphasizing deltas over the current scan alone.
    yield 'original', feature_mask(gate), 1.
    mask = torch.ones_like(gate.mean, dtype=torch.bool)
    mask.view(4, 4, -1)[:, 1, :] = False
    yield 'moments', mask, 1.
    yield 'vary', mask, .25


def fit(net, episodes, dev=None):
    gate = net.onset.motion
    if not hasattr(gate, 'mixture'):
        raise ValueError('A calibrated motion mixture is required')
    weights = training_weights(episodes)
    mask = feature_mask(gate) if dev is None else torch.ones_like(gate.mean, dtype=torch.bool)
    design, initial, target = design_matrix(net, episodes, mask)
    details = {}
    if dev is None:
        blend, sparse_weight = .75, 4
        update = blend * solve(design, initial, target, weights)
    else:
        rows = validation_rows(dev)
        check, prior, _ = design_matrix(net, dev, mask)
        train_rows = validation_rows(episodes)
        baseline = validation_score(prior, rows)
        details = dict(development_shots=len(dev), baseline=baseline)
        blend, sparse_weight = 0., 4
        update = torch.zeros(design.shape[1])
        best = validation_key(baseline, baseline) + (-validation_score(initial, train_rows)['false_starts'], 0.)
        details.update(selected=baseline, features='unchanged')
        for name, subset, scale in calibration_masks(gate):
            columns = torch.cat((subset, torch.tensor([True])))
            factors = torch.ones(int(columns.sum()))
            factors[:int(subset.sum()) // 4] = scale
            for weight in (1, 4, 16):
                costs = torch.where(weights == 4., float(weight), weights)
                delta = torch.zeros_like(update)
                delta[columns] = solve(design[:, columns] * factors, initial, target, costs) * factors
                for fraction in (.25, .5, .75, 1.):
                    candidate = fraction * delta
                    score = validation_score(prior + check @ candidate, rows)
                    training = validation_score(initial + design @ candidate, train_rows)
                    rank = validation_key(score, baseline) + (-training['false_starts'], -float(candidate.norm()))
                    if rank > best:
                        best, update = rank, candidate
                        blend, sparse_weight = fraction, weight
                        details.update(selected=score, features=name)
    with torch.no_grad():
        final = initial + design @ update
        if not torch.isfinite(final).all():
            raise FloatingPointError('Nonfinite calibrated logits')
        gate.head.weight[0, :-1][mask] += update[:-1]
        gate.head.bias.add_(update[-1])
        costs = torch.where(weights == 4., float(sparse_weight), weights)
        return dict(shots=len(episodes), scans=len(target), sparse_first=int((weights == 4).sum()),
                    stationary_weight=75, sparse_weight=sparse_weight, blend=blend, **details,
                    before=float(F.binary_cross_entropy_with_logits(initial, target, weight=costs)),
                    after=float(F.binary_cross_entropy_with_logits(final, target, weight=costs)))


def motion_groups(episodes, counts):
    """Offline labels only. Use the first moving return, not the scan delivery time."""
    if len(episodes) != len(counts):
        raise ValueError('One feint count is required per episode')
    groups = []
    for episode, count in zip(episodes, counts):
        first = next((row for row in episode if row['moving_count']), {})
        groups.append((min(first.get('acquired') or [float('inf')]), count))
    return torch.tensor(groups)


def balance_weights(kind, groups, sparse_weight, fast_weight):
    # Only the first positive scan gets a boost. Later observations and
    # stationary prefixes do not inherit the difficulty of a future kick.
    first = kind > 0
    sparse = first & (kind <= 2)
    fast = first & (groups[:, 0] <= 1.)
    repeat = first & (groups[:, 1] >= 2)
    w = torch.where(kind == 0, 90., torch.where(first, 6., 1.))
    w = torch.where(sparse, float(sparse_weight), w)
    return w * torch.where(fast, float(fast_weight), 1.) * torch.where(repeat, 2., 1.)


def group_score(logits, rows, groups):
    scores = validation_score(logits, rows)
    kind, ids, visible, count = rows
    active = (logits >= 0) & visible
    early = torch.zeros(count, dtype=torch.bool)
    early[ids[(kind == 0) & active]] = True
    for key, mask in [('fast', groups[:, 0] <= 1.), ('repeat', groups[:, 1] >= 2)]:
        first = (kind > 0) & mask[ids]
        scores[key] = int(first.sum())
        scores[key + '_on_time'] = int((first & active & ~early[ids]).sum())
    return scores


def balance_key(score, base):
    # Losing sparse detections cannot be offset by gaining ordinary ones.
    # Evaluate each group against the original checkpoint before summing gains.
    groups = ('ordinary', 'sparse', 'fast', 'repeat')
    gains = [score[k + '_on_time'] - base[k + '_on_time'] for k in groups]
    return (-score['false_starts'], min(0, *gains), sum(gains), gains[0], gains[3])


def fit_balanced(train, development):
    """Fit a residual on the mature motion head. Both inputs are offline batches."""
    x, initial, rows, groups = train
    dx, prior, drows, dgroups = development
    kind, ids, visible, _ = rows
    if not (visible & (kind == 0)).any() or not (visible & (kind > 0)).any():
        raise ValueError('Need both stationary and moving examples after warm-up')
    base = group_score(prior, drows, dgroups)
    best = balance_key(base, base) + (0.,)
    update = x.new_zeros(x.size(1))
    details = dict(baseline=base, selected=base, features='unchanged')
    # Easy negatives are checked during calibration even if omitted from LBFGS.
    use = visible & ((kind != 0) | (initial > -25.))
    train_x, train_b, train_k = x[use], initial[use], kind[use]
    group = groups[ids[use]]
    dkind, _, dvisible, _ = drows
    neg = (kind == 0) & visible
    dneg = (dkind == 0) & dvisible
    nx = torch.cat((x[neg], dx[dneg]))
    nb = torch.cat((initial[neg], prior[dneg]))
    for mode in ('deltas', 'all', 'ball'):
        scale = torch.ones_like(update)
        slices = scale[:-1].view(4, 4, -1)
        if mode == 'deltas':
            slices[0] *= .1
        if mode == 'ball':
            slices[:, 1] = 0.  # unweighted mean includes the entire kicker
        columns = scale > 0
        design = train_x[:, columns] * scale[columns]
        for sparse, fast, reg in [(8, 1., 1.), (18, 2., 2.), (36, 2., 1.), (12, 3., 4.)]:
            weights = balance_weights(train_k, group, sparse, fast)
            delta = torch.zeros_like(scale)
            delta[columns] = solve(design, train_b, (train_k != 0).float(), weights / reg) * scale[columns]
            correction = nx @ delta
            for fraction in (.5, .8, 1.):
                v = fraction * delta
                peak = float((nb + fraction * correction).max())
                v[-1] += min(.5, -1.2 - peak)
                score = group_score(prior + dx @ v, drows, dgroups)
                key = balance_key(score, base) + (-float(v.norm()),)
                if key > best:
                    best, update = key, v
                    details.update(selected=score, features=mode, sparse_weight=sparse,
                                   fast_weight=fast, regularization=reg, blend=fraction)
    return update, details


def motion_batch(net, paths, batch_size=32):
    """Bound point-cloud memory by encoding a few episodes at a time."""
    batches = []
    mask = torch.ones_like(net.onset.motion.mean, dtype=torch.bool)
    for start in range(0, len(paths), batch_size):
        part = paths[start:start + batch_size]
        episodes = [torch.load(p, map_location='cpu', weights_only=True) for p in part]
        counts = []
        for path in part:
            sidecar = path.with_suffix('.json')
            meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            counts.append((meta.get('kicker') or {}).get('feint_count', 0))
        rows = validation_rows(episodes)
        if not len(rows[0]):
            continue
        x, b, _ = design_matrix(net, episodes, mask, require_both=False)
        batches.append((x, b, rows, motion_groups(episodes, counts)))
    return merge_motion_batches(batches)


def merge_motion_batches(batches):
    if not batches:
        raise ValueError('No scans after warm-up')
    offset, ids = 0, []
    for _, _, (_, local, _, n), _ in batches:
        ids.append(local + offset)
        offset += n
    rows = (torch.cat([v[2][0] for v in batches]), torch.cat(ids),
            torch.cat([v[2][2] for v in batches]), offset)
    return (torch.cat([v[0] for v in batches]), torch.cat([v[1] for v in batches]),
            rows, torch.cat([v[3] for v in batches]))


def fit_startup(net, episodes):
    """Classify short histories, including starts partway through a real kick."""
    detector = net.onset
    states, labels = [], []
    with torch.no_grad():
        for rows in episodes:
            first = next((i for i, row in enumerate(rows) if row['moving_count']), len(rows))
            # Every window starts from a fresh GRU state. Neither its offset
            # nor the true launch time is available to the classifier.
            points = [row['points'] for row in rows]
            index = torch.arange(len(rows)).repeat_interleave(torch.tensor(list(map(len, points))))
            features, _ = detector.pool(torch.cat(points), index, len(rows))
            windows = torch.arange(len(rows))[:, None] + torch.arange(4)
            valid = windows < len(rows)
            inputs = features[windows.clamp_max(len(rows) - 1), :64]
            hidden = detector.memory(inputs)[0][valid]
            states.append(torch.cat((hidden, features[windows[valid], 64:]), 1))
            labels.append((windows[valid] >= first).float())
            # Train on occluded-ball starts as well. Mask the simulator's ball
            # only when synthesizing negative examples, never at inference.
            if all('labels' in r for r in rows):
                body = [r['points'][r['labels'] == 0] for r in rows]
                body = [p for p in body if len(p) and (p[:, 5] != 0).any()]
                if body:
                    ids = torch.arange(len(body)).repeat_interleave(torch.tensor(list(map(len, body))))
                    background, _ = detector.pool(torch.cat(body), ids, len(body))
                    hidden = detector.memory(background[:, None, :64])[0][:, 0]
                    states.append(torch.cat((hidden, background[:, 64:]), 1))
                    labels.append(torch.zeros(len(body)))
    x, target = torch.cat(states), torch.cat(labels)
    if target.unique().numel() != 2:
        raise ValueError('Need both moving and stationary startup scans')
    detector.add_startup()
    head = detector.startup
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    opt = torch.optim.LBFGS(head.parameters(), max_iter=100, line_search_fn='strong_wolfe')
    weights = torch.where(target > 0, 1., 12.)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(head(x).flatten(), target, weight=weights)
        loss = loss + 1.e-4 * head.weight.square().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite startup fit')
        loss.backward()
        return loss

    opt.step(closure)
    head.requires_grad_(False)
    detector.startup = head
    return dict(shots=len(episodes), scans=len(target), moving=int(target.sum()),
                stationary_weight=12)


def run(source, out, train, startup_only=False, dev=None, balance_motion=False):
    if balance_motion and not dev:
        raise ValueError('Balanced motion fitting requires separate development episodes')
    if startup_only and dev:
        raise ValueError('Development selection applies only to the full-history detector')
    dev = dev or []
    if out.resolve() in {p.resolve() for p in [source, *train, *dev]}:
        raise ValueError('Choose a separate output checkpoint')
    raw = torch.load(source, map_location='cpu', weights_only=True)
    if raw['version'] != VERSION or 'optimizer' in raw:
        raise ValueError('Provide a current warm start without optimizer state')
    fingerprints = [hashlib.sha256(p.read_bytes()).hexdigest() for p in train]
    dev_hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in dev]
    if len(fingerprints + dev_hashes) != len(set(fingerprints + dev_hashes)):
        raise ValueError('Duplicate training or development capture')
    if dev and shot_keys(train) & shot_keys(dev):
        raise ValueError('Duplicate training/development seed and index')
    episodes = [] if balance_motion else [torch.load(p, map_location='cpu', weights_only=True) for p in train]
    with tempfile.TemporaryDirectory() as directory:
        trainer = Trainer(directory, evaluate=True, checkpoint=source, write_log=False)
        try:
            if balance_motion:
                gate = trainer.net.onset.motion
                update, stats = fit_balanced(motion_batch(trainer.net, train), motion_batch(trainer.net, dev))
                with torch.no_grad():
                    gate.head.weight[0, :-1].add_(update[:-1])
                    gate.head.bias.add_(update[-1])
                stats.update(shots=len(train), development_shots=len(dev),
                             development_sha256=hashlib.sha256(''.join(dev_hashes).encode()).hexdigest())
            elif startup_only:
                stats = fit_startup(trainer.net, episodes)
            else:
                validation = [torch.load(p, map_location='cpu', weights_only=True) for p in dev]
                stats = fit(trainer.net, episodes, validation or None)
                if dev:
                    stats['development_sha256'] = hashlib.sha256(''.join(dev_hashes).encode()).hexdigest()
            raw['model'] = trainer.net.state_dict()
        finally:
            trainer.close()
    stats.update(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 captures_sha256=hashlib.sha256(''.join(fingerprints).encode()).hexdigest())
    raw['startup_supervision' if startup_only else 'sparse_supervision'] = stats
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        tmp = Path(staging) / 'warm.pt'
        torch.save(raw, tmp)
        tmp.replace(out)
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--train', required=True, nargs='+', type=Path)
    parser.add_argument('--dev', nargs='+', type=Path,
                        help='Separate development episodes for sparse detection and false starts')
    parser.add_argument('--balance-motion', action='store_true',
                        help='Protect sparse, ordinary, sub-millisecond and repeated-feint recall on --dev')
    parser.add_argument('--startup-only', action='store_true',
                        help='Fit only the first four scans after reset, using truncated histories')
    args = parser.parse_args()
    args.out = output_path(args.out, 'fit_sparse_onset', 'warm.pt', group='experiments/학습')
    print(json.dumps(run(**vars(args)), indent=2))
