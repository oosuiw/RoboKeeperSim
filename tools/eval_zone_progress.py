#!/usr/bin/env python3
"""Compare policies on the same recorded ROI streams without changing training.

python3 tools/eval_zone_progress.py --data captures extra/one.pt \
    --model base=warm.pt --model soft=soft.pt --out results.json

An episode has a .pt stream and a .json description from capture_onset_cases.
No left/right pairing is required. The first score requires on-time issuance;
subsequent scores use the actual command on each available scan, including
silence as a miss. A missing scan is not an extra observation.

First and second scores give 1 for the exact zone, .5 / .25 respectively
for one zone away, and zero otherwise. From the third scan, only exact
matches count. First-opposite uses on-time decisions as its denominator,
while first-same-side requires an on-time, same-side command per shot.
Zones 6 and 7 are both neighbors and across the center line. Macro rates
weight all represented zones equally. A paired interval is descriptive
when many shots share one source; it does not account for simulator bias.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rl.p2 import Trainer
from tools.compare_onset_cases import replay


def score_shot(result):
    """Map actions to (earned, possible) pairs after causal inference."""
    row, truth = result['learned'], result['truth']
    actions, first = row['actions'], row['first']
    moving = actions[first:] if first is not None else []
    on_time = first is not None and row['issued'] == first
    values = dict(on_time=(int(on_time), 1),
                  changes=(row['changes'], 1),
                  no_onset=(int(first is None), 1))
    for name in ('early', 'late', 'missing'):
        values[name] = (int(row['outcome'] == name), 1)
    for i, (name, partial) in enumerate((('first', .5), ('second', .25), ('third', 0.))):
        possible = int(i == 0 or i < len(moving))
        command = moving[i] if i < len(moving) and (i or on_time) else 0
        exact = int(command == truth)
        values[name + '_exact'] = (exact, possible)
        if partial:
            adjacent = int(bool(command) and abs(command - truth) == 1)
            values[name + '_within_one'] = (exact + adjacent, possible)
            values[name + '_score'] = (exact + partial * adjacent, possible)
        if i == 0:
            # Across the center line, 6 and 7 are adjacent but opposite sides.
            opposite = int(bool(command) and (command <= 6) != (truth <= 6))
            values['first_opposite'] = (opposite, int(on_time))
            values['first_same_side'] = (int(on_time) - opposite, 1)
    values['third_plus_exact'] = (moving[2:].count(truth), len(moving[2:]))
    values['all_exact'] = (moving.count(truth), len(moving))
    return values


def summarize(shots, model):
    scores = [s['scores'][model] for s in shots]
    summary = {'shots': len(shots)}
    for metric in scores[0]:
        earned = sum(s[metric][0] for s in scores)
        n = sum(s[metric][1] for s in scores)
        summary[metric] = dict(total=earned, n=n, mean=earned / n if n else None)
    return summary


def grouped(shots, models):
    groups = defaultdict(list)
    for shot in shots:
        meta = shot['meta']
        groups['all'].append(shot)
        groups[f"zone/{meta['zone']}"].append(shot)
        foot = meta.get('foot') or 'none'
        case = meta.get('case', 'unknown')
        groups[f'foot/{foot}'].append(shot)
        groups[f'case/{case}'].append(shot)
        groups[f'case/{case}/{foot}'].append(shot)
        if 1 <= shot['points'] <= 2:
            groups['sparse'].append(shot)
        if shot['points'] == 1:
            groups['one_point'].append(shot)
    result = {group: {name: summarize(rows, name) for name in models}
              for group, rows in groups.items()}
    for model, summary in result['all'].items():
        macro = {}
        for metric in ('first_exact', 'first_within_one', 'first_score', 'second_exact',
                       'second_within_one', 'second_score', 'third_exact', 'third_plus_exact'):
            valid = [stats[model][metric]['mean'] for key, stats in result.items()
                     if key.startswith('zone/') and stats[model][metric]['n']]
            macro[metric] = dict(zones=len(valid), mean=mean(valid) if valid else None)
        summary['macro'] = macro
    return result


def paired(shots, a, b, replicates=2000):
    """Paired b minus a. Resample same-seed/index foot variants together."""
    clusters = {}
    ids = []
    for shot in shots:
        meta = shot['meta']
        key = (meta.get('seed', shot['file']), meta['index'])
        ids.append(clusters.setdefault(key, len(clusters)))
    n = len(clusters)
    rng = np.random.default_rng(20261217)
    draws = rng.multinomial(n, np.full(n, 1. / n), size=replicates)
    metrics = {}
    for key in ('on_time', 'first_exact', 'first_within_one', 'first_score', 'second_exact',
                'second_within_one', 'second_score', 'third_exact', 'third_plus_exact', 'changes'):
        diff = np.zeros((n, 2))
        wins = losses = 0
        for idx, shot in zip(ids, shots):
            x, denom = shot['scores'][a][key]
            y, other = shot['scores'][b][key]
            if denom != other:
                raise ValueError('Policies must be scored on identical observations')
            diff[idx] += y - x, denom
            wins += y > x
            losses += y < x
        total, count = diff.sum(axis=0)
        ci = None
        if count and np.count_nonzero(diff[:, 1]) > 1:
            delta, size = (draws @ diff).T
            valid = size > 0
            ci = np.quantile(delta[valid] / size[valid], [.025, .975]).tolist()
        metrics[key] = dict(delta=float(total/count) if count else None, ci95=ci,
                            increased=int(wins), decreased=int(losses))
    return dict(reference=a, candidate=b, clusters=n, replicates=replicates, metrics=metrics)


def episodes(sources):
    files = []
    for source in sources:
        paths = sorted(source.glob('*.pt')) if source.is_dir() else [source]
        if not paths:
            raise ValueError(f'No captures in {source}')
        for path in paths:
            if path.suffix != '.pt' or not path.is_file() or not path.with_suffix('.json').is_file():
                raise ValueError(f'Expected a .pt episode and a .json sidecar for {path}')
            files.append(path)
    if not files or len({p.resolve() for p in files}) != len(files):
        raise ValueError('No episodes or duplicate input paths')
    return files


def evaluate(paths, checkpoints):
    nets, weights = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, path in checkpoints.items():
            trainer = Trainer(tmp, evaluate=True, checkpoint=path, write_log=False)
            nets[name] = trainer.net
            trainer.close()
            weights[name] = sha256(path.read_bytes()).hexdigest()
    shots = []
    for path in paths:
        meta = json.loads(path.with_suffix('.json').read_text())
        if type(meta.get('zone')) is not int or not 1 <= meta['zone'] <= 12:
            raise ValueError(f'Expected a one-based physical zone in {path}')
        meta.setdefault('index', len(shots))
        stream = torch.load(path, weights_only=True, map_location='cpu')
        if not stream:
            raise ValueError(f'Empty episode in {path}')
        if any(r['moving_count'] and r.get('target', meta['zone']-1) != meta['zone']-1 for r in stream):
            raise ValueError(f'Inconsistent zone labels in {path}')
        shot = dict(file=str(path.resolve()), meta=meta, scores={}, commands={})
        for name, net in nets.items():
            result = replay(net, stream, meta)
            shot['scores'][name] = score_shot(result)
            shot['commands'][name] = result['learned']['actions']
            shot['first'] = result['learned']['first']
            shot['points'] = result['onset_points']
        shots.append(shot)
    return dict(weights=weights, summary=grouped(shots, nets), shots=shots,
                protocol=dict(adjacent_credit=[.5, .25, 0.], first_requires_on_time=True,
                              third_plus='exact per scan', sparse='one or two first returns',
                              ci95='paired percentile bootstrap by seed and shot index'),
                paired=[paired(shots, a, b) for a, b in combinations(nets, 2)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', action='append', required=True, metavar='NAME=CHECKPOINT')
    parser.add_argument('--data', action='extend', nargs='+', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    args.out = output_path(args.out, 'eval_zone_progress', 'report.json', group='experiments/학습')
    checkpoints = {}
    for spec in args.model:
        name, sep, value = spec.partition('=')
        if not sep or not name or not value or name in checkpoints:
            parser.error('Use one distinct --model NAME=CHECKPOINT per policy')
        checkpoints[name] = Path(value)
    paths = episodes(args.data)
    if args.out.suffix != '.json' or args.out.resolve() in {p.with_suffix('.json').resolve() for p in paths}:
        parser.error('Choose a separate .json report')
    torch.set_num_threads(1)
    result = evaluate(paths, checkpoints)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    keys = ('on_time', 'first_exact', 'first_within_one', 'first_score',
            'second_exact', 'second_within_one', 'second_score', 'third_exact', 'third_plus_exact')
    print('model shots', *keys, 'changes/shot')
    for label, summary in result['summary']['all'].items():
        rates = [summary[k]['mean'] for k in keys]
        print(label, summary['shots'], *('—' if v is None else f'{v:.1%}' for v in rates),
              f"{summary['changes']['mean']:.2f}")


if __name__ == '__main__':
    main()
