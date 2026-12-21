"""Replay recorded ROI scans through two policies, scoring only after inference."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rl.p2 import Trainer, predict_command
from tools.eval_early import _result, live_summary


def check_pairs(metadata):
    """Preserve physical targets and sensor timing across the paired feet."""
    pairs = defaultdict(dict)
    for meta in metadata:
        if meta['case'] == 'solo':
            continue
        # Legacy captures have zero or one miss and no explicit count.
        count = meta['kicker'].get('feint_count', int(meta['case'] in ('feint', 'switch')))
        key = meta['case'], count, meta['seed'], meta['index']
        foot = meta['foot']
        if foot in pairs[key] or foot != meta['kicker']['foot']:
            raise ValueError(f'Duplicate or mislabeled foot at {key}')
        pairs[key][foot] = meta
    for key, pair in pairs.items():
        if set(pair) != {'left', 'right'}:
            raise ValueError(f'Incomplete pair at {key}')
        left, right = pair['left'], pair['right']
        for field in ('zone', 'cross', 'speed', 'spin', 'launch'):
            if left[field] != right[field]:
                raise ValueError(f'Mismatched {field} at {key}')
        for field in ('clip', 'height', 'deceive_deg', 'feint', 'feint_clearance'):
            if left['kicker'].get(field) != right['kicker'].get(field):
                raise ValueError(f'Mismatched {field} at {key}')
    return len(pairs)


@torch.inference_mode()
def replay(net, episode, meta):
    hidden = None
    actions, times = [], []
    for scan in episode:
        t = scan['ms'] / 1000.
        dt = t - times[-1] if times else .05
        if dt < 0:
            raise ValueError('Scans out of order')
        command, hidden = predict_command(net, scan['points'], hidden,
                                           bool(actions and actions[-1]), interval=dt)
        times.append(t)
        actions.append(command)
    first = next((i for i, r in enumerate(episode) if r['moving_count']), None)
    rec = SimpleNamespace(gt_zone=meta['zone'], t_launch=0., id=meta['index'])
    result = _result(rec, actions, times, first)
    scan = episode[first] if first is not None else {}
    result.update(onset_points=scan.get('moving_count', 0),
                  onset_acquired_ms=min(scan.get('acquired') or [None]))
    return result


def compare(directory, baseline, candidate):
    paths = sorted(directory.glob('*.pt'))
    if not paths:
        raise ValueError('Empty dataset')
    metadata = [json.loads(path.with_suffix('.json').read_text()) for path in paths]
    result = dict(pairs=check_pairs(metadata), shots=[], summary={}, weights={})
    policies = {}
    for label, path in [('baseline', baseline), ('candidate', candidate)]:
        trainer = Trainer(directory, evaluate=True, checkpoint=path, write_log=False)
        policies[label] = trainer.net
        trainer.close()
        result['weights'][label] = hashlib.sha256(path.read_bytes()).hexdigest()
    groups = defaultdict(list)
    for path, meta in zip(paths, metadata):
        episode = torch.load(path, weights_only=True, map_location='cpu')
        row = dict(file=path.name, meta=meta)
        for label, net in policies.items():
            row[label] = replay(net, episode, meta)
        result['shots'].append(row)
        groups['all'].append(row)
        groups[meta['case']].append(row)
        if meta['foot']:
            groups[meta['foot']].append(row)
            groups[meta['case'] + '_' + meta['foot']].append(row)
    for name, rows in groups.items():
        stats = {}
        for label in policies:
            subset = [r[label] for r in rows]
            stats[label] = live_summary(subset, None, 'recorded')
        result['summary'][name] = stats
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    args.out = output_path(args.out, 'compare_onset_cases', 'report.json', group='experiments/학습')
    if args.out.suffix != '.json' or args.out.resolve().parent == args.directory.resolve():
        parser.error('Write the result as JSON outside the capture directory')
    torch.set_num_threads(1)
    result = compare(args.directory, args.baseline, args.candidate)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('case model shots on_time early late missing first_correct scan_accuracy changes_per_shot')
    for name, pair in result['summary'].items():
        for label, stats in pair.items():
            accuracy = stats['scan_accuracy']
            print(name, label, *(stats[k] for k in ('shots', 'on_time', 'early', 'late', 'missing', 'correct')),
                  '—' if accuracy is None else f'{accuracy:.1%}', f"{stats['changes_per_shot']:.2f}")
