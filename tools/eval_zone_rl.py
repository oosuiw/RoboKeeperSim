"""Compare frozen controllers on identical held-out episodes. No model selection."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rl.zone_control import evaluate, file_digest, load_actor, load_perception, summarize
from tools.train_zone_rl import identity, load_split
from rl.zone_metrics import episode_rows, paired_corrections, summarize as command_metrics


def compare(warm, models, test, excluded, *, reference_warm=None,
            reference_model=None, reference_test=None):
    """Evaluate one or more policies against an optional separately encoded baseline.

    The same recording must be encoded once per perception checkpoint. Raw file
    hashes and ground truth must agree, but the motion gate may open at a
    different scan. With no explicit reference, use the supervised warm policy.
    """
    if (reference_warm is None) != (reference_test is None):
        raise ValueError('Specify both reference perception and reference recordings')
    if reference_model is not None and reference_warm is None:
        raise ValueError('A reference controller requires a reference perception checkpoint')
    source = file_digest(warm)
    episodes = load_split(test, source)
    test_ids = identity(episodes)
    # Compare shards independently. An unchanged sensor view may legitimately
    # appear in both files of a validation pair.
    for shard in excluded:
        if test_ids & identity(load_split([shard], source)):
            raise ValueError('Holdout overlaps training/development')
    results = {}

    def score(key, perception, data, actor, path, baseline=None):
        if key in results:
            raise ValueError('Duplicate controller name')
        metrics, rows = evaluate(actor, data)
        actions = [[z-1 for z in r['actions']] for r in rows]
        scored = episode_rows(data, actions)
        modes = sorted({s.get('sensor_mode', 'unspecified') for s in data})
        paired = paired_corrections(scored if baseline is None else baseline, scored)
        results[key] = dict(metrics=metrics, fast=summarize([r for r in rows if r['fast']]),
                            command=command_metrics(scored), paired=paired, sensor_modes=modes,
                            perception=str(perception), checkpoint=str(path or perception), records=rows)
        print(key, json.dumps(metrics), flush=True)
        return scored

    reference = None
    if reference_warm is not None:
        digest = file_digest(reference_warm)
        data = load_split(reference_test, digest)
        if identity(data) != test_ids:
            raise ValueError('Reference and candidate must use identical recordings')
        actor = load_actor(load_perception(reference_warm), digest, reference_model)
        reference = score('reference', reference_warm, data, actor, reference_model)
    net = load_perception(warm)
    for path in [None, *models]:
        key = path.parent.name + '/' + path.name if path else 'warm'
        actor = load_actor(net, source, path)
        rows = score(key, warm, episodes, actor, path, reference)
        if reference is None:
            reference = rows
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('warm', type=Path)
    p.add_argument('--models', type=Path, nargs='+', required=True)
    p.add_argument('--test', type=Path, nargs='+', required=True)
    p.add_argument('--exclude', type=Path, nargs='+', default=[])
    p.add_argument('--reference-warm', type=Path)
    p.add_argument('--reference-model', type=Path)
    p.add_argument('--reference-test', type=Path, nargs='+')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    results = compare(args.warm, args.models, args.test, args.exclude,
                      reference_warm=args.reference_warm, reference_model=args.reference_model,
                      reference_test=args.reference_test)
    dest = output_path(args.out, 'zone_eval', 'scores.json', group='experiments/학습')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x') as f:
        json.dump(results, f, allow_nan=False)
