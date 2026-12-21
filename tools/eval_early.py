#!/usr/bin/env python3
"""Evaluate movement onset and continuous zone commands from causal ROI point streams."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import model_dir
from rl.p2 import Trainer, predict_command, score_commands
from rl.p2_input import observe
from tools.train_monitor import VALIDATION_SHOTS


def _shot(net, rec, frames):
    actions, times = [], []
    hidden = first = None
    started = False
    for t, key, transform, frame in frames:
        if t >= rec.t_cross:
            break
        if (times and t < times[-1]) or t + 1e-9 < frame.t_emit:
            raise ValueError('Scans must arrive in chronological order after publication')
        points, idx = observe(frame, transform, key)
        zone, hidden = predict_command(net, points, hidden, started,
                                       interval=t-times[-1] if times else .05)
        started = started or bool(zone)
        actions.append(int(zone))
        times.append(float(t))

        # Scoring only. A raw return outside the input ROI cannot establish onset.
        if first is None and t > rec.t_launch:
            moving = (frame.hit.ravel()[idx] & (frame.entity.ravel()[idx] == 6)
                      & (frame.timestamp.ravel()[idx] > rec.t_launch))
            if moving.any():
                first = len(actions) - 1

    return _result(rec, actions, times, first)


def _result(rec, actions, times, first):
    truth = int(rec.gt_zone)
    result = score_commands(actions, first, truth)
    issued = next((i for i, z in enumerate(actions) if z), None)

    def ms(i, start):
        return round((times[i] - float(start)) * 1000, 6) if i is not None else None

    # A kick can precede the first observable moving return. Count both
    # windows so a false alarm during a long hold cannot hide in a median.
    pre_motion = len(actions) if first is None else first
    stationary = sum(t < rec.t_launch for t in times)
    comparable = issued is not None and first is not None
    result.update(actions=actions, first=first, issued=issued, commands=sum(map(bool, actions)),
                  stationary_scans=stationary, stationary_commands=sum(map(bool, actions[:stationary])),
                  pre_motion_scans=pre_motion, pre_motion_commands=sum(map(bool, actions[:pre_motion])),
                  first_four=[z == truth for z in actions[pre_motion:pre_motion+4]],
                  onset_ms=ms(first, rec.t_launch), command_ms=ms(issued, rec.t_launch),
                  latency_ms=ms(issued, times[first]) if comparable else None,
                  delay_scans=max(0, issued - first) if comparable else None,
                  first_error=abs(actions[issued] - truth) if issued is not None else None)
    return dict(shot=int(rec.id), truth=truth, learned=result)


def _summary(rows):
    n = len(rows)

    def stat(key, func=median):
        values = [r[key] for r in rows if r[key] is not None]
        return func(values) if values else None

    correct = sum(bool(r['first_correct']) for r in rows)
    changes = sum(r['changes'] for r in rows)
    pairs = sum(max(0, r['commands'] - 1) for r in rows)
    scans = sum(r['scan_count'] for r in rows)
    hits = sum(r['scan_correct'] for r in rows)
    emitted = sum(r['emitted'] for r in rows)
    counts = {k: sum(r['outcome'] == k for r in rows) for k in ('early', 'late', 'wrong', 'missing')}
    on_time = sum(r['first'] is not None and r['first'] == r['issued'] for r in rows)
    # Per-scan zone accuracy counts silence as a miss. On-time first accuracy
    # additionally requires that no command was issued before that scan.
    first_four = []
    for i in range(4):
        hits_i = [r['first_four'][i] for r in rows if len(r['first_four']) > i]
        first_four.append(dict(scan=i+1, correct=sum(hits_i), count=len(hits_i),
                               accuracy=mean(hits_i) if hits_i else None))
    # Include premature, silent and unobservable shots in the first-scan denominator.
    return dict(shots=n, **counts, correct=correct, accuracy=correct / n,
                no_onset=sum(r['first'] is None for r in rows), on_time=on_time,
                timing_accuracy=on_time / n, first_four=first_four,
                stationary_scans=sum(r['stationary_scans'] for r in rows),
                stationary_commands=sum(r['stationary_commands'] for r in rows),
                stationary_false_starts=sum(r['stationary_commands'] > 0 for r in rows),
                pre_motion_scans=sum(r['pre_motion_scans'] for r in rows),
                pre_motion_commands=sum(r['pre_motion_commands'] for r in rows),
                scan_correct=hits, scan_count=scans, scan_accuracy=hits / scans if scans else None,
                emitted=emitted, command_rate=emitted / scans if scans else None,
                changes=changes, changes_per_shot=changes / n,
                change_rate=changes / pairs if pairs else None,
                changed_shots=sum(r['changes'] > 0 for r in rows),
                first_error=stat('first_error', mean),
                onset_ms=stat('onset_ms'), command_ms=stat('command_ms'),
                latency_ms=stat('latency_ms'), delay_scans=stat('delay_scans', mean),
                mean_reward=stat('reward', mean))


@torch.inference_mode()
def evaluate(net, records):
    """Replay chronological scans, resetting the policy exactly once per shot."""
    training = net.training
    net.eval()
    try:
        rows = [_shot(net, rec, frames) for rec, frames in records]
    finally:
        net.train(training)
    if not rows:
        raise ValueError('No shots to evaluate')
    return dict(summary={'learned': _summary([r['learned'] for r in rows])}, shots=rows)


# Disjoint streams even if an actor were given the same numeric seed. The
# held-out result is never appended to validation.jsonl or used to pick weights.
HOLDOUT_SHOTS = 1000
HOLDOUT_SEED = 2_100_092_001
STATIONARY_SEED = 2_100_092_002


def prepare_validation(seq, seed, shots, protocol=None):
    """Install a lazy shot planner on this evaluation sequencer only."""
    import copy
    import numpy as np

    if shots < 1:
        raise ValueError('Positive shot count required')
    protocol = protocol or ('balanced' if shots == VALIDATION_SHOTS else 'random')
    if protocol not in ('balanced', 'random', 'heldout', 'stationary'):
        raise ValueError('Unknown evaluation protocol')
    # Keep routine validation bounded. Exercise long holds separately with
    # an independent seed and no policy reset between feint and real kick.
    shot = dict(seq.c['shot'], long_hold_rate=0.)
    seq.c = dict(seq.c, shot=shot)
    if protocol == 'stationary':
        if seq.timing_rng is None:
            raise ValueError('Stationary evaluation requires randomized kick timing')
        original_plan = seq.plan_shot
        def stationary_plan():
            solo = bool(seq.n_done % 2)
            shot.update(hold=30., kicker=True, solo_rate=float(solo), feint_rate=1.)
            plan = original_plan()
            if plan is not None:
                plan.update(stationary_case='solo' if solo else 'feint', placed_at=seq.e.t)
            return plan
        seq.plan_shot = stationary_plan
        return protocol
    if protocol == 'heldout':
        seq.rng = np.random.default_rng([seed, 0x484F4C44])
    if protocol != 'balanced':
        return protocol
    if shots % 12:
        raise ValueError('Balanced validation requires a multiple of 12 shots')

    # Apply the exact same ball solver as training. Constrain the aim before
    # solving and verify the actual crossing afterwards (especially knuckles).
    # Keep the original sequencer RNG for the kicker, decoupled from retries.
    rng = np.random.default_rng([seed, 0x56414C])
    planner = copy.copy(seq)
    s = dict(seq.c['shot'])
    planner.c = dict(seq.c, shot=s)
    limits = [(s['y_min'], s['y_max']), (s['h_min'], s['h_max'])]
    geo = seq.geo
    per_zone = shots // 12
    slots = [(z, i < per_zone // 5) for z in range(1, 13) for i in range(per_zone)]
    rng.shuffle(slots)

    def plan():
        zone, edge = slots[seq.n_done]
        for _ in range(32):
            # Stratify starting offsets. Randomized contact phase means a
            # position near the edge no longer guarantees a one-point onset.
            for _ in range(128):
                planner.rng = np.random.default_rng(rng.integers(2**63))
                state = planner.rng.bit_generator.state
                _, y0 = planner.rng.uniform(-1., 1., 2)
                if (y0 < -.65) == edge:
                    break
            else:
                raise RuntimeError('Could not sample a launch position')
            planner.rng.bit_generator.state = state
            for _ in range(512):
                y, h = (rng.uniform(*r) for r in limits)
                if geo.zone_of(geo.screen_angle(y, geo.floor_z + h)) == zone:
                    break
            else:
                raise RuntimeError(f'Unreachable validation zone {zone}')
            s.update(y_min=y, y_max=y, h_min=h, h_max=h)
            candidate = planner.plan_shot()
            if candidate and geo.zone_of(geo.screen_angle(*candidate['cross'][1:])) == zone:
                return candidate
        raise RuntimeError(f'Could not solve validation shot for zone {zone}')

    seq.plan_shot = plan
    return protocol


def live_row(trainer, rec):
    """Read GT metadata only after the final command and the shot score."""
    row = _result(rec, *trainer.last_sequence)
    scans = trainer.recent[-1]['scans']
    count = row['learned']['scan_count']
    first = scans[-count] if count else {}
    row.update(onset_points=first.get('kept', 0), onset_sensor=first.get('sensor'),
               onset_acquired_ms=first.get('acquired_ms'),
               launch_y=rec.plan['pos'][1], speed=rec.plan['speed'],
               spin_type=rec.plan['spin_type'], cross=rec.plan['cross'])
    if 'stationary_case' in rec.plan:
        case = rec.plan['stationary_case']
        duration = rec.t_launch - rec.plan['placed_at']
        if duration < 30. or ('kicker' in rec.plan) != (case == 'feint'):
            raise RuntimeError('Stationary scenario did not match the requested hold or kicker')
        row.update(stationary_case=case, stationary_seconds=round(duration, 6))
    return row


def live_summary(rows, seed, protocol):
    stats = _summary([r['learned'] for r in rows])
    counts = [sum(r['truth'] == z for r in rows) for z in range(1, 13)]
    sparse = [r['learned'] for r in rows if r['onset_points'] == 1]
    if protocol == 'balanced':
        if any(n * 12 != len(rows) for n in counts):
            raise ValueError('Validation set has unequal GT zone counts')
    acquired = [r['onset_acquired_ms'] for r in rows if r.get('onset_acquired_ms') is not None]
    sparse_times = [r['onset_acquired_ms'] for r in rows
                    if r['onset_points'] == 1 and r.get('onset_acquired_ms') is not None]
    stats.update(seed=seed, protocol=protocol, zone_counts=counts,
                 onset_acquired_ms=median(acquired) if acquired else None,
                 sparse_acquired_ms=median(sparse_times) if sparse_times else None,
                 sparse_shots=len(sparse), sparse_correct=sum(r['first_correct'] for r in sparse),
                 sparse_on_time=sum(r['outcome'] in ('correct', 'wrong') for r in sparse),
                 sparse_late=sum(r['outcome'] == 'late' for r in sparse),
                 stable_correct=sum(r['learned']['first_correct'] and r['learned']['changes'] == 0
                                    for r in rows))
    if protocol == 'stationary':
        stats['cases'] = [dict(case=r['stationary_case'], seconds=r['stationary_seconds'],
                               **{k: r['learned'][k] for k in (
                                   'stationary_scans', 'stationary_commands', 'pre_motion_commands',
                                   'onset_ms', 'command_ms', 'latency_ms', 'outcome')}) for r in rows]
    return stats


@torch.inference_mode()
def evaluate_live(trainer, seed, shots=VALIDATION_SHOTS, stop=lambda: False, *, protocol=None, window_delivery=False):
    """Regenerate each LiDAR sweep after applying prior commands from this policy."""
    import numpy as np
    from rl.p2 import condition
    from rk_sim.runner import ShotSequencer, make_engine

    if not trainer.evaluate or trainer.count:
        raise ValueError('Live evaluation requires a fresh frozen evaluator')
    c = condition(seed)
    if window_delivery:
        c['sensor']['window_delivery'] = True
    engine = make_engine(c, seed=seed)
    rows = []
    try:
        seq = ShotSequencer(engine, c, np.random.default_rng(seed), log=lambda _: None,
                            prediction_only=True)
        protocol = prepare_validation(seq, seed, shots, protocol)
        seq.record_visuals = False
        seq.start_series(shots)
        while len(rows) < shots:
            if stop():
                return None
            key, frame = engine.step_to_next_frame()
            seq.on_frame(key, frame)
            trainer.frame(seq, key, frame)
            if trainer.count > len(rows):
                row = live_row(trainer, seq.rec)
                row['keeper_deg'] = round(engine.ground_truth(seq.rec.t_cross)['keeper_angle_deg'], 3)
                rows.append(row)
                if protocol == 'heldout' or getattr(trainer, 'validation_progress', False):
                    name = 'holdout_progress.json' if protocol == 'heldout' else 'validation_progress.json'
                    _write_report(trainer.root / name, dict(done=len(rows), shots=shots))
            seq.tick()
    finally:
        engine.destroy()
    return dict(summary={'learned': live_summary(rows, seed, protocol)}, shots=rows,
                simulated_motor=True, seed=seed, trained_shots=trainer.total, window_delivery=window_delivery)


def _write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def evaluate_holdout(root, *, stop=lambda: False, out=None):
    """Evaluate the already selected best checkpoint on an untouched random stream."""
    root = Path(root)
    checkpoint = root / 'best.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'검증으로 선정한 모델이 없습니다. {checkpoint}')
    out = Path(out) if out else root / 'holdout.json'
    if out.suffix != '.json' or (out.resolve().parent == root.resolve() and out.name in {
            'initial.json', 'best.json', 'validation.json', 'validation_shots.json', 'best_shots.json',
            'progress.json', 'validation_progress.json', 'holdout_progress.json'}):
        raise ValueError('Use a separate JSON report for held-out evaluation')
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    trainer = Trainer(root, evaluate=True, write_log=False, checkpoint=checkpoint)
    try:
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != digest:
            raise RuntimeError('Best model changed while loading, retry evaluation')
        _write_report(root / 'holdout_progress.json', dict(done=0, shots=HOLDOUT_SHOTS))
        result = evaluate_live(trainer, HOLDOUT_SEED, HOLDOUT_SHOTS, stop, protocol='heldout')
    finally:
        trainer.close()
    if result is not None:
        result.update(checkpoint=checkpoint.name, checkpoint_sha256=digest)
        _write_report(out, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=model_dir())
    parser.add_argument('--seed', type=int)
    parser.add_argument('--shots', type=int)
    parser.add_argument('--window-delivery', action='store_true',
                        help='Local simulation only: deliver after the final valid Airy beam')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--stationary', action='store_true',
                       help='Hold for 30 seconds, alternating feint and no kicker before launch (default 2 shots)')
    modes.add_argument('--heldout', action='store_true', help='Evaluate best.pt on 1000 independent random shots')
    parser.add_argument('--out', type=Path, help='Save summary and per-shot commands as JSON')
    args = parser.parse_args()
    if args.heldout:
        if args.window_delivery:
            parser.error('The fixed holdout uses measured driver timing')
        if args.shots is not None or args.seed is not None:
            parser.error('--heldout uses a separate fixed seed and 1000 random shots')
        result = evaluate_holdout(args.model_dir, out=args.out)
    else:
        protocol = 'stationary' if args.stationary else None
        shots = args.shots if args.shots is not None else (2 if args.stationary else VALIDATION_SHOTS)
        seed = args.seed if args.seed is not None else (STATIONARY_SEED if args.stationary else 91001)
        if shots <= 0:
            parser.error('--shots must be positive')
        trainer = Trainer(args.model_dir, evaluate=True, write_log=False)
        try:
            options = {'window_delivery': True} if args.window_delivery else {}
            result = evaluate_live(trainer, seed, shots, protocol=protocol, **options)
        finally:
            trainer.close()
        if args.out:
            _write_report(args.out, result)
    print(json.dumps(result['summary'], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
