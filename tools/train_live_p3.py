"""Joint wait/start and QR-SAC training on the same new simulated shots."""
import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import secrets
import signal
from statistics import mean
import subprocess
import sys

import torch

from rl.live_p3 import LivePolicy, simulate, quiet_checks
from rl.joint_onset import CONFIRM_MARGIN, OnsetLearner, eligible_direction, onset_reward
from rl.zone_control import file_digest
from rl.zone_assisted import AssistedQRSAC
from rl.zone_metrics import summarize
from tools.encode_p3 import fingerprints
from tools.train_p3 import save_policy, setup, write_json, stop_reason, PATIENCE
from tools.train_zone_rl import command_score
from tools.qr_workers import ParallelShots, recoverable

BATCH = 8
CHECK_EVERY = 512
DEV_COUNT = 240
DEV_SEED = 935812


def ret(batch):
    return float(batch['reward'].sum()) if batch is not None else 0.


def display_return(row, transition):
    # One gate error per rejected episode, never N penalties for an early start.
    return ret(transition) if eligible_direction(row) else onset_reward(row)


def joint_metrics(rows, values, quiet=()):
    metrics = summarize(rows)
    feints = [r for r in rows if r['feint']]
    direct = [r for r in rows if not r['feint']]
    usable = [v for r, v in zip(rows, values, strict=True) if eligible_direction(r)]
    metrics.update(quiet_trials=len(quiet), quiet_failures=sum(x['false'] for x in quiet),
                   long_wait_failures=sum(r.get('long_wait', False) and r['status'] != 'on' for r in rows),
                   revoked=sum(bool(r.get('revoked')) for r in rows),
                   rejected=sum(r.get('rejected', 0) for r in rows),
                   direction_reward=mean(usable) if usable else None,
                   feints=len(feints), false_feints=sum(r['status'] in ('early', 'false') for r in feints),
                   direct=len(direct), direct_late=sum(r['status']=='late' for r in direct),
                   direct_on=sum(r['status']=='on' for r in direct),
                   onset_reward=mean(onset_reward(r) for r in rows), reward=mean(values))
    # A collapse into silence must be measurable and must not kill training.
    route = command_score(metrics) if metrics['on'] else -100.
    metrics['score'] = (route + .01 * (metrics['direction_reward'] or 0.)
                        + .4 * (metrics['first_exact'] or 0.)
                        + .25 * (metrics['corrected_next'] or 0.)
                        - .10 * metrics['reversals'] + .04 * metrics['onset_reward'])
    return metrics


def better(m, base, best):
    # Never trade away normal kick timing to suppress feints.
    if m.get('quiet_failures') or m.get('long_wait_failures') or m.get('revoked', 0) > base.get('revoked', 0):
        return False
    return (m['direct_on'] >= base['direct_on'] and m['direct_late'] <= base['direct_late']
            and m['miss'] <= base['miss'] and m['early'] <= base['early']
            and m.get('false', 0) <= base.get('false', 0)
            and m['false_feints'] <= best['false_feints']
            and m['first_exact'] >= base['first_exact'] and m['within_one'] >= base['within_one']
            and (best.get('quiet_failures', 0) > 0 or best.get('long_wait_failures', 0) > 0
                 or m['score'] > best['score'] + .002))


def evaluate(bundle, out):
    policy = LivePolicy(out/'pending.pt', bundle/'gate.pt', out/'pending.pt')
    rows, values = [], []
    for row, batch in simulate(policy, DEV_SEED, DEV_COUNT, validation=True):
        row['long_wait'] = len(rows) == 2
        rows.append(row)
        values.append(display_return(row, batch))
        write_json(out/'validation.json', dict(done=len(rows), count=DEV_COUNT))
    quiet = []
    for case in quiet_checks(policy, DEV_SEED + 1):
        quiet.append(case)
        write_json(out/'validation.json', dict(done=len(rows), count=DEV_COUNT,
                                               quiet_done=len(quiet), quiet_count=7))
    metrics = joint_metrics(rows, values, quiet)
    write_json(out/'quiet.json', quiet)
    write_json(out/'evaluated.json', metrics)


def train(bundle, out, warm=None):
    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    seed = 10_000_000 + secrets.randbelow(900_000_000)
    torch.manual_seed(seed)
    hashes = fingerprints(bundle)
    template = torch.load(bundle/'policy.pt', weights_only=True, map_location='cpu')
    policy = LivePolicy(bundle/'observer.pt', bundle/'gate.pt', bundle/'policy.pt')
    policy.actor = setup(bundle, hashes)
    if warm is not None:
        parent = torch.load(warm, weights_only=True, map_location='cpu')
        if parent['p3_qrsac']['parent'] != hashes:
            raise ValueError('Prior live run used a different supervised bundle')
        for member, saved in zip(policy.actor.members, parent['members'], strict=True):
            member.residual.load_state_dict(saved['residual'])
        if 'onset_model' in parent:
            policy.observer.motion.load_state_dict(parent['onset_model']['motion'])
            policy.observer.confirm_read = parent['onset_model'].get('confirm_read')
    observer_state = torch.load(bundle/'observer.pt', weights_only=True, map_location='cpu')
    observer_state['motion'] = policy.observer.motion.state_dict()
    observer_state['confirm_margin'] = policy.observer.confirm_margin = CONFIRM_MARGIN
    template['onset_model'] = observer_state
    gate = OnsetLearner(policy.observer)
    observer_state['confirm_read'] = policy.observer.confirm_read
    learner = AssistedQRSAC(policy.actor, updates=3, aux_steps=2, nll_weight=1.25, anchor=2.,
                             first_weight=9., second_weight=5.)
    write_json(out/'config.json', dict(source='live_gpu_simulator', seed=seed, bundle=str(bundle),
        hashes=hashes, batch=BATCH, parallel='auto', validation_seed=DEV_SEED, validation_shots=DEV_COUNT,
        interval=CHECK_EVERY, sensor='kick_v2', window_delivery=True, simulated_motor=True,
        ros=False, reward='joint_p3_v2', confirm_margin=CONFIRM_MARGIN, safety_cases=7, algorithm='wait/start + assisted QR-SAC', patience=PATIENCE,
        joint=True, warm=str(warm) if warm else None, warm_sha=file_digest(warm) if warm else None,
        warm_step=parent['p3_qrsac']['step'] if warm else 0))
    total = step = stale = best_step = best_at = 0
    validation_retries = 0
    next_check = 0
    best = pending = process = None
    checks, batch, traces = [], [], []
    direction_shots = direction_updates = 0
    returns = deque(maxlen=256)
    stats = {}
    reason = None
    save_policy(out/'last.pt', template, policy.actor, 0, {}, hashes)

    def record(status='training', dev=None, transient=False):
        info = dict(time=datetime.now().isoformat(timespec='seconds'), status=status,
                    source='live', step=step, shots=total, batch=pool.batch, dev=dev,
                    workers=pool.workers, worker_limit=pool.limit, reductions=pool.reductions,
                    benchmark=pool.rates, collected=pool.done, shots_per_second=pool.speed,
                    best_at=best_at, validation_retries=validation_retries,
                    onset_shots=total, direction_shots=direction_shots, direction_updates=direction_updates,
                    train_reward=mean(returns) if returns else None,
                    best=best if (out/'best.pt').is_file() else None, best_step=best_step,
                    stale=stale, patience=PATIENCE, stats=stats, validation_at=pending)
        if not transient:
            with (out/'progress.jsonl').open('a') as f:
                print(json.dumps(info, allow_nan=False), file=f)
        write_json(out/'status.json', info)

    pool = ParallelShots(bundle, out/'last.pt', lambda: stop or bool(reason),
                         lambda status: record(status, transient=True))

    def launch_validation():
        nonlocal pending, process, next_check
        pending = total
        next_check = total + CHECK_EVERY
        save_policy(out/'pending.pt', template, policy.actor, step, {}, hashes)
        start_validator()

    def start_validator():
        nonlocal process
        write_json(out/'validation.json', dict(done=0, count=DEV_COUNT))
        with (out/'validation.log').open('a') as log:
            process = subprocess.Popen([sys.executable, '-B', '-u', '-m', 'tools.train_live_p3',
                                        str(bundle), str(out), '--validate'], stdout=log, stderr=log)

    def finish_validation():
        nonlocal process, best, stale, best_step, best_at, reason, pending, validation_retries
        # Retry the same frozen pending.pt, never the current training weights.
        if process.returncode == 75 and validation_retries < 2:
            validation_retries += 1
            if pool.workers > 1:
                pool.shrink(RuntimeError('validation GPU allocation failed'))
            else:
                pool.close()
            pool.validating = None
            start_validator()
            if pool.workers == 1:
                record('validating')
                while process.poll() is None and not stop:
                    try:
                        process.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        pass
            return
        if process.returncode:
            raise RuntimeError('Simulator validation failed, see validation.log')
        m = json.loads((out/'evaluated.json').read_text())
        validation_retries = 0
        checks.append(m)
        base = checks[0]
        if best is None or better(m, base, best):
            best, stale, best_at = m, 0, pending
            state = torch.load(out/'pending.pt', weights_only=True, map_location='cpu')
            best_step = state['p3_qrsac']['step']
            state['p3_qrsac']['dev'] = m
            if not m['quiet_failures'] and not m['long_wait_failures'] and m['on']:
                torch.save(state, out/'best.tmp')
                (out/'best.tmp').replace(out/'best.pt')
        else:
            stale += 1
        print('validation', pending, 'P3', m['first_exact'], 'reward', m['reward'], flush=True)
        record(dev=m)
        reason = stop_reason(checks, stale, pending / CHECK_EVERY)
        process = pending = None

    try:
        launch_validation()
        record()
        with (out/'shots.jsonl').open('x', buffering=1) as log:
            while not stop and not reason:
                if process is not None and process.poll() is not None:
                    finish_validation()
                    continue
                if process is None and total >= next_check:
                    pool.close()
                    launch_validation()
                try:
                    pool.configure(step, process is not None)
                    if stop:
                        break
                    group = pool.collect(step, seed + total)
                except Exception as exc:
                    if stop:
                        break
                    if process is None or pool.workers != 1 or not recoverable(exc):
                        raise
                    # A single worker cannot shrink further. Give the validator
                    # exclusive access and retry the uncommitted group afterwards.
                    pool.close()
                    record('validating')
                    while process.poll() is None and not stop:
                        try:
                            process.wait(timeout=.5)
                        except subprocess.TimeoutExpired:
                            pass
                    continue
                if not group or stop:
                    break
                for row, transition in group:
                    total += 1
                    traces.append(row.pop('onset_trace'))
                    use_direction = eligible_direction(row)
                    direction_shots += int(use_direction)
                    returns.append(display_return(row, transition))
                    print(json.dumps(dict(shot=total, seed=row['seed'], zone=row['truth'], cross=row['cross'],
                        speed=row['speed'], foot=row['foot'], feint=row['feint'], reward=returns[-1],
                        keeper_deg=row['keeper_deg'], status=row['status'], motion=row['motion_scan'],
                        rejected=row['rejected'], revoked=row['revoked'], attempts=row['attempts'],
                        feint_foot=row['feint_foot'], clearance=row['clearance'],
                        onset_reward=onset_reward(row), use_direction=use_direction,
                        detected=row['detector_scan'], start=row['start'], commands=row['commands'][row['start']:]),
                        allow_nan=False), file=log)
                    if use_direction:
                        batch.append(transition)
                # Keep the number of critic and assisted steps proportional to
                # the collected experience on hosts with more than eight scenes.
                learner.updates = round(3 * len(group) / BATCH)
                learner.aux_steps = round(2 * len(group) / BATCH)
                stats = gate.update(traces)
                traces.clear()
                stats['direction_batch'] = len(batch)
                if batch:
                    stats.update(learner.update({k: torch.cat([b[k] for b in batch]) for k in batch[0]}))
                    direction_updates += 1
                    batch.clear()
                step += 1
                save_policy(out/'last.pt', template, policy.actor, step, {}, hashes)
                print('new shots', total, 'update', step, 'reward', round(mean(returns), 3), flush=True)
                record()
        record(reason or 'stopped')
    except BaseException:
        record('failed')
        raise
    finally:
        pool.close()
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=30)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--validate', action='store_true')
    p.add_argument('--warm', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.validate:
        try:
            evaluate(args.bundle, args.out)
        except Exception as exc:
            if not recoverable(exc):
                raise
            print('GPU validation resource failure:', repr(exc), flush=True)
            sys.exit(75)
    else:
        train(args.bundle, args.out, args.warm)
