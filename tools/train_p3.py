"""Supervised-assisted QR-SAC from the frozen P2 and trained P3 ensemble."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import signal
from statistics import mean

import torch

from rl.zone_assisted import AssistedQRSAC
from rl.zone_control import load_actor, load_perception, rollout
from rl.zone_metrics import measure
from tools.encode_p3 import fingerprints
from tools.train_zone_rl import command_score, identity

PATIENCE = 10
MIN_PASSES = 6
INTERVAL = 32


def read_replay(cache, hashes):
    def read(name):
        data = torch.load(cache / (name + '.pt'), weights_only=True, map_location='cpu')
        if data['format'] != 'p3-sensor-v1' or data['bundle'] != hashes:
            raise ValueError('Re-encode replay with these supervised weights')
        return data['episodes']
    train = read('train') + read('train2') + read('train3')
    dev = read('dev')
    for split in (train, dev):
        if not split or len(identity(split)) != 2 * len(split):
            raise ValueError('Empty or duplicate shots')
    if identity(train) & identity(dev):
        raise ValueError('Train and validation sets overlap')
    return train, dev


def setup(bundle, hashes):
    model = load_perception(bundle/'gate.pt')
    actor = load_actor(model, hashes['gate.pt'], bundle/'policy.pt')
    if not actor.first_count:
        raise ValueError('Need distinct private P2 and follow-up policies')
    for m in actor.members[actor.first_count:]:
        m.residual.requires_grad_(True)
    return actor


def save_policy(path, template, actor, step, metrics, hashes):
    state = dict(template, p3_qrsac=dict(step=step, dev=metrics, parent=hashes))
    state['members'] = [dict(old, residual=m.residual.state_dict())
                        for old, m in zip(template['members'], actor.members, strict=True)]
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def validate(actor, dev):
    _, cmds, returns = rollout(actor, dev, reward_mode='p3')
    m = measure(dev, cmds)
    m['reward'] = mean(returns)
    m['score'] = command_score(m) + .015 * m['reward'] - .10 * m['reversals']
    return m


def stop_reason(checks, stale, passes):
    if stale < PATIENCE or passes < MIN_PASSES:
        return None
    recent = checks[-PATIENCE:]
    mid = PATIENCE // 2
    def drift(key):
        return abs(mean(r[key] for r in recent[:mid]) - mean(r[key] for r in recent[mid:]))
    if drift('reward') <= .5 and drift('first_exact') <= .01 and drift('score') <= .035:
        return 'plateau'
    if stale >= PATIENCE * 3:
        return 'no_improvement'
    return None


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2))
    tmp.replace(path)


def run(bundle, cache, out, seed=41, batch_size=32):
    stopped = False
    def request_stop(*_):
        nonlocal stopped
        stopped = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    hashes = fingerprints(bundle)
    train, dev = read_replay(cache, hashes)
    actor = setup(bundle, hashes)
    template = torch.load(bundle/'policy.pt', weights_only=True, map_location='cpu')
    learner = AssistedQRSAC(actor, updates=3, aux_steps=2, nll_weight=1.,
                            anchor=1.5, gamma=.98)
    baseline = validate(actor, dev)
    best = baseline
    checks = [baseline]
    step = total = stale = best_step = 0
    order = []
    window = []
    write_json(out/'config.json', dict(bundle=str(bundle), hashes=hashes, cache=str(cache),
        train=len(train), dev=len(dev), seed=seed, batch=batch_size, interval=INTERVAL,
        patience=PATIENCE, minimum_passes=MIN_PASSES, reward='p3', algorithm='assisted QR-SAC'))
    save_policy(out/'best.pt', template, actor, step, best, hashes)
    with (out/'progress.jsonl').open('x', buffering=1) as log:
        def record(status, metrics, stats=None):
            row = dict(time=datetime.now().isoformat(timespec='seconds'), status=status,
                       step=step, shots=total, train_n=len(train), batch=batch_size,
                       train_reward=mean(window) if window else None,
                       dev=metrics, best=best, best_step=best_step, stale=stale,
                       patience=PATIENCE, stats=stats)
            print(json.dumps(row, allow_nan=False), file=log)
            write_json(out/'status.json', row)
            if metrics is not None:
                print(row['time'], status, step, total, 'P3', round(metrics['first_exact'], 4),
                      'return', round(metrics['reward'], 3), 'best', best_step, flush=True)
        record('training', baseline)
        while True:
            if len(order) < batch_size:
                indices = list(range(len(train)))
                rng.shuffle(indices)
                order.extend(indices)
            shots = [train[i] for i in order[:batch_size]]
            del order[:batch_size]
            batch, _, rewards = rollout(actor, shots, generator=generator, reward_mode='p3', auxiliary=True)
            stats = learner.update(batch)
            total += len(shots)
            step += 1
            window.extend(rewards)
            del window[:-256]
            if not stopped and step % INTERVAL:
                if step % 4 == 0:
                    record('training', None, stats)
                continue
            m = validate(actor, dev)
            checks.append(m)
            # The supervised baseline competes with every update. Never trade
            # away first exact hits or adjacent hits to raise a later score.
            if (m['first_exact'] >= baseline['first_exact'] and
                    m['within_one'] >= baseline['within_one'] and
                    m['score'] > best['score'] + .002):
                best, best_step, stale = m, step, 0
                save_policy(out/'best.pt', template, actor, step, best, hashes)
            else:
                stale += 1
            save_policy(out/'last.pt', template, actor, step, m, hashes)
            reason = 'stopped' if stopped else stop_reason(checks, stale, total / len(train))
            record(reason or 'training', m, stats)
            if reason:
                return


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('bundle', 'cache', 'out'):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.bundle, args.cache, args.out)
