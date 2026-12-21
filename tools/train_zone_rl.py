"""Small, isolated warm-start PPO / QR-SAC runs on causal ROI recordings."""
import argparse
import json
import math
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import new_run
from rl.zone_control import ZoneActor, file_digest, load_perception, rollout
from rl.zone_metrics import measure
from rl.zone_ppo import PPO
from rl.zone_qrsac import QRSAC
from tools.fit_early_zones import shot_keys


def load_split(paths, source, *, paired=False):
    episodes = []
    for path in paths:
        cache = torch.load(path, map_location='cpu', weights_only=True)
        if cache['source'] != source:
            raise ValueError('Mismatched supervised checkpoint')
        episodes.extend(cache['episodes'])
    if not episodes:
        raise ValueError('Missing captures')
    seen = {}
    pairs = set()
    targets = {}
    for episode in episodes:
        digest = episode['sha256']
        mode, key = episode.get('sensor_mode'), episode.get('shot_id')
        if paired and (mode not in ('empirical', 'kick_v2') or key is None):
            raise ValueError('Paired data requires explicit sensor mode and shot ID')
        if digest in seen and (not paired or seen[digest] != key):
            raise ValueError('Repeated capture')
        if paired:
            pair = (mode, tuple(key))
            if pair in pairs:
                raise ValueError('Repeated shot in the same sensor mode')
            pairs.add(pair)
            truth = episode.get('target')
            if truth is not None and truth >= 0 and targets.setdefault(tuple(key), truth) != truth:
                raise ValueError('Paired sensor views have different physical targets')
        seen[digest] = key
    if paired and len(pairs) != 2 * len({k for _, k in pairs}):
        raise ValueError('Missing sensor view in paired development shots')
    return episodes


def identity(episodes):
    ids = {s['sha256'] for s in episodes}
    ids.update(tuple(s['shot_id']) for s in episodes if 'shot_id' in s)
    return ids | shot_keys([Path(s['file']) for s in episodes if 'shot_id' not in s])


def crossing_labels(shots, pivot_z):
    """Read only training sidecars, checking the crossing against the physics zone."""
    from rk_sim.evaluate import Geometry
    count = 0
    for shot in shots:
        sidecar = Path(shot['file']).with_suffix('.json')
        if not sidecar.exists() or shot['target'] < 0:
            continue
        meta = json.loads(sidecar.read_text())
        if 'cross' not in meta:
            continue
        _, y, z = meta['cross']
        dz = z - pivot_z
        angle = math.degrees(math.atan2(y, dz))
        if (not math.isfinite(y) or not math.isfinite(dz) or
                Geometry.zone_of(angle) != shot['target'] + 1 or
                int(meta['zone']) != shot['target'] + 1):
            raise ValueError(f'Crossing inconsistent with zone or pivot: {sidecar}')
        shot['crossing_y_dz'] = (y, dz)
        count += 1
    return count


def command_score(metrics):
    """Development objective. Compare physical errors, not different reward scales."""
    m = metrics
    if not m['on'] or not m['n']:
        raise ValueError('No on-time commands in development set')
    # First MAE is in zones. A 10-point increase in prompt correction is
    # comparable to a 0.1-zone reduction. Rates are fractions, not percentages.
    return (-m['first_mae'] + .6*m['first_exact'] + .4*m['within_one']
            + .55*(m['corrected_next'] or 0.) + .45*(m['second_exact'] or 0.)
            + .3*(m['third_exact'] or 0.) + .5*m['scan_rate']
            - .05*m['changes'] - .15*m['big'])


def validation(actor, dev):
    # Always log a common classic return, including for new reward variants.
    _, cmds, scores = rollout(actor, dev)
    m = measure(dev, cmds)
    m.update(reward=sum(scores)/len(scores), score=command_score(m))
    return m


def run(args):
    out = args.out
    if out is None:
        out = new_run('experiments/학습', 'zone_' + args.algo)
    else:
        out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    source = file_digest(args.warm)
    train = load_split(args.train, source)
    dev = load_split(args.dev, source, paired=args.paired_dev)
    if identity(train) & identity(dev):
        raise ValueError('Overlapping training and validation episodes')
    net = load_perception(args.warm)
    detail_dim = 0
    if args.detail:
        from rl.zone_detail import DETAIL_DIM
        detail_dim = DETAIL_DIM
    actor = ZoneActor(net.direction, detail_dim, policy=args.policy)
    initial = validation(actor, dev)
    crossing = args.crossing_pivot_z is not None
    labeled = crossing_labels(train, args.crossing_pivot_z) if crossing else 0
    if args.ordinal:
        from rl.zone_ordinal import fit_ordinal
        # Keep policy, critic and rollout RNGs independent from fitting the prior.
        with torch.random.fork_rng(devices=[]):
            expert = fit_ordinal(net.direction, train, args.seed, epochs=args.ordinal_epochs,
                                 crossing=crossing)
        actor.attach_ordinal(expert, args.ordinal)
    if args.assisted:
        from rl.zone_assisted import AssistedQRSAC
        learner = AssistedQRSAC(actor, aux_steps=args.aux_steps, nll_weight=args.nll_weight,
                               utility_weight=args.utility_weight, expand_actions=args.expand_actions,
                               gamma=args.discount, second_weight=args.second_weight)
    else:
        learner = PPO(actor) if args.algo == 'ppo' else QRSAC(
            actor, expand_actions=args.expand_actions, gamma=args.discount)
    def save(name, step, metrics):
        state = dict(version=1, algo=args.algo, seed=args.seed, warm_sha256=source,
                     update=step, residual=actor.residual.state_dict(), dev=metrics,
                     detail_dim=detail_dim, policy=args.policy, reward_mode=args.reward, selection=args.selection,
                     assisted=args.assisted, expand_actions=args.expand_actions)
        if args.ordinal:
            state.update(ordinal=actor.ordinal.state_dict(), blend=args.ordinal)
        tmp = out / (name+'.tmp')
        torch.save(state, tmp)
        tmp.replace(out / (name+'.pt'))
    base = validation(actor, dev) if args.ordinal else initial
    if args.ordinal:
        save('calibrated', 0, base)
    best = None
    total = transitions = 0
    order = []
    print(out, 'warm', base, flush=True)
    with (out/'progress.jsonl').open('x') as log:
        for step in range(1, args.steps + 1):
            if len(order) < args.batch:
                ids = list(range(len(train)))
                rng.shuffle(ids)
                order.extend(ids)
            shots = [train[i] for i in order[:args.batch]]
            del order[:args.batch]
            batch, _, scores = rollout(actor, shots, generator=gen, reward_mode=args.reward,
                                       auxiliary=args.assisted or args.expand_actions)
            if batch is None:
                raise ValueError('No commands in batch')
            stats = learner.update(batch)
            total += len(shots)
            transitions += len(batch['action'])
            row = dict(step=step, shots=total, transitions=transitions,
                       train_reward=sum(scores)/len(scores), **stats)
            if step % 12 == 0 or step == args.steps:
                m = validation(actor, dev)
                row['dev'] = m
                metric = 'score' if args.selection == 'command' else 'reward'
                if best is None or m[metric] > best[metric]:
                    best = dict(m, step=step)
                    save('best', step, m)
                print(step, total, round(m['reward'], 3), m['first_exact'], m['within_one'], flush=True)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
    save('last', step, m)
    meta = dict(crossing_labels=labeled, warm=initial, before_rl=base, selected=best, final=m, transitions=transitions, shots=total,
                arguments=vars(args), source=source, train_n=len(train), dev_n=len(dev))
    (out/'metrics.json').write_text(json.dumps(meta, default=str, indent=2, allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('algo', choices=['ppo','qrsac'])
    p.add_argument('warm', type=Path)
    p.add_argument('--train', type=Path, nargs='+', required=True)
    p.add_argument('--dev', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--steps', type=int, default=96)
    p.add_argument('--paired-dev', action='store_true',
                   help='Keep both sensor views of a validation shot even if their point tensors match')
    p.add_argument('--reward', choices=['classic', 'correction', 'responsive'], default='classic')
    p.add_argument('--selection', choices=['return', 'command'], default='return')
    p.add_argument('--policy', choices=['standard', 'evidence'], default='standard')
    p.add_argument('--ordinal', type=float, default=0., help='Frozen auxiliary ordinal prior blend')
    p.add_argument('--crossing-pivot-z', type=float,
                   help='Use physical crossing labels at this pivot Z in metres, training only')
    p.add_argument('--ordinal-epochs', type=int, default=28)
    p.add_argument('--detail', action='store_true', help='Extra causal ball features for QR-SAC')
    p.add_argument('--expand-actions', action='store_true',
                   help='Score all early actions under the fixed sensor replay assumption')
    p.add_argument('--assisted', action='store_true', help='QR-SAC with additional immediate utility training')
    p.add_argument('--discount', type=float, default=.98,
                   help='QR-SAC discount per delivered scan (0 to 1)')
    p.add_argument('--second-weight', type=float, default=3.,
                   help='Relative supervision weight on the scan following first motion')
    p.add_argument('--aux-steps', type=int, default=3)
    p.add_argument('--nll-weight', type=float, default=.35)
    p.add_argument('--utility-weight', type=float, default=1.)
    args = p.parse_args()
    if not 0. <= args.ordinal <= 1. or (args.ordinal and not args.detail) or args.ordinal_epochs < 1:
        p.error('--ordinal must be in [0, 1] and requires --detail and positive epochs')
    if (args.assisted or args.detail or args.expand_actions) and args.algo != 'qrsac':
        p.error('Auxiliary training is only available for QR-SAC')
    if args.crossing_pivot_z is not None and (not args.ordinal or not math.isfinite(args.crossing_pivot_z)):
        p.error('Physical crossing supervision needs a finite pivot and --ordinal')
    if not 0 <= args.discount <= 1 or (args.algo != 'qrsac' and args.discount != .98):
        p.error('--discount must be between zero and one and only applies to QR-SAC')
    if (not math.isfinite(args.second_weight) or args.second_weight < 0 or
            (not args.assisted and args.second_weight != 3.)):
        p.error('--second-weight requires a finite nonnegative weight and --assisted')
    if args.batch <= 0 or args.steps <= 0:
        p.error('Expected positive batch size and step count')
    torch.set_num_threads(1)
    run(args)
