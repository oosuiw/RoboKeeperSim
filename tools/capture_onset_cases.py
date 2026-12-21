"""Record causal ROI streams for supervised learning and paired kick tests."""
import argparse
import json
import os
from functools import partial
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rk_sim.response_mode import response_mode
from rl.p2_input import observe
from rl.scan_data import samples


def options(case, foot):
    fake = case in ('feint', 'switch')
    result = dict(vary_onset=case != 'fixed', kicker=case != 'solo',
                  kicker_foot=foot, solo_rate=float(case == 'solo'),
                  long_hold_rate=0., feint_rate=float(fake))
    if fake:
        other = 'left' if foot == 'right' else 'right'
        result.update(kicker_feint_foot=other if case == 'switch' else foot,
                      feint_clearance=.25)
    return result


def capture(rec, frames):
    rows = []
    moved = False
    for t, key, transform, frame in frames:
        if t >= rec.t_cross:
            break
        x, idx = observe(frame, transform, key)
        stamp = frame.timestamp.ravel()[idx]
        ball = (frame.entity.ravel()[idx] == 6) & frame.hit.ravel()[idx]
        moving = ball & (stamp > rec.t_launch) & (stamp <= t)
        moved = moved or bool(moving.any())
        labels = torch.zeros(len(x))
        labels[:len(idx)] = torch.from_numpy(ball)
        # Supervision and acquisition times are stored separately from model inputs.
        entities = torch.zeros(len(x), dtype=torch.long)
        entities[:len(idx)] = torch.as_tensor(frame.entity.ravel()[idx].astype('int64'))
        start = getattr(frame, 't_start', None)
        rows.append(dict(points=x, labels=labels, entity=entities, moving_count=int(moving.sum()),
                         start_ms=None if start is None else 1000.*float(start-rec.t_launch),
                         stamp_ms=torch.as_tensor(1000.*(stamp-rec.t_launch), dtype=torch.float64),
                         target=int(rec.gt_zone)-1 if moved else -1,
                         ms=1000.*float(t-rec.t_launch), sensor=key,
                         acquired=[1000.*float(a-rec.t_launch) for a in stamp[moving]]))
    return rows


def record(directory, case, foot, seed, shots, *, balanced=False, window_delivery=False, feint_count=1):
    if type(feint_count) is not int or feint_count < 1:
        raise ValueError('feint_count must be a positive integer')
    if feint_count > 1 and case not in ('feint', 'switch'):
        raise ValueError('Repeated feints require feint or switch')
    if shots < 1:
        raise ValueError('Expected at least one shot')
    if balanced and shots % 12:
        raise ValueError('Balanced capture requires a multiple of 12 shots')
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f'{case}_{foot}_{seed}'
    if feint_count > 1:
        prefix = f'{case}{feint_count}_{foot}_{seed}'
    opts = options(case, foot)
    if case in ('feint', 'switch'):
        opts['feint_count'] = feint_count
    prepare = None
    if balanced:
        from tools.eval_early import prepare_validation
        prepare = partial(prepare_validation, protocol='balanced')
    kwargs = {'window_delivery': True} if window_delivery else {}
    for i, (rec, frames) in enumerate(samples(seed, shots, shot_options=opts, prepare=prepare, **kwargs)):
        kicker = rec.plan.get('kicker', {})
        if case != 'solo' and kicker.get('foot') != foot:
            raise ValueError(f'Unexpected kicking foot {kicker}')
        if case == 'solo' and kicker:
            raise ValueError('Unexpected kicker in solo test')
        if case in ('feint', 'switch') and not kicker.get('feint'):
            raise ValueError(f'Feint did not occur {kicker}')
        if (case in ('feint', 'switch') and
                (kicker.get('feint_count', 1) != feint_count or
                 kicker.get('feint_foot') != opts['kicker_feint_foot'] or
                 kicker.get('feint_clearance') != opts['feint_clearance'])):
            raise ValueError(f'Unexpected feint foot {kicker}')
        rows = capture(rec, frames)
        path = directory / f'{prefix}_{i:03}.pt'
        if path.exists() or path.with_suffix('.json').exists():
            raise FileExistsError(path)
        meta = dict(ball_response=response_mode(dict(empirical_ball=True)),
                    case=case, balanced=balanced, window_delivery=window_delivery, foot=foot if kicker else None, seed=seed, index=i,
                    zone=int(rec.gt_zone), kicker=kicker, speed=rec.plan['speed'],
                    spin=rec.plan['spin_type'], cross=rec.plan['cross'], launch=float(rec.t_launch))
        path.with_suffix('.json').write_text(json.dumps(meta, ensure_ascii=False))
        tmp = path.with_suffix('.tmp')
        torch.save(rows, tmp)
        tmp.replace(path)
        print(path.stem, next((r['moving_count'] for r in rows if r['moving_count']), 0), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path)
    parser.add_argument('case', choices=['direct', 'feint', 'switch', 'fixed', 'solo'])
    parser.add_argument('foot', choices=['left', 'right'])
    parser.add_argument('seed', type=int)
    parser.add_argument('shots', type=int)
    parser.add_argument('--feint-count', type=int, default=1,
                        help='Number of misses before the real shot for feint or switch')
    parser.add_argument('--balanced', action='store_true', help='Sample equal counts per physical crossing zone')
    parser.add_argument('--window-delivery', action='store_true',
                        help='Local simulation only: deliver after the final valid Airy beam')
    parser.add_argument('--ball-response', choices=['raycast', 'empirical', 'kick_v2', 'kick_v3'],
                        help='Select the simulator return model for this process')
    args = parser.parse_args()
    if args.ball_response:
        os.environ['RKSIM_BALL_RESPONSE'] = args.ball_response
    args.output = output_path(args.output, 'capture_onset_cases', 'shots', group='experiments/학습')
    torch.set_num_threads(1)
    record(args.output, args.case, args.foot, args.seed, args.shots, balanced=args.balanced,
           window_delivery=args.window_delivery, feint_count=args.feint_count)
