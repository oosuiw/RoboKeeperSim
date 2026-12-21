"""Map live simulator records onto the shared training monitor's data fields."""
from statistics import mean


def shot_row(row):
    # Keep early/late/missing starts in the denominator. Scan scoring begins
    # at physical P3 and drops premature commands, matching zone_metrics.
    cmds, target = row['commands'], row['zone']
    offset = row['motion'] + 1 - row['start']
    issued = [a for a in cmds if a]
    return dict(total=row['shot'], reward=row['reward'],
                first_correct=row['status'] == 'on' and cmds[:1] == [target],
                scan_count=max(0, len(cmds)-offset),
                scan_correct=cmds[max(0, offset):].count(target),
                changes=sum(a != b for a, b in zip(issued, issued[1:])),
                onset_reward=row.get('onset_reward'),
                direction_reward=row['reward'] if row.get('use_direction') else None,
                feint=row['feint'], early=row['status'] in ('early', 'false'))


def validation(m, at, config):
    return dict(simulated_motor=True, protocol='balanced', seed=config['validation_seed'],
                reward_version=config['reward'], trained_shots=at,
                shots=m['n'], correct=round(m['first_exact']*m['n']),
                scan_accuracy=m['scan_rate'], mean_reward=m['reward'],
                changes_per_shot=m['changes'], on_time=m['on'],
                early=m['early'], late=m['late'], missing=m['miss'],
                onset_reward=m.get('onset_reward'), direction_reward=m.get('direction_reward'),
                quiet_trials=m.get('quiet_trials', 0), quiet_failures=m.get('quiet_failures', 0),
                long_wait_failures=m.get('long_wait_failures', 0), score=m['score'])


def adapt(config, status, shots, progress, validation_progress):
    rows = [shot_row(s) for s in shots]
    checks = [validation(r['dev'], r['validation_at'], config)
              for r in progress if r.get('dev') is not None]
    best = {}
    if status.get('best'):
        best = validation(status['best'], status.get('best_at', status['best_step'] * config['batch']), config)
    state = status.get('status', 'starting')
    state = {'plateau':'converged', 'failed':'error', 'no_improvement':'stalled'}.get(state, state)
    total = status.get('shots', 0)
    stats = dict(algorithm='QR-SAC', state=state, time=status.get('time', ''),
                 shots=total, count=total, workers=status.get('workers', 1), updates=status.get('step', 0),
                 batch_size=status.get('batch', config['batch']),
                 collected=status.get('collected', 0), rate=status.get('shots_per_second'),
                 benchmark=status.get('benchmark', {}), worker_limit=status.get('worker_limit', 1),
                 reductions=status.get('reductions', 0), stale=status.get('stale', 0),
                 patience=config['patience'], minimum=config['interval'] * 6)
    if state in ('training','tuning','resizing','validating') and status.get('validation_at') is not None:
        stats['checking'] = (validation_progress.get('done', 0), config['validation_shots'])
        if validation_progress.get('quiet_count'):
            stats['quiet_progress'] = (validation_progress['quiet_done'], validation_progress['quiet_count'])
    recent = rows[-100:]
    stats['feints'] = sum(s['feint'] for s in recent)
    stats['false_feints'] = sum(s['feint'] and s['early'] for s in recent)
    if config.get('joint'):
        latest = shots[-100:]
        learn = [r for r in latest if r['use_direction']]
        stats.update(joint=True, rejected=sum(r.get('rejected', 0) for r in latest),
                     revoked=sum(r.get('revoked', 0) for r in latest), gate_updates=status.get('step', 0),
                     direction_updates=status.get('direction_updates', 0),
                     direction_shots=status.get('direction_shots', 0),
                     gate_mean=mean(r['onset_reward'] for r in latest) if latest else None,
                     direction_mean=mean(r['reward'] for r in learn) if learn else None)
    tail = checks[-stats['patience']:]
    mid = len(tail)//2

    def drift(key):
        return abs(mean(s[key] for s in tail[:mid])-mean(s[key] for s in tail[mid:]))
    stats['stable'] = (len(tail) == stats['patience'] and drift('mean_reward') <= .5
                       and drift('correct') / tail[-1]['shots'] <= .01 and drift('score') <= .035)
    return stats, rows, checks, best
