"""Score 0-based zone commands against the first moving ROI scan.

All rates are fractions. A missing denominator gives None, never a free zero.
Scan counts work on all recordings. New caches also preserve delivery times.
"""
from math import isfinite
from operator import index
from statistics import median


CORRECTION_CAP = 4


def _rate(total, n):
    return total / n if n else None


def episode_rows(shots, commands):
    """Return one row per encoded shot, retaining stable IDs for paired analysis.

    Commands begin at the gate's start scan and continue through the last scan.
    Only on-time first errors enter the correction cohort. A quiet episode has
    target -1 and first == the number of scans, even if a false alarm occurred.
    """
    records = []
    for shot, actions in zip(shots, commands, strict=True):
        size = len(shot['features'])
        first, start, target = (index(shot[k]) for k in ('first', 'start', 'target'))
        if (not 0 <= start <= size or not 0 <= first <= size or
                not -1 <= target < 12 or (target == -1) != (first == size)):
            raise ValueError('Invalid movement index, gate index, or physical zone')
        a = [index(x) for x in actions]
        minimum = -1 if shot.get('allow_silence') else 0
        if len(a) != size - start or any(x < minimum or x >= 12 for x in a) or (a and a[0] < 0):
            raise ValueError('Expected one zero-based command per scan after gate opens')
        if target == -1:
            status = 'false' if a else 'quiet'
        elif not a:
            status = 'miss'
        elif start == first:
            status = 'on'
        else:
            status = 'early' if start < first else 'late'

        error = abs(a[0] - target) if status == 'on' else None
        wrong = error is not None and error > 0
        delay = next((i for i, z in enumerate(a) if z == target), None) if wrong else None
        times = shot.get('times_ms')
        delay_ms = None
        if times is not None:
            if (len(times) != size or not all(isfinite(t) for t in times)
                    or any(b < a for a, b in zip(times, times[1:]))):
                raise ValueError('Expected one ordered, finite delivery time per scan')
            if delay is not None:
                delay_ms = times[start + delay] - times[start]
        # Stabilization counts transitions only after an observable moving ball.
        # The command travel budget includes premature movements too.
        flight = a[max(0, first-start):]
        issued = [x for x in a if x >= 0]
        changes = [abs(y-x) for x, y in zip(issued, issued[1:])]
        held = [x for x, y in zip(flight, flight[1:]) if x == y and x >= 0]
        right = flight[:-1].count(target)
        stayed = held.count(target)

        def hit(offset):
            t = first + offset
            if t >= size:
                return None
            return t >= start and a[t-start] == target

        records.append(dict(
            file=shot.get('file'), sha256=shot.get('sha256'), status=status,
            target=target, first=first, start=start, size=size, first_error=error,
            first_exact=error == 0, within_one=error is not None and error <= 1,
            second_exact=hit(1), third_exact=hit(2), wrong=wrong,
            delay=delay, delay_ms=delay_ms, correct=flight.count(target), scans=size-first,
            right_steps=right, wrong_steps=max(0, len(flight)-1)-right,
            held_right=stayed, held_wrong=len(held)-stayed,
            reversals=sum(x == z and x != y for x, y, z in zip(issued, issued[1:], issued[2:])),
            changes=sum(d > 0 for d in changes), big=sum(d >= 3 for d in changes),
            travel=sum(changes)))
    return records


def _corrections(errors):
    """Count short/never-corrected shots as failures, never drop them."""
    n = len(errors)
    delays = [r['delay'] for r in errors]
    capped = [min(CORRECTION_CAP, d) if d is not None else CORRECTION_CAP for d in delays]
    # Report a successful-corrections median alongside never_corrected and
    # the capped scan count. Do not assign imaginary times to missing frames.
    elapsed = [r['delay_ms'] for r in errors if r.get('delay_ms') is not None]
    return dict(timed_corrections=len(elapsed),
                corrected_median_ms=median(elapsed) if elapsed else None,
                wrong=n, wrong_short=sum(r['scans'] < 3 for r in errors),
                never_corrected=delays.count(None),
                corrected_next=_rate(delays.count(1), n),
                corrected_within_two=_rate(delays.count(1) + delays.count(2), n),
                correction_scans=_rate(sum(capped), n))


def summarize(rows):
    """First hit rates count every kick, MAE requires an on-time first command.

    Later scan rates drop absent scans but count silence as failure. Correction
    delays are capped at 4, including misses through the end of a short flight.
    stay_exact and wrong_hold condition on the previous post-motion command.
    changes, big (>=3 zones) and travel are means per kick including misses.
    """
    kicks = [r for r in rows if r['target'] >= 0]
    n = len(kicks)

    def total(name):
        return sum(r[name] for r in kicks)

    counts = {s: sum(r['status'] == s for r in rows)
              for s in ('on', 'early', 'late', 'miss', 'false')}
    result = dict(n=n, quiet_cases=len(rows)-n, **counts,
                  first_mae=_rate(sum(r['first_error'] for r in kicks if r['status'] == 'on'),
                                  counts['on']),
                  first_exact=_rate(total('first_exact'), n),
                  within_one=_rate(total('within_one'), n),
                  scan_rate=_rate(total('correct'), total('scans')),
                  stay_exact=_rate(total('held_right'), total('right_steps')),
                  wrong_hold=_rate(total('held_wrong'), total('wrong_steps')),
                  **{k: _rate(total(k), n) for k in ('changes', 'big', 'travel', 'reversals')},
                  **_corrections([r for r in kicks if r['wrong']]))
    for k in ('second', 'third'):
        hits = [r[k+'_exact'] for r in kicks if r[k+'_exact'] is not None]
        result[k+'_n'] = len(hits)
        result[k+'_exact'] = _rate(sum(hits), len(hits))
    return result


def measure(shots, commands):
    """Score the commands returned by rl.zone_control.rollout."""
    return summarize(episode_rows(shots, commands))


def paired_corrections(baseline_rows, candidate_rows):
    """Compare first-error recovery on the same recordings both got wrong.

    Align by capture hash (file path fallback). Reject differing sample sets,
    changed labels, and duplicates. Also report cohort changes so a policy
    fixing a formerly wrong first guess is visible outside the intersection.
    """
    def by_id(rows):
        result = {}
        for row in rows:
            key = row['sha256'] or row['file']
            if not key or key in result:
                raise ValueError('Paired evaluation requires unique recording IDs')
            result[key] = row
        return result

    baseline, candidate = by_id(baseline_rows), by_id(candidate_rows)
    if baseline.keys() != candidate.keys():
        raise ValueError('Different recordings in paired evaluation')
    for key in baseline:
        if any(baseline[key][k] != candidate[key][k] for k in ('target', 'first', 'size')):
            raise ValueError('Different ground truth or scan sequence for the same recording')
    a = {k for k, row in baseline.items() if row['wrong']}
    b = {k for k, row in candidate.items() if row['wrong']}
    common = a & b
    on = [k for k in baseline if baseline[k]['status'] == candidate[k]['status'] == 'on']
    return dict(common_on=len(on),
                baseline_mae=_rate(sum(baseline[k]['first_error'] for k in on), len(on)),
                candidate_mae=_rate(sum(candidate[k]['first_error'] for k in on), len(on)),
                common_wrong=len(common), baseline_only_wrong=len(a-b), candidate_only_wrong=len(b-a),
                baseline=_corrections([baseline[k] for k in common]),
                candidate=_corrections([candidate[k] for k in common]))
