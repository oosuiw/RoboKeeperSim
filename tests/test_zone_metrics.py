import pytest

from rl.zone_metrics import episode_rows, measure, paired_corrections


def shot(name, size=4, target=3, start=0, first=0):
    return dict(file=name, sha256='id'+name, features=range(size),
                target=target, start=start, first=first)


def test_gate_failures_and_later_scans_have_distinct_denominators():
    shots = [shot('a', start=1, first=1), shot('b', start=0, first=1),
             shot('c', start=2), shot('d', start=4), shot('e', size=1),
             shot('f', target=-1, first=4), shot('g', target=-1, first=4, start=4)]
    m = measure(shots, [[3, 3, 3], [3]*4, [3, 3], [], [4], [3]*4, []])
    assert (m['n'], m['on'], m['early'], m['late'], m['miss']) == (5, 2, 1, 1, 1)
    assert (m['quiet_cases'], m['false']) == (2, 1)
    assert (m['first_mae'], m['first_exact'], m['within_one']) == (.5, .2, .4)
    assert (m['second_n'], m['third_n']) == (4, 4)
    assert (m['second_exact'], m['third_exact']) == (.5, .75)
    assert m['scan_rate'] == pytest.approx(8/15)
    assert m['wrong'] == m['wrong_short'] == m['never_corrected'] == 1
    assert m['corrected_next'] == m['corrected_within_two'] == 0
    assert m['correction_scans'] == 4


def test_stability_and_travel_ignore_empty_and_pre_motion_hold():
    shots = [shot('a', size=6), shot('b', size=3, first=1), shot('c', start=4)]
    m = measure(shots, [[2, 2, 3, 3, 0, 3], [11, 11, 3], []])
    assert m['stay_exact'] == .5
    assert m['wrong_hold'] == .25
    assert m['changes'] == pytest.approx(4/3)
    assert m['big'] == 1
    assert m['travel'] == 5
    assert m['corrected_next'] == 0
    assert m['corrected_within_two'] == 1
    assert m['correction_scans'] == 2


def test_unresolved_and_late_corrections_do_not_improve_delay_score():
    shots = [shot(str(i), size=6) for i in range(4)]
    m = measure(shots, [[2, 3, 2, 2, 2, 2], [1, 2, 3, 3, 3, 3],
                        [1, 1, 1, 1, 1, 3], [2]*6])
    assert m['wrong'] == 4 and m['never_corrected'] == 1
    assert m['corrected_next'] == .25 and m['corrected_within_two'] == .5
    assert m['correction_scans'] == (1 + 2 + 4 + 4)/4


def test_no_kick_no_transition_and_undefined_rates():
    for shots, cmds in [([], []), ([shot('quiet', first=4, start=4, target=-1)], [[]])]:
        m = measure(shots, cmds)
        assert m['n'] == m['wrong'] == m['false'] == 0
        assert all(m[k] is None for k in ('first_mae', 'first_exact', 'within_one',
                                          'stay_exact', 'wrong_hold', 'correction_scans',
                                          'corrected_next', 'second_exact', 'travel'))
    m = measure([shot('a', size=1, target=0)], [[11]])
    assert m['first_mae'] == 11 and m['within_one'] == 0
    assert m['stay_exact'] is None and m['wrong_hold'] is None


def test_same_error_cohort_alignment_and_crossover_counts():
    shots = [shot(str(i)) for i in range(3)]
    baseline = episode_rows(shots, [[4, 4, 3, 3], [2, 2, 2, 2], [3, 3, 3, 3]])
    candidate = episode_rows(shots[::-1], [[1, 2, 3, 3], [3, 3, 3, 3], [4, 3, 3, 3]])
    comparison = paired_corrections(baseline, candidate)
    assert comparison['common_wrong'] == 1
    assert comparison['baseline_only_wrong'] == comparison['candidate_only_wrong'] == 1
    assert comparison['baseline']['corrected_next'] == 0
    assert comparison['candidate']['corrected_next'] == 1
    assert comparison['baseline']['correction_scans'] == 2
    assert comparison['candidate']['correction_scans'] == 1
    with pytest.raises(ValueError, match='unique'):
        paired_corrections(baseline*2, candidate)
    with pytest.raises(ValueError, match='Different recordings'):
        paired_corrections(baseline, candidate[:-1])
    candidate[0]['target'] = 5
    with pytest.raises(ValueError, match='ground truth'):
        paired_corrections(baseline, candidate)


@pytest.mark.parametrize('cmd', [[], [[0, 1]], [[2, 3, -1, 2]], [[12]*4]])
def test_bad_command_log_rejected(cmd):
    with pytest.raises(ValueError):
        measure([shot('a')], cmd)


def test_actual_delivery_delay_and_gate_cohort():
    shots = [dict(shot(name), times_ms=[-5., 33., 98., 150.]) for name in ('a', 'b', 'c')]
    old = [[5, 2, 3, 3], [4]*4, [3]*4]
    new = [[2, 3, 3, 3], [4]*4, [3]*3]
    a = episode_rows(shots, old)
    shots[-1]['start'] = 1
    b = episode_rows(shots, new)
    m = paired_corrections(a, b)
    assert m['common_on'] == 2 and m['common_wrong'] == 2
    assert m['baseline_mae'] == 1.5 and m['candidate_mae'] == 1.
    assert m['baseline']['corrected_median_ms'] == 103.
    assert m['candidate']['corrected_median_ms'] == 38.
    assert m['candidate']['timed_corrections'] == m['candidate']['never_corrected'] == 1
    shots[0]['times_ms'][1] = -10.
    with pytest.raises(ValueError, match='delivery time'):
        episode_rows(shots, new)
