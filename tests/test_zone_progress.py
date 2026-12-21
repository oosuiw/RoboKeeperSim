"""Early scores, actual command timing, paired uncertainty and input checks."""
from types import SimpleNamespace

import pytest

pytest.importorskip('torch')
from tools.eval_early import _result
from tools.eval_zone_progress import episodes, grouped, paired, score_shot


def score(actions, zone=4, first=1):
    record = SimpleNamespace(id=0, gt_zone=zone, t_launch=.05)
    return score_shot(_result(record, actions, [i*.05 for i in range(len(actions))], first))


@pytest.mark.parametrize('zone,command', [(1, 2), (4, 3), (4, 5), (12, 11)])
def test_adjacent_credit_ends_before_third_scan(zone, command):
    stats = score([0, command, command, command, zone], zone)
    assert stats['first_exact'] == stats['second_exact'] == stats['third_exact'] == (0, 1)
    assert stats['first_within_one'] == stats['second_within_one'] == (1, 1)
    assert stats['first_score'] == (.5, 1)
    assert stats['second_score'] == (.25, 1)
    assert stats['third_plus_exact'] == (1, 2)
    assert stats['changes'] == (1, 1)


def test_no_credit_for_silence_wraparound_or_premature_guess():
    for actions, reason in [([1, 1, 1, 1], 'early'), ([0, 0, 1, 1], 'late'),
                            ([0, 0, 0, 0], 'missing')]:
        stats = score(actions, zone=1)
        assert stats[reason] == (1, 1)
        assert stats['first_exact'] == stats['first_score'] == stats['first_within_one'] == (0, 1)
        for metric in ('second_score', 'second_within_one', 'third_exact', 'third_plus_exact'):
            assert stats[metric] == (int(reason != 'missing'), 1)
    assert score([0, 12], zone=1)['first_score'] == (0, 1)
    assert score([0, 2], zone=4)['first_score'] == (0, 1)
    assert score([0, 7], zone=6)['first_opposite'] == (1, 1)
    assert score([0, 7], zone=6)['first_score'] == (.5, 1)
    assert score([0, 4, 4, 4])['first_score'] == (1, 1)


def test_unobservable_and_truncated_shots_preserve_denominators():
    no_onset = score([0, 0], first=None)
    assert no_onset['no_onset'] == (1, 1) and no_onset['on_time'] == (0, 1)
    assert no_onset['first_exact'] == (0, 1)
    for row in (no_onset, score([0, 4])):
        assert row['second_score'] == row['third_exact'] == row['third_plus_exact'] == (0, 0)


def test_macro_weights_zones_equally_and_resamples_matching_feet_together():
    shots = []
    for i, zone in enumerate([1, 1, 9]):
        scores = dict(base=score([0, 3, 3, 3], zone), new=score([0, 1, 1, 1], zone))
        meta = dict(zone=zone, seed=88, index=i//2, foot=['left', 'right', 'left'][i], case='feint')
        shots.append(dict(file=f'e{i}', scores=scores, points=i+1, meta=meta))
    groups = grouped(shots, ['base', 'new'])
    assert groups['sparse']['new']['shots'] == 2
    assert groups['one_point']['new']['shots'] == 1
    assert groups['case/feint']['new']['shots'] == 3
    assert groups['foot/left']['new']['shots'] == 2
    assert groups['case/feint/right']['new']['shots'] == 1
    assert groups['zone/9']['new']['first_exact']['total'] == 0
    assert groups['all']['new']['first_exact']['mean'] == pytest.approx(2/3)
    assert groups['all']['new']['macro']['first_exact'] == dict(zones=2, mean=.5)
    pair = paired(shots, 'base', 'new', 100)
    assert pair['clusters'] == 2
    delta = pair['metrics']['first_exact']
    assert delta['increased'] == 2 and delta['decreased'] == 0
    assert delta['delta'] == pytest.approx(2/3)
    assert delta['ci95'] == [0., 1.]
    assert paired(shots[:2], 'base', 'new', 100)['metrics']['first_exact']['ci95'] is None


def test_mix_file_and_directory_but_avoid_double_counting(tmp_path):
    folder = tmp_path/'dir'
    folder.mkdir()
    first = folder/'a.pt'
    other = tmp_path/'b.pt'
    for path in [first, other]:
        path.touch()
        path.with_suffix('.json').touch()
    assert episodes([folder, other]) == [first, other]
    with pytest.raises(ValueError, match='duplicate'):
        episodes([folder, first])
    with pytest.raises(ValueError, match='sidecar'):
        episodes([tmp_path/'missing.pt'])
