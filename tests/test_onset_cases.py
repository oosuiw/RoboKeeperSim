from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools import capture_onset_cases as capture, compare_onset_cases as compare


@pytest.mark.parametrize('foot,other', [('left', 'right'), ('right', 'left')])
def test_schedule_pairs_same_and_opposite_misses(foot, other):
    for case, fake in [('feint', foot), ('switch', other)]:
        cfg = capture.options(case, foot)
        assert cfg['kicker_feint_foot'] == fake
        assert cfg['feint_clearance'] == .25
        assert cfg['kicker_foot'] == foot
        assert cfg['feint_rate'] == 1.
    assert capture.options('solo', foot)['solo_rate'] == 1.
    assert not capture.options('fixed', foot)['vary_onset']


def test_pairing_checks_physics_and_launch():
    def meta(foot):
        return dict(case='direct', seed=5, index=0, zone=6, cross=[0., .1, .6], speed=24.,
                    launch=1.5, spin='straight', foot=foot, kicker=dict(foot=foot))
    a, b = meta('left'), meta('right')
    assert compare.check_pairs([a, b]) == 1
    with pytest.raises(ValueError, match='Incomplete'):
        compare.check_pairs([a])
    with pytest.raises(ValueError, match='Duplicate'):
        compare.check_pairs([a, a])
    with pytest.raises(ValueError, match='launch'):
        compare.check_pairs([a, dict(b, launch=1.55)])


def test_only_visible_post_launch_roi_ball_points_establish_onset(monkeypatch):
    rec = SimpleNamespace(t_launch=1., t_cross=1.2, gt_zone=9)
    points = torch.zeros(2, 13)
    monkeypatch.setattr(capture, 'observe', lambda *_: (points, np.array([0, 1])))
    frame = SimpleNamespace(hit=np.ones(3, dtype=bool), entity=np.array([6, 3, 6]),
                            timestamp=np.array([1.04, 1.01, 1.01]))
    rows = capture.capture(rec, [(t, 'lidar1', None, frame) for t in [1.02, 1.05, 1.22]])
    assert [(r['target'], r['moving_count']) for r in rows] == [(-1, 0), (8, 1)]
    assert rows[-1]['points'] is points


def test_no_teacher_labels_or_future_scans_in_replay(monkeypatch):
    calls = []

    def predict(net, points, hidden, started, interval):
        calls.append((points.item(), hidden, started, round(interval, 3)))
        return (8 if points.item() > 0 else 0), len(calls)

    monkeypatch.setattr(compare, 'predict_command', predict)
    episode = [dict(ms=t, points=torch.tensor(i), moving_count=int(i > 0))
               for i, t in enumerate([-10., 45., 95.])]
    scored = compare.replay(None, episode, dict(index=1, zone=8))
    assert scored['learned']['first_correct']
    assert calls == [(0, None, False, .05), (1, 1, False, .055), (2, 2, True, .05)]


def test_balanced_capture_is_opt_in_and_validates_before_gpu_setup(tmp_path, monkeypatch):
    invoked = []

    def fake_samples(seed, shots, *, shot_options, prepare):
        invoked.append((seed, shots, shot_options, prepare))
        return iter(())

    monkeypatch.setattr(capture, 'samples', fake_samples)
    with pytest.raises(ValueError, match='multiple of 12'):
        capture.record(tmp_path, 'direct', 'left', 1, 11, balanced=True)
    assert not invoked
    capture.record(tmp_path, 'direct', 'left', 2, 12, balanced=True)
    capture.record(tmp_path, 'direct', 'right', 3, 4)
    assert invoked[0][3].keywords['protocol'] == 'balanced'
    assert invoked[0][2]['kicker_foot'] == 'left'
    assert invoked[1][3] is None


def test_entity_labels_and_acquisition_times_are_offline_only():
    rec = SimpleNamespace(t_launch=1., t_cross=1.5, gt_zone=7)
    f = SimpleNamespace(xyz=np.array([[8., .05, .16], [8.35, .1, .4]]), t_emit=1.08,
                        t_start=1., ring=np.array([1, 2]), timestamp=np.array([1.05, 1.051]),
                        hit=np.ones(2, dtype=bool), entity=np.array([6, 8]))
    row = capture.capture(rec, [(1.08, 'lidar1', np.eye(4), f)])[0]
    assert row['entity'].tolist() == [6, 8]
    assert row['stamp_ms'].tolist() == pytest.approx([50., 51.])
    f.entity[:] = 8
    other = capture.capture(rec, [(1.08, 'lidar1', np.eye(4), f)])[0]
    torch.testing.assert_close(row['points'], other['points'])
    assert row['moving_count'] == 1 and other['moving_count'] == 0


def test_repeated_feints_have_distinct_pairs_and_accept_legacy_capture():
    def meta(foot, count=None):
        kicker = dict(foot=foot, feint=True)
        if count is not None:
            kicker['feint_count'] = count
        return dict(case='switch', seed=42, index=0, foot=foot, kicker=kicker,
                    zone=3, cross=[0., 1., .3], speed=23., spin='straight', launch=2.)
    assert compare.check_pairs([meta('left'), meta('right', 1),
                                meta('left', 3), meta('right', 3)]) == 2
    with pytest.raises(ValueError, match='Incomplete'):
        compare.check_pairs([meta('left', 2), meta('right', 3)])


def test_feint_count_validation_precedes_capture(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(capture, 'samples', lambda *a, **kw: calls.append(kw) or iter(()))
    with pytest.raises(ValueError, match='positive integer'):
        capture.record(tmp_path, 'feint', 'right', 1, 1, feint_count=0)
    with pytest.raises(ValueError, match='require'):
        capture.record(tmp_path, 'direct', 'right', 1, 1, feint_count=2)
    assert not calls
    capture.record(tmp_path, 'switch', 'right', 1, 1, feint_count=3)
    assert calls[0]['shot_options']['feint_count'] == 3
