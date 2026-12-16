"""CPU checks on the offline distillation path."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from rl.warm_data import _compact, prepare, trajectory


def _record():
    return NS(t_launch=1., t_cross=1.4, plan=dict(pos=[8.5, 0., .12], vel=[-20., 2., 2.],
                                                 spin_vec=[0., 0., 0.]))


def _scan(t, stamps, labels):
    n = len(stamps)
    return (t, 'lidar1', np.eye(4), NS(
        xyz=np.tile([8., .1, .4], (n, 1)), t_emit=t, timestamp=np.array(stamps),
        hit=np.ones(n, bool), entity=np.array(labels), ring=np.arange(n)))


def test_teacher_only_sees_delivered_positions_and_never_changes_inputs():
    rec = _record()
    frames = [_scan(.99, [.96], [6]), _scan(1.1, [.97, 1.04, 1.03], [6, 6, 8]),
              _scan(1.2, [1.14], [6]), _scan(1.4, [1.37], [6])]
    history = []

    def predict(path):
        history.append(np.asarray(path).copy())
        return np.linspace(.05, .95, 12)

    rows = prepare(rec, frames[::-1], NS(predict=predict))
    assert len(rows) == 3
    assert [r['dt'] for r in rows] == pytest.approx([0., .11, .1])
    assert [r['flight'] for r in rows] == [False, True, True]
    assert [r['raw'] for r in rows] == [0, 1, 1]
    assert rows[0]['scores'] is None and rows[1]['scores'].shape == (12,)
    assert rows[1]['ball'].tolist() == [1., 1., 0.]
    ball = trajectory(rec)
    ball.advance_to(1.2)
    np.testing.assert_allclose(history[0], [rec.plan['pos'], ball.state_at(1.04)[0]])
    np.testing.assert_allclose(history[1][:-1], history[0])
    np.testing.assert_allclose(history[1][-1], ball.state_at(1.14)[0])
    for _, _, _, frame in frames:
        frame.entity[:] = 8
    for row, other in zip(rows, prepare(rec, frames, None)):
        assert torch.equal(row['points'], other['points'])
        assert other['scores'] is None and not other['ball'].any()


def test_compaction_preserves_outside_ball_counts_without_exposing_them():
    t, key, transform, frame = _scan(1.2, [1.1, 1.12, 1.11], [6, 8, 6])
    frame.xyz[:, 0] = [9.8, 20., 6.]
    compact = _compact(frame, transform)
    assert len(compact.xyz) == 2
    row, = prepare(_record(), [(t, key, transform, compact)], None)
    assert row['raw'] == 2 and row['ball'].tolist() == [1.]
    before, = prepare(_record(), [(t, key, transform, frame)], None)
    torch.testing.assert_close(before['points'], row['points'])


def test_motion_labels_exclude_pre_kick_returns_and_stay_out_of_point_features():
    from tools.warm_continuous import motion_episode
    frames = [_scan(.99, [.94], [6]), _scan(1.02, [.98, 1.0001], [6,6]),
              _scan(1.1, [1.09], [8]), _scan(1.4, [1.38], [6])]
    rows = motion_episode(_record(), frames)
    assert [r['target'] for r in rows] == [-1, 0, 0]
    assert [r['moving_count'] for r in rows] == [0, 1, 0]
    for _, _, _, f in frames:
        f.entity[:] = 8
    changed = motion_episode(_record(), frames)
    assert all(r['target'] == -1 for r in changed)
    for a,b in zip(rows,changed):
        torch.testing.assert_close(a['points'], b['points'])
