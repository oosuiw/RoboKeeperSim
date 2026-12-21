"""Exercise the live simulator's publish timing without a GPU."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from tools import eval_zone_live as live


def fixture(monkeypatch):
    policy = SimpleNamespace(reset=lambda: None, step=lambda cloud, dt: int(cloud[0]))
    scheduled, issued = [], []
    engine = SimpleNamespace(t=.10, sensors={'s': SimpleNamespace(T_bs=None)},
                             schedule_observation=lambda t, f: scheduled.append((t, f)),
                             ground_truth=lambda t: dict(keeper_angle_deg=12.))
    rec = SimpleNamespace(t_launch=.07, t_cross=.4, gt_zone=7,
                          plan=dict(cross=[0., -.18, .7], speed=15.))
    seq = SimpleNamespace(phase='flight', rec=rec, e=engine,
                          on_prediction=lambda t, a: issued.append((t, a)))
    monkeypatch.setattr(live, 'observe', lambda frame, tf, key: (frame.cloud, np.array([0])))
    return live.LiveTrial(policy), seq, scheduled, issued


def scan(t, zone, stamp):
    return SimpleNamespace(t_emit=t, cloud=torch.tensor([zone]), timestamp=np.array([stamp]),
                           entity=np.array([6]), hit=np.array([True]))


def test_delivery_reaction_and_motion_supervision(monkeypatch):
    trial, seq, events, issued = fixture(monkeypatch)
    trial.frame(seq, 's', scan(.1, 0, .06))
    trial.frame(seq, 's', scan(.15, 5, .11))
    assert not issued and len(events) == 1
    seq.e.t = .151
    events[0][1]()
    seq.e.t = .20
    trial.frame(seq, 's', scan(.20, 7, .16))
    trial.frame(seq, 's', scan(.4, 1, .19))
    seq.e.t = .4
    events[1][1]()
    trial.finish(seq)
    assert issued == [(.15, 5), (.20, 7)]
    row = trial.rows[0]
    assert row['first_error'] == 2 and row['delay_ms'] == pytest.approx(50.)
    assert row['dispatch_ms'][1] == pytest.approx(1.)
    assert row['keeper_deg'] == 12. and row['status'] == 'on'


def test_observation_cannot_cross_episode_reset(monkeypatch):
    trial, seq, events, issued = fixture(monkeypatch)
    trial.frame(seq, 's', scan(.11, 4, .09))
    trial.reset()
    events[0][1]()
    assert not issued and not trial.times
    seq.phase = 'runup'
    trial.frame(seq, 's', scan(.1, 3, .06))
    assert issued == [(.1, 3)] and trial.first is None


def test_p3_holds_only_first_prediction_and_resets(monkeypatch):
    original, seq, events, issued = fixture(monkeypatch)
    trial = live.LiveTrial(original.policy, first_command='p3')
    for _ in range(2):
        issued.clear()
        for t, zone, stamp in [(.10, 0, .06), (.15, 5, .11), (.20, 7, .16), (.25, 8, .21)]:
            seq.e.t = t
            trial.frame(seq, 's', scan(t, zone, stamp))
        trial.finish(seq)
        row = trial.rows[-1]
        assert issued == [(.20, 7), (.25, 8)]
        assert row['commands'] == [0, 0, 7, 8]
        assert row['motion_scan'] == row['detector_scan'] == 1
        assert row['first'] == 2 and row['first_exact'] and row['status'] == 'on'


def test_p3_uses_detector_not_ground_truth(monkeypatch):
    original, seq, events, issued = fixture(monkeypatch)
    trial = live.LiveTrial(original.policy, first_command='p3')
    for t, zone in [(.1, 0), (.15, 4), (.2, 9)]:
        seq.e.t = t
        trial.frame(seq, 's', scan(t, zone, t-.01))
    trial.finish(seq)
    assert issued == [(.2, 9)]
    assert trial.rows[0]['status'] == 'late'
