"""Kick-v3 regression tests with the production Airy grid and no learnt policy."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from rk_sim.ball_response import RADIUS
from rk_sim.kick_response import KickResponse
from rk_sim.response_mode import response_mode
from rk_sim.scene import BALL, KICKER
from rk_sim.vertical_response import VerticalResponse
from tools.sim2real.kick_beam.vertical_sweeps import blank, sensor, world_at_launch


def test_selector_and_data_identity(monkeypatch):
    from rk_sim.runner import DEFAULT_COND, merge_cond
    from rk_sim.ui_schema import set_value
    from rl.common import training_condition
    from rl.gen_shots import response_id

    monkeypatch.delenv('RKSIM_BALL_RESPONSE', raising=False)
    scene = SimpleNamespace(cond=merge_cond(DEFAULT_COND, {}))
    assert response_mode(scene.cond['sensor']) == 'raycast'
    assert response_mode(training_condition()['sensor']) == 'empirical'
    assert set_value(scene, 'sensor.ball_response', 'kick_v3') == 'cond'
    assert response_mode(scene.cond['sensor']) == 'kick_v3'
    monkeypatch.setenv('RKSIM_BALL_RESPONSE', 'kick_v3')
    assert response_mode(training_condition()['sensor']) == 'kick_v3'
    assert response_mode({'ball_response': 'kick_v2'}) == 'kick_v2'
    assert response_id(True).startswith('kick_v3_')


@pytest.mark.parametrize('sid', [1, 2])
@pytest.mark.parametrize('fallback', ['grouped', 'timestamp', 'origin'])
def test_grouped_queries_equal_single_rays(sid, fallback):
    s = sensor(sid, window=sid == 1)
    a, b = blank(s, .1), blank(s, .1)
    if fallback == 'timestamp':
        a.timestamp[0, 2] += 1e-6
        b.timestamp[:] = a.timestamp
    if fallback == 'origin':
        s.p.origins = s.p.origins.copy()
        s.p.origins[0, 2, 0] += .001
    pos, vel = np.array([8.5, .03, RADIUS]), np.array([-17., .5, 3.])
    j = np.argmax(s.p.dir[:, 2] @ ((pos-s.T_bs[:3, 3]) @ s.T_bs[:3, :3]))
    start = a.timestamp[j, 2]-.017
    w = world_at_launch(pos, vel, start, .21)
    for f in (a, b):
        f.entity[j, 2] = KICKER
        f.distance[j, 2] = 7.
        f.entity[j+6, 0] = BALL
    m, other = VerticalResponse(71), VerticalResponse(71)
    for model in (m, other):
        model.set_launch(pos, vel, start, True)
    calls = []
    def sample(t):
        calls.append(len(t))
        return w.ball_samples(t)
    m.apply_sweep(s, a, sample)
    other.apply(s, b, *w.ball_samples(b.timestamp.ravel()))
    assert calls == [a.timestamp.size // (8 if fallback == 'grouped' else 1)]
    assert (a.entity == BALL).any()
    assert a.entity[j, 2] == KICKER and a.distance[j, 2] == 7.
    for k in ['entity', 'distance', 'xyz', 'intensity', 'timestamp']:
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


@pytest.mark.parametrize('sid', [1, 2])
@pytest.mark.parametrize('case', ['static', 'before', 'high', 'near', 'missing', 'unknown'])
def test_no_adjustment_outside_low_onset(sid, case):
    s = sensor(sid)
    pos, vel = np.array([8.5, .01, RADIUS]), np.array([-18., .1, 2.])
    if case == 'high':
        pos[2] = .85
    if case == 'near':
        pos[0] = 6.6
    a, b = blank(s, .15), blank(s, .15)
    t = .26 if case == 'static' else .145
    w = world_at_launch(pos, vel, t, .28)
    if case == 'missing':
        w = world_at_launch(pos, vel, t, .148)
        w.remove_ball()
        w.advance_to(.28)
        a.entity[3, 1] = b.entity[3, 1] = BALL
    x, y = KickResponse(813), VerticalResponse(813)
    if case != 'unknown':
        for model in (x, y):
            model.set_launch(pos, vel, t, case != 'high')
    if case == 'before':
        for model in (x, y):
            model.set_launch(pos, vel, .3, True)
    x.apply(s, a, *w.ball_samples(a.timestamp.ravel()))
    y.apply_sweep(s, b, w.ball_samples)
    for k in ['entity', 'distance', 'xyz', 'intensity', 'timestamp']:
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    if case == 'missing':
        assert not (b.entity == BALL).any()


@pytest.mark.parametrize('sid', [1, 2])
def test_upper_channel_is_existing_beam_and_nearer_foot_wins(sid):
    s = sensor(sid)
    t = s.T_bs
    p = np.array([8.06, 0., RADIUS+.075])
    v = (p-t[:3, 3]) @ t[:3, :3]-s.p.origins.reshape(-1, 3)
    u = s.p.dir.reshape(-1, 3)
    ids = np.flatnonzero((np.linalg.norm(np.cross(v, u), axis=1)<.29)
                         & ((v*u).sum(1)>0) & s.valid.ravel())
    v, u, ch = v[ids], u[ids], ids%96
    m = VerticalResponse(987)
    m.set_launch([8.5, 0., RADIUS], [-18., 0., 0.], 1., True)
    ground = np.zeros(len(ch), bool)
    base, mean = m.predict(v, u, ch, sid, ground)
    stamps = np.full(len(ch), 1.025)
    upper = ch == 3
    assert not (base[upper]>=.4).any()
    corrected = m.support(v, u, ch, sid, ground, base, stamps)
    assert (corrected[upper]>=.4).any()
    foot = np.full(len(ch), KICKER)
    prob, _, _ = m.adjust(v, u, ch, sid, ground, base, mean, stamps, foot, np.full(len(ch), 7.7))
    assert not prob.any()
    fixed = np.arange(len(ch))%2 == 0
    p0, d0 = m.predict(v, u, ch, sid, fixed)
    p1, d1, _ = m.adjust(v, u, ch, sid, fixed, p0, d0, stamps, foot*0, np.full(len(ch), np.nan))
    np.testing.assert_array_equal(p0[fixed], p1[fixed])
    np.testing.assert_array_equal(d0[fixed], d1[fixed])
    np.testing.assert_array_equal(m.support(v, u, ch, sid, ground, base, stamps*0+1.), base)


@pytest.mark.skipif(os.getenv('RKSIM_GPU_TESTS') != '1', reason='Explicit GPU run required')
def test_gpu_vertical_replay():
    from tools.sim2real.kick_beam.runtime import capture
    first, second = (capture('kick_v3', 3, 9611, True) for _ in range(2))
    old = capture('kick_v2', 3, 9611, True)
    for a, b, c in zip(first, second, old):
        for name in ['slots', 'xyz', 'distances', 'times_ms']:
            assert a[name] == b[name]
            if a['shot'] == 0 and a['ms'] < -1.:
                assert a[name] == c[name]
    assert any(a['slots'] != b['slots'] for a, b in zip(first, old))


@pytest.fixture
def empty_background(monkeypatch):
    """Remove CUDA scene allocation only. Keep Engine, clocks and ball response."""
    from rk_sim import airy, rgl, scene
    from sensing_fixtures import Scene

    class EmptyScene(Scene):
        def __init__(self, params):
            super().__init__()
            self.p.update(params)

        def destroy(self):
            pass

    class EmptySensor:
        def __init__(self, pattern, transform, sensor_id, frame_id, **kw):
            self.p, self.T_bs, self.sensor_id = pattern, transform, sensor_id
            self.valid = pattern.valid_mask()
            self.range_noise_sd = kw['range_noise_sd']
            self.intensity_model = airy.IntensityModel()

        def capture(self, t0, scene_update):
            frame = blank(self, t0)
            frame.ring[:] = self.p.ring_order[None, :]
            return frame

        def destroy(self):
            pass

    monkeypatch.setattr(rgl, 'configure_logging', lambda: None)
    monkeypatch.setattr(scene, 'Scene', EmptyScene)
    monkeypatch.setattr(airy, 'AirySensor', EmptySensor)
    visits = []
    apply = VerticalResponse.apply_sweep

    def observe(self, sensor, frame, sample):
        apply(self, sensor, frame, sample)
        visits.append((sensor.sensor_id, frame.t_start, self.far_launch, int((frame.entity == BALL).sum())))

    monkeypatch.setattr(VerticalResponse, 'apply_sweep', observe)
    return visits


def test_headless_vertical_with_empty_background(empty_background, monkeypatch):
    from tools.run_regress import run_one
    from rk_sim.timing import TimingModel
    monkeypatch.setenv('RKSIM_BALL_RESPONSE', 'kick_v2')
    cond = dict(sensor=dict(ball_response='kick_v3', timing=False),
                shot=dict(n=1, seed=41761, warmup=.05, hold=.2, runup=.55,
                          settle=.1, interval=0., kicker=False),
                keeper=dict(source='none'), ros=dict(enabled=False))
    result, _ = run_one(dict(cond=cond), False, False, log=lambda *_: None)
    assert result['n_shots'] == 1
    assert {s for s, _, launched, n in empty_background if launched and n} == {1, 2}
    # Historical sensors interleave at +50.05 and +49.95 ms.
    phase = TimingModel(enabled=False).phase
    times = np.array([r[1] for r in empty_background])
    assert all(sid == 1+i%2 for i, (sid, *_) in enumerate(empty_background))
    np.testing.assert_allclose(times[2:]-times[:-2], .1, atol=1e-10)
    np.testing.assert_allclose(np.diff(times)[::2], phase, atol=1e-10)


def test_roi_capture_vertical_with_empty_background(empty_background, monkeypatch):
    from rl.scan_data import samples
    from tools.capture_onset_cases import capture, options
    monkeypatch.setenv('RKSIM_BALL_RESPONSE', 'kick_v3')
    [(rec, frames)] = samples(91513, 1, shot_options=options('solo', 'left'), window_delivery=True)
    rows = capture(rec, frames)
    assert {s for s, _, launched, n in empty_background if launched and n} == {1, 2}
    moving = [r for r in rows if r['moving_count']]
    assert moving and all(r['target'] == rec.gt_zone-1 for r in moving)
    assert all(not r['acquired'] or 0 < min(r['acquired']) <= max(r['acquired']) <= r['ms'] + 1.e-6
               for r in rows)
    assert all(r['target'] == -1 for r in rows if r['ms'] < 0)
