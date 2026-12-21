"""Airy launch response, independent of any policy or training data."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from rk_sim.ball_response import RADIUS
from rk_sim.kick_response import KickResponse
from rk_sim.response_mode import response_mode
from rk_sim.scene import KICKER


def test_mode_precedence_and_legacy_conditions(monkeypatch):
    from rk_sim.runner import DEFAULT_COND, merge_cond, scene_params
    from rk_sim.ui_schema import set_value
    from rl.common import training_condition

    monkeypatch.delenv('RKSIM_BALL_RESPONSE', raising=False)
    assert response_mode(DEFAULT_COND['sensor']) == 'raycast'
    assert response_mode(training_condition()['sensor']) == 'empirical'
    be = SimpleNamespace(cond=merge_cond(DEFAULT_COND, {}))
    assert set_value(be, 'sensor.ball_response', 'kick_v2') == 'cond'
    assert response_mode(be.cond['sensor']) == 'kick_v2'
    assert scene_params(be.cond)['ball_radius'] == RADIUS
    monkeypatch.setenv('RKSIM_BALL_RESPONSE', 'kick_v2')
    assert response_mode(training_condition()['sensor']) == 'kick_v2'
    assert response_mode(dict(ball_response='raycast', empirical_ball=True)) == 'raycast'
    with pytest.raises(ValueError):
        response_mode(dict(ball_response='typo'))


def test_cache_separation(monkeypatch):
    from rl.gen_shots import response_id
    monkeypatch.delenv('RKSIM_BALL_RESPONSE', raising=False)
    old = response_id(True)
    assert old.startswith('empirical_v1_') and response_id(False) == 'raycast'
    monkeypatch.setenv('RKSIM_BALL_RESPONSE', 'kick_v2')
    assert response_id(True).startswith('kick_v2_') and response_id(True) != old


def near_rays(sid):
    from rk_sim.runner import PATTERN
    from rk_sim.engine import DEFAULT_MOUNTS
    from rk_sim.airy import pose_xyz_rpy, AiryPattern
    name = f'lidar{sid}'
    mount = DEFAULT_MOUNTS[name]
    t = pose_xyz_rpy(mount['xyz'], mount['rpy'])
    pat = AiryPattern(PATTERN, name)
    v = ([8.48, .01, RADIUS] - t[:3, 3]) @ t[:3, :3] - pat.origins.reshape(-1, 3)
    u = pat.dir.reshape(-1, 3)
    ids = np.flatnonzero((np.linalg.norm(np.cross(v,u),axis=1) < .29) & ((u*v).sum(1)>0))
    return v[ids], u[ids], ids % 96


@pytest.mark.parametrize('sid', [1, 2])
def test_transition_and_occlusion(sid):
    v,u,ch = near_rays(sid)
    response = KickResponse(312)
    response.launch = (1., 20.)
    rest = np.ones(len(v),bool)
    empty = np.zeros(len(v),int)
    far = np.full(len(v), np.nan)
    static = response.predict(v,u,ch,sid,rest)
    base = response.predict(v,u,ch,sid,~rest)
    def adjust(ground, prior, age, entities=empty, ranges=far):
        return response.adjust(v,u,ch,sid,ground,*prior,np.full(len(v),1.+age),entities,ranges)
    fixed = adjust(rest, static, .005)
    for a,b in zip(fixed[:2],static):
        np.testing.assert_array_equal(a,b)
    assert fixed[2] is None
    initial = adjust(~rest, base, 0.)
    np.testing.assert_allclose(initial[0], static[0], atol=1e-14)
    j = static[0] > .01
    np.testing.assert_allclose(initial[1][j],static[1][j])
    blocked = adjust(~rest, base, .003, np.full(len(v),KICKER), np.full(len(v),8.30))
    assert not blocked[0].any()
    # In one sweep the pre-launch rays must remain bit-identical.
    mask = np.arange(len(v)) % 3 == 0
    mixed = response.predict(v,u,ch,sid,mask)
    for x,y in zip(adjust(mask,mixed,.003)[:2],mixed):
        np.testing.assert_array_equal(x[mask],y[mask])


@pytest.mark.skipif(os.getenv('RKSIM_GPU_TESTS')!='1', reason='Explicit GPU run required')
def test_gpu_static_and_deterministic_onset():
    from rk_sim.runner import DEFAULT_COND, make_engine, merge_cond
    from rk_sim.scene import BALL

    def run(mode):
        c = merge_cond(DEFAULT_COND, dict(sensor=dict(ball_response=mode,window_delivery=True,timing=False),
                                         shot=dict(kicker=False)))
        e = make_engine(c, seed=9891)
        try:
            pos = [8.5,0.,RADIUS]
            e.place_ball(pos)
            e.launch_ball(pos,[-20.,0.,3.],t0=.247)
            rows = []
            for _ in range(6):
                key,f = e.step_to_next_frame()
                assert e.sensors[key].core is not None
                j = f.entity == BALL
                assert j.any()
                rows.append(np.c_[np.flatnonzero(j), f.timestamp[j], f.xyz[j], f.intensity[j]])
            return rows
        finally:
            e.destroy()

    old = run('empirical')
    new = run('kick_v2')
    repeat = run('kick_v2')
    for a,b in zip(new,repeat):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(new[:4],old[:4]):
        np.testing.assert_array_equal(a,b)
    assert not np.array_equal(old[4],new[4])
