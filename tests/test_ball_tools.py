"""Check both analysis tools against the app without allocating a GPU scene."""
from types import SimpleNamespace

import numpy as np
import pytest

from rk_sim import runner
from rk_sim.indoor400 import RADIUS_M, indoor_params
from tools import compare_static_ball, plot_block_limits


def planner(radius, floor=0., **shot):
    cond = runner.merge_cond(runner.DEFAULT_COND, dict(
        shot=dict(kicker=False, spin='straight', x0_jitter=0., y0_jitter=0., **shot),
        scene=dict(ball_radius=radius, floor_z=floor)))
    engine = SimpleNamespace(scene=SimpleNamespace(p=runner.scene_params(cond)),
                             ball_params=indoor_params(floor, radius), scene_update=lambda t: None)
    return runner.ShotSequencer(engine, cond, np.random.default_rng(731))


@pytest.mark.parametrize('fixed,target', [(False, None), (True, None), (False, [.4, .8, 15.])])
@pytest.mark.parametrize('floor,radius', [(0., RADIUS_M), (-.21, .115)])
def test_roll_aims_at_ground_for_all_target_sources(fixed, target, floor, radius):
    seq = planner(radius, floor, mode='roll', fixed=fixed)
    plan = seq.plan_shot(target)
    assert plan is not None
    assert plan['h'] == pytest.approx(radius)
    assert plan['vel'][2] == 0.
    assert plan['cross'][1:] == pytest.approx([plan['y'], floor + radius], abs=.008)
    assert seq.c['shot']['h'] == .8


@pytest.mark.parametrize('radius', [RADIUS_M, .115])
def test_block_limit_times_match_app(radius):
    geo = plot_block_limits.Geometry(dict(plot_block_limits.SCENE, ball_radius=radius))
    times = plot_block_limits.t_cross_table([12., 25.], geo)
    seq = planner(radius)
    for speed, time in times.items():
        plan = seq.plan_shot([0., 1., speed])
        assert plan['h'] == 1.
        assert time == pytest.approx(plan['t_cross'])


@pytest.mark.parametrize('radius', [RADIUS_M, .115])
def test_static_fit_uses_scene_radius(radius):
    center = np.array([8.5, 0., radius])
    rays = np.array([[-1., y, z] for y in (-.5, 0., .5) for z in (-.5, 0., .5)])
    points = center + radius * rays / np.linalg.norm(rays, axis=1)[:, None]
    scene = SimpleNamespace(p=dict(ball_radius=radius), set_ball=lambda pos: None)
    sensor = SimpleNamespace(T_bs=np.eye(4), capture=lambda t: SimpleNamespace(points=lambda: points))
    result = compare_static_ball.sim_stats({'lidar1': sensor}, scene, center, 1)
    np.testing.assert_allclose(result['lidar1']['center'], center, atol=1e-6)
