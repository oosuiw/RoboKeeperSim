"""Use the real sequencer, ball solver and physics timeline without a GPU scene."""
import numpy as np
import pytest

from rk_sim.indoor400 import indoor_params
from sensing_fixtures import engine
from test_sensing_sequencer import runner  # shared CPU-only runner fixture


def setup_shot(runner, seed=2, target=(.2, .5, 20., 0., 'straight'), **settings):
    shot = dict(seed=seed, vary_onset=True, hold=.2, long_hold_rate=0.,
                solo_rate=1., feint_rate=0., kicker_clip='10_01')
    shot.update(settings)
    cond = runner.merge_cond(runner.DEFAULT_COND, dict(shot=shot))
    e = engine(seed=seed)
    e._world.ball_params = e.ball_params = indoor_params()
    seq = runner.ShotSequencer(e, cond, np.random.default_rng(seed),
                               log=lambda _: None, prediction_only=True)
    plan = seq.plan_shot(target)
    assert plan and seq.place(plan)
    return seq


def test_thirty_seconds_and_feint_keep_ball_stationary_until_second_contact(runner):
    seq = setup_shot(runner, long_hold_rate=1., solo_rate=0., feint_rate=1.)
    e = seq.e
    position = seq.placed.copy()
    start = e._world.grid_end(seq.t_next)
    assert 30. <= start <= 30.101
    e.scene_update(30.)
    assert seq.rec is None and e.ball is None
    np.testing.assert_allclose(e.scene.ball_center, position)
    e.scene_update(start)
    assert seq.phase == 'runup' and seq.feint
    runup = seq.kicker['runup']
    e.scene_update(start + runup + .2)
    seq.tick()
    assert seq.rec is None and e.ball is None
    np.testing.assert_allclose(e.scene.ball_center, position)
    restart = e._world.grid_end(seq.t_next)
    e.scene_update(restart)
    assert seq.phase == 'runup' and not seq.feint
    launch = e._world.grid_end(restart + runup)
    e.scene_update(launch + .024)  # the next sweep ends after contact
    seq.tick()
    assert seq.rec.t_launch == pytest.approx(launch, abs=1e-10)
    assert [ev[0] for ev in e.events].count('launch') == 1
    before, after = e._world.ball_samples(np.array([launch-.001, launch+.001]))[0]
    np.testing.assert_allclose(before, position)
    assert after[0] < before[0]


def test_without_kicker_varies_sensor_phase_and_repeats_by_seed(runner):
    def launch(seed):
        seq = setup_shot(runner, seed)
        assert seq.kicker is None
        expected = seq.e._world.grid_end(seq.t_next)
        seq.e.scene_update(expected + .02)
        assert seq.rec.t_launch == pytest.approx(expected, abs=1e-10)
        return round(seq.rec.t_launch * 1000) % 100

    phases = [launch(seed) for seed in range(4)]
    assert len(set(phases)) >= 3 and phases[2] == launch(2)


@pytest.mark.parametrize('foot', ['left', 'right'])
@pytest.mark.parametrize('feint_foot', ['left', 'right'])
def test_feint_and_kick_have_independent_feet_and_one_launch(runner, foot, feint_foot):
    seq = setup_shot(runner, solo_rate=0., feint_rate=1., kicker_foot=foot,
                     kicker_feint_foot=feint_foot, feint_clearance=.25)
    e = seq.e
    initial = e.kicker
    assert initial.mirror == (feint_foot == 'left')  # 10_01 is right-footed
    assert seq.status()['kicker']['foot'] == feint_foot
    e.scene_update(seq.t_next + .01)
    restart = e._world.grid_end(seq.t_next)
    e.scene_update(restart - .001)
    pose = e.scene.kicker_pose.copy()
    np.testing.assert_allclose(e.scene.ball_center, seq.placed)
    e.scene_update(restart)
    assert e.kicker.mirror == (foot == 'left')
    assert seq.status()['kicker']['foot'] == foot
    assert seq.rec is None and e.ball is None
    # An overlapping scan must still see the old foot before the restart.
    e.scene_update(restart - .001)
    np.testing.assert_allclose(e.scene.kicker_pose, pose)
    e.scene_update(seq.t_next + .01)
    record = seq.rec.plan['kicker']
    assert record['feint'] and record['feint_foot'] == feint_foot
    assert record['foot'] == foot and record['feint_clearance'] == .25
    assert [ev[0] for ev in e.events].count('launch') == 1


def test_offset_feint_clears_stationary_ball_in_every_mocap_clip(runner):
    # Test every capsule, including the planted leg, at the original 120 Hz.
    for name in runner.mocap.clip_names():
        for foot in ('left', 'right'):
            seq = setup_shot(runner, solo_rate=0., feint_rate=1., kicker_clip=name,
                             kicker_foot=foot, feint_clearance=.25)
            placed = seq.e.kicker
            times = np.arange(-114, 103) / 120 + placed.t_contact
            segments = np.stack([placed.pose(t) for t in times]) - seq.placed
            a = segments[:, :, 0]
            v = segments[:, :, 1] - a
            u = np.clip(-(a*v).sum(-1) / np.maximum((v*v).sum(-1), 1.e-12), 0., 1.)
            distance = np.linalg.norm(a + v*u[..., None], axis=-1)
            assert np.all(distance > placed.radius + seq.geo.ball_r), (name, foot)


def test_random_foot_matches_mirrored_pose_and_preserves_paired_shots(runner):
    feet = set()
    for seed in range(6):
        seq = setup_shot(runner, seed, solo_rate=0., kicker_foot='random')
        foot = 'left' if seq.e.kicker.mirror else 'right'
        seq.e.scene_update(2.)
        record = seq.rec.plan['kicker']
        assert not record['feint'] and record['feint_foot'] is None
        assert record['foot'] == foot
        feet.add(foot)
    assert feet == {'left', 'right'}
    paired = [setup_shot(runner, solo_rate=0., feint_rate=1., kicker_foot=foot,
                         kicker_feint_foot='right', feint_clearance=.25)
              for foot in ('left', 'right')]
    for seq in paired:
        seq.e.scene_update(4.)
    a, b = (seq.rec for seq in paired)
    assert a.plan['cross'] == b.plan['cross'] and a.t_launch == b.t_launch


@pytest.mark.parametrize('during_runup', [False, True])
def test_abort_cancels_scheduled_start_or_contact(runner, during_runup):
    seq = setup_shot(runner, solo_rate=0.)
    if during_runup:
        seq.e.scene_update(seq.t_next + .01)
        assert seq.phase == 'runup'
    seq.abort()
    seq.e.scene_update(2.)
    assert seq.phase == 'idle' and not seq.e.events and seq.e.ball is None


@pytest.mark.parametrize('mode,target', [
    ('fly', [.32, 1.5, 28., 0., 'knuckle', 'pro']),
    ('bounce', [.5, .15, 15., 0., 'straight', 'custom']),
])
def test_physics_teacher_matches_live_goal_crossing(runner, mode, target):
    seq = setup_shot(runner, mode=mode, target=target)
    plan = seq.pending
    e = seq.e
    e.scene_update(seq.t_next + .015)
    assert e.ball.collider is None
    e.scene_update(seq.rec.t_cross + .001)
    actual = e.ground_truth(seq.rec.t_cross)['ball_center']
    np.testing.assert_allclose(actual, plan['cross'], rtol=0, atol=1e-8)
    assert seq.rec.gt_zone == seq.geo.zone_of(seq.geo.screen_angle(*actual[1:]))
    if mode == 'fly':
        # This knuckle shot crosses in a different zone from its intended aim.
        assert seq.rec.gt_zone != seq.geo.zone_of(seq.geo.screen_angle(*plan['aim'][1:]))
    else:
        assert e.ball.bounces == 1


@pytest.mark.parametrize('foot,miss', [('left', 'right'), ('right', 'left'), ('left', 'left')])
def test_three_misses_and_one_launch_share_one_episode(runner, foot, miss):
    seq = setup_shot(runner, solo_rate=0., feint_rate=1., kicker_foot=foot,
                     kicker_feint_foot=miss, feint_clearance=.25, feint_count=3)
    e = seq.e
    position, plan, fake = seq.placed.copy(), seq.pending, e.kicker
    for remaining in (3, 2, 1, 0):
        e.scene_update(e._world.grid_end(seq.t_next))
        assert seq.phase == 'runup' and seq.pending is plan
        assert seq.kicker['feints_left'] == remaining
        assert seq.feint == bool(remaining)
        assert e.kicker is (fake if remaining else seq.kicker['placed'])
        assert seq.rec is None and e.ball is None
        np.testing.assert_allclose(e.scene.ball_center, position)
    e.scene_update(e._world.grid_end(seq.t_next))
    assert seq.rec.plan['kicker']['feint_count'] == 3
    assert [ev[0] for ev in e.events].count('launch') == 1


def test_abort_during_repeated_feint_cancels_later_attempts(runner):
    seq = setup_shot(runner, solo_rate=0., feint_rate=1., feint_count=3)
    for _ in range(2):
        seq.e.scene_update(seq.e._world.grid_end(seq.t_next))
    seq.abort()
    seq.e.scene_update(10.)
    assert seq.phase == 'idle' and seq.e.ball is None and not seq.e.events


@pytest.mark.parametrize('count', [0, -1, 1.5, True])
def test_bad_feint_count_rejected(runner, count):
    with pytest.raises(ValueError, match='feint_count'):
        setup_shot(runner, solo_rate=0., feint_rate=1., feint_count=count)
