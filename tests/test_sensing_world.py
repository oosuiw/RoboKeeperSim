"""Temporal regression checks. GPU entities are fixtures, never hardware."""
import numpy as np
import pytest

from rk_sim.ball import BallParams
from rk_sim.keeper import KeeperModel
from rk_sim.world import WorldTimeline
from sensing_fixtures import engine


def test_overlapping_scan_uses_historical_pose_instead_of_future_pose():
    e = engine()
    e.command_keeper(70., t_cmd=0.)
    e.step_to_next_frame()
    e.step_to_next_frame()
    t, actual = e.sensors['lidar2'].samples[0]
    reference = KeeperModel()
    reference.command(70., 0.)
    expected = reference.advance_to(t)
    # Saved SDK pattern first valid chunk midpoint: block 143.
    from rk_sim.airy_geometry import BLOCK_S
    assert t == pytest.approx(e.timing.phase + 143 * BLOCK_S)
    # The previous code supplied 14.6585° instead of ~11.8248° here.
    assert actual == pytest.approx(expected, abs=.002)
    assert actual < 12.


def test_observation_order_does_not_change_physics_or_requested_pose():
    queries = [float(t) for t in np.linspace(.0013, .0997, 72)]
    outputs = []
    for order in (queries, queries[::-1]):
        e = engine()
        e.command_keeper(70., 0.)
        e.launch_ball([8., 0., 1.], [-20., 1., .5])
        observed = {}
        for t in order:
            e.scene_update(t)
            observed[t] = e.ground_truth(t)
        outputs.append((observed, e.ground_truth(.1)))
    assert outputs[0] == outputs[1]


def test_ground_truth_reads_paired_position_velocity_and_angle_without_advancing():
    e = engine()
    e.command_keeper(70., 0.)
    e.launch_ball([8., 0., 1.], [-20., 1., 1.])
    e.scene_update(.2)
    before = (e.t, e.ball.t, e.keeper.t, e.ball.vel.copy(), len(e.ball.history))
    old = e.ground_truth(.05)
    reference = engine()
    reference.command_keeper(70., 0.)
    reference.launch_ball([8., 0., 1.], [-20., 1., 1.])
    reference.scene_update(.05)
    assert old == reference.ground_truth(.05)
    assert old['ball_vel'] != e.ball.vel.tolist()
    assert (e.t, e.ball.t, e.keeper.t) == before[:3]
    np.testing.assert_array_equal(e.ball.vel, before[3])
    assert len(e.ball.history) == before[4]
    with pytest.raises(ValueError, match='outside simulated history'):
        e.ground_truth(.3)


def test_place_launch_remove_lifetimes_are_correct_during_overlapping_scans():
    e = engine()
    e.scene_update(.05)
    e.place_ball([8., 0., .29])
    e.scene_update(.1)
    e.launch_ball([8., 0., .29], [-20., 0., 1.])
    e.scene_update(.15)
    e.remove_ball()
    assert 'ball_center' not in e.ground_truth(.04)
    assert e.ground_truth(.075)['ball_center'] == [8., 0., .29]
    assert e.ground_truth(.075)['ball_vel'] == [0., 0., 0.]
    assert e.ground_truth(.125)['ball_center'][0] < 8.
    assert 'ball_center' not in e.ground_truth(.15)
    e.scene_update(.075)
    assert e.scene.ball_center.tolist() == [8., 0., .29]
    e.scene_update(.15)
    assert e.scene.ball_center is None


def test_retired_ball_remains_available_to_an_older_frame():
    e = engine()
    e.launch_ball([-1., 2., 1.], [-20., 0., 0.])
    e.scene_update(.05)
    assert e.ball is None
    assert 'ball_center' in e.ground_truth(.002)
    assert 'ball_center' not in e.ground_truth(.05)
    assert any(event[0] == 'net' for event in e.events)


def test_collision_does_not_read_historical_render_transform():
    e = engine()
    position, velocity = np.array([-.15, 0., 1.]), np.array([-20., 0., 0.])
    a = e._collide_body(position.copy(), velocity.copy())
    e.scene.set_keeper_angle(75.)  # A past-time renderer can write any pose.
    b = e._collide_body(position.copy(), velocity.copy())
    assert a[2] and b[2]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_collision_trajectory_is_identical_after_different_render_queries():
    results = []
    for queries in ([.01, .03, .02, .1, .05, .2], [.2, .1, .02]):
        e = engine()
        e.command_keeper(45., 0.)
        e.launch_ball([1., .2, 1.], [-10., 0., 0.])
        for t in queries:
            e.scene_update(t)
        results.append((e.ground_truth(.2), e.ball.hits))
    assert results[0] == results[1]
    assert results[0][1] > 0


def test_commands_are_processed_at_their_time_including_same_time_insertion_order():
    e = engine()
    e.schedule(.0334, lambda: e.command_keeper(20., .0334))
    e.schedule(.0334, lambda: e.command_keeper(40., .0334))
    e.scene_update(.02)
    assert e.keeper.target == 0.
    e.scene_update(.1)
    assert e.keeper.target == 40.
    assert e.keeper.last_target_t == .0334
    with pytest.raises(ValueError, match='predates'):
        e.command_keeper(-20., .01)


def test_future_launch_waits_for_scheduled_instant():
    e = engine()
    e.launch_ball([8., 0., 1.], [-20., 0., 0.], t0=.05)
    e.scene_update(.04)
    assert e.ball is None
    e.scene_update(.075)
    assert 'ball_center' not in e.ground_truth(.04)
    assert e.ground_truth(.05)['ball_center'] == [8., 0., 1.]
    assert e.ground_truth(.075)['ball_center'][0] < 8.


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_launch_times_are_rejected(bad):
    e = engine()
    with pytest.raises(ValueError, match='finite'):
        e.launch_ball([8., 0., 1.], [-20., 0., 0.], t0=bad)
    assert e.ball is None


def test_wall_hook_receives_a_command_before_physics_is_integrated():
    e = engine()
    requests = []
    def poll(t):
        requests.append(t)
        assert e.t <= t
        if e.t == 0.:
            e.command_keeper(70., t_cmd=.0175)
    e.before_observation = poll
    e.scene_update(.0182)
    assert requests == [pytest.approx(.019)]
    assert e.keeper.last_target_t == .0175
    assert e.ground_truth(.017)['keeper_angle_deg'] == 0.
    e.scene_update(.01)
    assert len(requests) == 1


def test_kicker_history_survives_start_and_clear():
    e = engine()
    class Kicker:
        radius = np.array([.1])
        def frame_index(self, t):
            return int(t * 1000)
        def pose(self, t):
            return [t]
    e.set_kicker(Kicker(), t_clip0=.4)
    e.scene_update(.05)
    e.start_kicker(.05, .4)
    e.scene_update(.1)
    e.clear_kicker()
    e.scene_update(.025)
    assert e.scene.kicker_pose == pytest.approx([.4])
    e.scene_update(.075)
    assert e.scene.kicker_pose == pytest.approx([.425])
    e.scene_update(.1)
    assert e.scene.kicker_pose is None


@pytest.mark.parametrize('profile', ['historical_20261110', 'recent_20261201'])
def test_engine_applies_profile_stamps_and_restores_current_scene(profile):
    e = engine(profile=profile)
    e.command_keeper(70., 0.)
    frames = [e.step_to_next_frame() for _ in range(4)]
    for _, frame in frames:
        assert frame.t_emit > frame.t_header
    assert e.scene.keeper_angle == pytest.approx(e.ground_truth(e.t)['keeper_angle_deg'])
    if profile == 'recent_20261201':
        assert all(f.drop_head == f.drop_tail == 0 for _, f in frames)


def test_fixed_grid_world_rejects_past_or_nonfinite_physics():
    w = WorldTimeline(KeeperModel(), BallParams(), collider=None)
    w.advance_to(.02)
    for t in (-.1, float('nan'), float('inf')):
        with pytest.raises(ValueError):
            w.advance_to(t)


def test_old_retired_balls_are_released_but_overlap_window_is_retained():
    e = engine()
    for i in range(8):
        e.place_ball([8., 0., .29])
        e.launch_ball([8., 0., .29], [-20., 0., 1.])
        e.scene_update(float(i + 1))
        e.remove_ball()
    assert len(e._world._times) < 3100
    assert len(e._world._balls) < 14
    assert e.ground_truth(7.05)['ball_center']
    with pytest.raises(ValueError, match='outside simulated history'):
        e.ground_truth(0.)
