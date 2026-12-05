"""ROS clock/serialization contracts without ROS nodes, devices, GPU or DDS."""
import ast
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from sensing_fixtures import engine as production_engine


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bridge_module(monkeypatch):
    """Load production bridge with message and publisher fixtures only."""
    def module(name, **attrs):
        obj = types.ModuleType(name)
        obj.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, obj)
        return obj

    class Time:
        def __init__(self, sec=0, nanosec=0):
            assert 0 <= nanosec < 1_000_000_000
            self.sec, self.nanosec = sec, nanosec

    class Message:
        def __init__(self, **kwargs):
            self.header = types.SimpleNamespace(stamp=Time(), frame_id='')
            self.point = types.SimpleNamespace(x=0., y=0., z=0.)
            self.__dict__.update(kwargs)

    class PointField(Message):
        FLOAT32, FLOAT64, UINT16, UINT8 = 7, 8, 4, 2

    class Publisher:
        def __init__(self):
            self.messages = []
        def publish(self, message):
            self.messages.append(message)

    class Node:
        def __init__(self, name):
            self.node_name = name
        def create_publisher(self, *args):
            return Publisher()
        def create_subscription(self, *args):
            return args
        def destroy_node(self):
            self.destroyed = True
            return True

    class QoS:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    policy = types.SimpleNamespace(KEEP_LAST=1, RELIABLE=2, TRANSIENT_LOCAL=3)
    module('rclpy', ok=lambda: True, spin_once=lambda *a, **k: None)
    module('rclpy.node', Node=Node)
    module('rclpy.qos', QoSProfile=QoS, ReliabilityPolicy=policy,
           HistoryPolicy=policy, DurabilityPolicy=policy)
    for name, attrs in (
        ('sensor_msgs.msg', dict(PointCloud2=Message, PointField=PointField)),
        ('std_msgs.msg', dict(Float64=Message, String=Message)),
        ('geometry_msgs.msg', dict(PointStamped=Message, TransformStamped=Message)),
        ('tf2_msgs.msg', dict(TFMessage=Message)),
        ('builtin_interfaces.msg', dict(Time=Time)),
    ):
        module(name.split('.')[0])
        module(name, **attrs)

    # Execute the real AiryFrame and dtype definitions without GPU imports.
    source = ast.parse((ROOT/'rk_sim/airy.py').read_text())
    source.body = [node for node in source.body if
                   isinstance(node, ast.ClassDef) and node.name == 'AiryFrame' or
                   isinstance(node, ast.Assign) and any(
                       isinstance(t, ast.Name) and t.id in ('POINT_DTYPE', 'N_RINGS')
                       for t in node.targets)]
    airy = module('_bridge_fixture.airy', np=np)
    exec(compile(source, str(ROOT/'rk_sim/airy.py'), 'exec'), airy.__dict__)
    module('_bridge_fixture', __path__=[])
    from rk_sim import airy_geometry, keeper
    monkeypatch.setitem(sys.modules, '_bridge_fixture.airy_geometry', airy_geometry)
    monkeypatch.setitem(sys.modules, '_bridge_fixture.keeper', keeper)
    spec = importlib.util.spec_from_file_location('_bridge_fixture.ros_bridge', ROOT/'rk_sim/ros_bridge.py')
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    mod.AiryFrame = airy.AiryFrame
    return mod


@pytest.fixture
def clock():
    return types.SimpleNamespace(now=1000., spins=[])


def make_bridge(mod, monkeypatch, clock, scale=1., realtime=False, previous_hook=None):
    monkeypatch.setattr(mod, 'time', types.SimpleNamespace(time=lambda: clock.now))
    engine = types.SimpleNamespace(t=10., before_observation=previous_hook,
                                   sensors={'lidar1': types.SimpleNamespace(p=types.SimpleNamespace(block_dt=.001))})
    requested = []
    def ground_truth(t):
        requested.append(t)
        return dict(t=t, ball_center=[1., 2., 3.], keeper_angle_deg=17.)
    engine.ground_truth = ground_truth
    bridge = mod.SimBridge(engine, topics={'lidar1': '/points'}, publish_difop=False,
                           rate_scale=scale, realtime=realtime)
    bridge.gt_requested = requested
    def spin(dt):
        clock.spins.append(dt)
        clock.now += dt
    bridge.spin = spin
    return bridge


def make_frame(mod, shift=.00456, drop_head=1, drop_tail=1):
    frame = mod.AiryFrame(1, 'airy1_link', 10., 4)
    frame.t_header = frame.t_start + shift
    frame.t_emit = frame.t_start + .117
    frame.timestamp[:] = 10. + np.arange(4)[:, None]*.001 + np.arange(96)[None, :]*1e-6
    frame.drop_head, frame.drop_tail = drop_head, drop_tail
    return frame


def unpack(mod, message):
    return np.frombuffer(message.data, dtype=mod.POINT_DTYPE).reshape(message.height, message.width)


def seconds(stamp):
    return stamp.sec + stamp.nanosec*1e-9


@pytest.mark.parametrize('scale', [.25, 1., 2., 4.])
@pytest.mark.parametrize('shift,head,tail', [(0., 0, 0), (.00456, 1, 1), (-.00004, 0, 1)])
def test_acquisition_offsets_scale_with_shift_and_missing_blocks(bridge_module, scale, shift, head, tail):
    mod = bridge_module
    frame = make_frame(mod, shift=shift, drop_head=head, drop_tail=tail)
    original = frame.timestamp.copy()
    message = mod.frame_to_msg(frame, 1000., rate_scale=scale)
    points = unpack(mod, message)
    expected = 1000. + (original[frame.rows]-frame.t_header)/scale
    np.testing.assert_allclose(points['timestamp'], expected, rtol=0., atol=2e-13)
    np.testing.assert_array_equal(frame.timestamp, original)
    assert (message.height, message.width) == (4-head-tail, 96)
    assert message.point_step == 27
    assert message.row_step == 27*96
    assert len(message.data) == message.height*message.row_step
    assert seconds(message.header.stamp) == 1000.


def test_default_frame_to_msg_retains_one_times_speed(bridge_module):
    mod = bridge_module
    frame = make_frame(mod)
    result = mod.frame_to_msg(frame, 1000.)
    np.testing.assert_allclose(unpack(mod, result)['timestamp'],
                               frame.timestamp[frame.rows]-frame.t_header+1000., rtol=0., atol=1e-12)


@pytest.mark.parametrize('timestamp,sec,nanosec', [(7.9999999996, 8, 0),
                                                (-.0000000001, 0, 0),
                                                (-.1, -1, 900_000_000),
                                                (0., 0, 0)])
def test_stamp_rounding_normalizes_nanoseconds(bridge_module, timestamp, sec, nanosec):
    stamp = bridge_module.to_stamp(timestamp)
    assert (stamp.sec, stamp.nanosec) == (sec, nanosec)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_stamps_are_rejected(bridge_module, value):
    with pytest.raises(ValueError):
        bridge_module.to_stamp(value)


@pytest.mark.parametrize('scale', [0., -1., float('nan'), float('inf'), -float('inf')])
def test_invalid_speed_is_rejected_without_changing_clock(bridge_module, monkeypatch, clock, scale):
    mod = bridge_module
    bridge = make_bridge(mod, monkeypatch, clock)
    bridge.wall_time_for(10.)
    before = list(bridge._time_segments)
    with pytest.raises(ValueError):
        bridge.rate_scale = scale
    assert bridge.rate_scale == 1.
    assert bridge._time_segments == before
    with pytest.raises(ValueError):
        mod.frame_to_msg(make_frame(mod), 1000., rate_scale=scale)


@pytest.mark.parametrize('scale', [.25, 1., 2., 4.])
def test_ground_truth_stamp_matches_requested_sample_not_shifted_header(bridge_module, monkeypatch, clock, scale):
    mod = bridge_module
    bridge = make_bridge(mod, monkeypatch, clock, scale=scale)
    frame = make_frame(mod)
    bridge.wall_time_for(frame.t_start)
    bridge.on_frame('lidar1', frame)
    cloud = bridge.pubs['lidar1'].messages[-1]
    truth = bridge.pub_gt_ball.messages[-1]
    assert bridge.gt_requested == [frame.t_start]
    assert seconds(truth.header.stamp) == pytest.approx(1000., abs=1e-9)
    assert seconds(cloud.header.stamp) == pytest.approx(1000.+.00456/scale, abs=1e-9)
    points = unpack(mod, cloud)
    np.testing.assert_allclose(points['timestamp'], 1000.+(frame.timestamp[frame.rows]-10.)/scale,
                               rtol=0., atol=2e-13)
    assert (truth.point.x, truth.point.y, truth.point.z) == (1., 2., 3.)


def test_speed_changes_keep_current_mapping_and_acquired_timestamps(bridge_module, monkeypatch, clock):
    mod = bridge_module
    bridge = make_bridge(mod, monkeypatch, clock)
    assert bridge.wall_time_for(10.) == 1000.
    clock.now = 1000.1
    current = bridge.sim_time_for(clock.now)
    old_times = bridge.wall_time_for(np.array([10., 10.02, 10.08]))
    bridge.rate_scale = 4.
    assert bridge.sim_time_for(clock.now) == pytest.approx(current)
    assert bridge.wall_time_for(current) == pytest.approx(clock.now)
    np.testing.assert_array_equal(bridge.wall_time_for(np.array([10., 10.02, 10.08])), old_times)
    assert bridge.wall_time_for(current+.04) == pytest.approx(1000.11)
    assert bridge.sim_time_for(1000.05) == pytest.approx(10.05)
    clock.now = 1000.2
    bridge.rate_scale = .25
    assert bridge.wall_time_for(current+.44) == pytest.approx(1000.36)


def test_frame_crossing_speed_change_maps_each_acquisition_segment(bridge_module, monkeypatch, clock):
    mod = bridge_module
    bridge = make_bridge(mod, monkeypatch, clock)
    bridge.wall_time_for(10.)
    clock.now = 1000.002
    bridge.rate_scale = 2.
    frame = make_frame(mod, shift=.00456, drop_head=0, drop_tail=0)
    message = mod.frame_to_msg(frame, bridge.wall_time_for(frame.t_header),
                               rate_scale=bridge.rate_scale, time_mapper=bridge.wall_time_for)
    stamps = frame.timestamp
    boundary = bridge.t_sim0
    expected = np.where(stamps < boundary, 1000.+stamps-10.,
                        1000.002+(stamps-boundary)/2.)
    np.testing.assert_allclose(unpack(mod, message)['timestamp'], expected, rtol=0., atol=3e-13)


def test_before_observation_hook_paces_and_restores_previous_hook(bridge_module, monkeypatch, clock):
    mod = bridge_module
    previous = lambda t: None
    bridge = make_bridge(mod, monkeypatch, clock, realtime=True, previous_hook=previous)
    bridge.wall_time_for(10.)
    assert bridge.engine.before_observation == bridge.before_observation
    bridge.engine.before_observation(10.005)
    assert clock.now == pytest.approx(1000.005)
    assert clock.spins[-1] == 0.
    assert bridge.destroy_node()
    assert bridge.engine.before_observation is previous


def test_historical_observation_does_not_spin_or_advance_clock(bridge_module, monkeypatch, clock):
    bridge = make_bridge(bridge_module, monkeypatch, clock, realtime=True)
    bridge.engine.physics_time = 10.002
    bridge.before_observation(10.001)
    bridge.before_observation(9.999)
    assert clock.spins == []
    assert clock.now == 1000.


def test_destroy_preserves_replacement_hook(bridge_module, monkeypatch, clock):
    bridge = make_bridge(bridge_module, monkeypatch, clock)
    replacement = lambda t: None
    bridge.engine.before_observation = replacement
    bridge.destroy_node()
    assert bridge.engine.before_observation is replacement


def test_pacing_recomputes_target_after_runtime_speed_change(bridge_module, monkeypatch, clock):
    bridge = make_bridge(bridge_module, monkeypatch, clock, realtime=True)
    bridge.wall_time_for(10.)
    initial = clock.now
    def spin(dt):
        clock.spins.append(dt)
        clock.now += dt
        if len(clock.spins) == 1:
            bridge.rate_scale = 4.
    bridge.spin = spin
    bridge.pace_to(10.01)
    assert clock.now-initial == pytest.approx(.002+.008/4., abs=1e-11)


def test_on_frame_preserves_acquisition_clock_when_speed_changes_during_wait(bridge_module, monkeypatch, clock):
    mod = bridge_module
    bridge = make_bridge(mod, monkeypatch, clock, realtime=True)
    bridge.wall_time_for(10.)
    def spin(dt):
        clock.spins.append(dt)
        clock.now += dt
        if len(clock.spins) == 1:
            bridge.rate_scale = 4.
    bridge.spin = spin
    frame = make_frame(mod, drop_head=0, drop_tail=0)
    bridge.on_frame('lidar1', frame)
    assert bridge.rate_scale == 4.
    assert clock.now == pytest.approx(1000.+.002+.115/4., abs=1e-11)
    cloud = bridge.pubs['lidar1'].messages[-1]
    np.testing.assert_allclose(unpack(mod, cloud)['timestamp'],
                               bridge.wall_time_for(frame.timestamp), rtol=0., atol=1e-12)
    assert seconds(cloud.header.stamp) == pytest.approx(bridge.wall_time_for(frame.t_header), abs=1e-9)
    assert seconds(bridge.pub_gt_ball.messages[-1].header.stamp) == 1000.


@pytest.mark.parametrize('scale', [.25, 1., 2., 4.])
def test_real_engine_and_bridge_receive_commands_before_overlapping_observations(
        bridge_module, monkeypatch, clock, scale):
    mod = bridge_module
    monkeypatch.setattr(mod, 'time', types.SimpleNamespace(time=lambda: clock.now))
    e = production_engine()
    bridge = mod.SimBridge(e, realtime=True, rate_scale=scale, target_sign=1., publish_difop=False)
    bridge.wall_time_for(0.)
    # These receipts straddle first-frame chunks and the second sweep's overlap.
    commands = [(.0114, 70.), (.0459, 40.), (.0502, 60.), (.0801, 20.)]
    queued = [(bridge.wall_time_for(t), a) for t, a in commands]
    received = []

    def spin(dt):
        stop = clock.now + dt
        while queued and queued[0][0] <= stop + 1e-12:
            clock.now, angle = queued.pop(0)
            bridge.on_target(types.SimpleNamespace(data=angle))
            received.append((e.t, e.keeper.last_target_t))
        clock.now = max(clock.now, stop)

    bridge.spin = spin
    frames = []
    for _ in range(3):
        key, frame = e.step_to_next_frame()
        bridge.on_frame(key, frame)
        frames.append(frame)
    assert len(received) == 4
    np.testing.assert_allclose([t for t, _ in received], [t for t, _ in commands], rtol=0., atol=2e-12)
    np.testing.assert_allclose([t for _, t in received], [t for t, _ in commands], rtol=0., atol=2e-12)

    reference = production_engine()
    for t, angle in commands:
        reference.schedule(t, lambda t=t, angle=angle: reference.command_keeper(angle, t))
    reference.scene_update(e.t)
    for sensor in e.sensors.values():
        for t, observed in sensor.samples:
            assert observed == pytest.approx(reference.ground_truth(t)['keeper_angle_deg'], abs=1e-8)
    for frame in frames:
        cloud = next(m for pub in bridge.pubs.values() for m in pub.messages
                     if abs(seconds(m.header.stamp)-bridge.wall_time_for(frame.t_header)) < 1e-8)
        expected = bridge.wall_time_for(frame.to_structured()['timestamp'])
        np.testing.assert_allclose(unpack(mod, cloud)['timestamp'], expected, rtol=0., atol=1e-10)
    bridge.destroy_node()


def backend_with_bridge(bridge):
    """Run real Backend control methods without Godot/process construction."""
    tree = ast.parse((ROOT/'rk_sim/server.py').read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Backend']
    namespace = dict(np=np)
    exec(compile(tree, str(ROOT/'rk_sim/server.py'), 'exec'), namespace)
    backend = namespace['Backend'].__new__(namespace['Backend'])
    backend.link = types.SimpleNamespace(node=bridge)
    backend.gl = types.SimpleNamespace(reset_pace=lambda: None, rtf=1.)
    backend.rtf = 1.
    backend.paused = False
    backend.session = None
    backend.dirty = {}
    backend.mode, backend.prev_mode = 'dev', None
    backend.log = lambda message: None
    backend.toast = lambda *args, **kwargs: None
    backend._save_settings = lambda: None
    return backend


def test_real_backend_speed_change_preserves_bridge_clock(bridge_module, monkeypatch, clock):
    bridge = make_bridge(bridge_module, monkeypatch, clock)
    backend = backend_with_bridge(bridge)
    bridge.wall_time_for(10.)
    clock.now = 1000.1
    backend.set_rtf(4.)
    assert bridge.rate_scale == 4.
    assert bridge.t_wall0 == clock.now
    assert bridge.wall_time_for(10.05) == pytest.approx(1000.05)
    assert bridge.wall_time_for(10.14) == pytest.approx(1000.11)
    with pytest.raises(ValueError):
        backend.set_rtf(float('nan'))
    assert bridge.rate_scale == backend.rtf == 4.


def test_pause_gates_subscription_override_and_direct_target(bridge_module, monkeypatch, clock):
    bridge = make_bridge(bridge_module, monkeypatch, clock)
    calls = []
    bridge.engine.command_keeper = lambda *args, **kwargs: calls.append((args, kwargs))
    original_target = bridge.on_target
    bridge.on_target = lambda message: calls.append(message.data)  # RosLink-style override
    bridge.set_paused(True)
    for _ in range(10):
        clock.now += 1.
        bridge._receive_target(types.SimpleNamespace(data=70.))
        original_target(types.SimpleNamespace(data=70.))
    assert calls == []
    assert bridge.engine.t == 10.
    assert bridge.sim_time_for(clock.now) == 10.
    bridge.set_paused(False)
    bridge._receive_target(types.SimpleNamespace(data=20.))
    assert calls == [20.]


@pytest.mark.parametrize('motor_deg, screen_deg', [(82.5, -82.), (-82.5, 82.), (82., -82.), (83., -83.)])
def test_target_conversion_preserves_motor_sign_and_normalizes_legacy_zones(
        bridge_module, monkeypatch, clock, motor_deg, screen_deg):
    bridge = make_bridge(bridge_module, monkeypatch, clock)
    calls = []
    bridge.engine.command_keeper = lambda angle, t_cmd: calls.append(angle)
    bridge._receive_target(types.SimpleNamespace(data=motor_deg))
    assert calls == [screen_deg]


def test_home_back_and_test_completion_share_pause_clock(bridge_module, monkeypatch, clock):
    bridge = make_bridge(bridge_module, monkeypatch, clock)
    backend = backend_with_bridge(bridge)
    bridge.wall_time_for(10.)
    backend.go_home()
    assert backend.paused and bridge.paused and backend.mode is None
    clock.now += 10.
    backend.on_action('back')
    assert not backend.paused and not bridge.paused and backend.mode == 'dev'
    assert bridge.sim_time_for(clock.now) == 10.
    backend.session = types.SimpleNamespace(done=False, finish=lambda reason: {'ok': True})
    backend.finish_test('완료')
    assert backend.paused and bridge.paused
    assert backend.test_result == {'ok': True}


def test_long_pause_trims_future_anchor_and_preserves_real_overlap_ground_truth(
        bridge_module, monkeypatch, clock):
    mod = bridge_module
    monkeypatch.setattr(mod, 'time', types.SimpleNamespace(time=lambda: clock.now))
    e = production_engine()
    bridge = mod.SimBridge(e, realtime=True, rate_scale=1., target_sign=1., publish_difop=False)
    backend = backend_with_bridge(bridge)
    bridge.wall_time_for(0.)
    e.place_ball([8.5, 0., .29])
    e.command_keeper(70., 0.)
    e._world.advance_to(.251)  # Current acquisition ends before publication wait.
    e.next_frame = dict(lidar1=.2, lidar2=.25)
    original_gt = e.ground_truth(.2)
    old_times = bridge.wall_time_for(np.array([.2, .25, .251]))
    clock.now = 1000.267
    backend.set_rtf(2.)
    assert bridge._time_segments[-1][0] == pytest.approx(.267)
    backend.set_paused(True)
    frozen = e.physics_time
    history_len = len(e._world._times)
    calls = []
    real_command = e.command_keeper
    def command(*args, **kwargs):
        calls.append((args, kwargs))
        return real_command(*args, **kwargs)
    e.command_keeper = command
    for _ in range(10):
        clock.now += 1.
        bridge._receive_target(types.SimpleNamespace(data=-70.))
        bridge.on_target(types.SimpleNamespace(data=-70.))
    assert calls == []
    assert e.physics_time == frozen == pytest.approx(.251)
    assert len(e._world._times) == history_len
    segments_before = list(bridge._time_segments)
    backend.set_rtf(.25)
    assert bridge._time_segments == segments_before
    backend.set_paused(False)
    starts = [seg[0] for seg in bridge._time_segments]
    assert starts == sorted(starts)
    assert max(starts) == pytest.approx(frozen)
    np.testing.assert_array_equal(bridge.wall_time_for(np.array([.2, .25, .251])), old_times)
    assert bridge.sim_time_for(1005.267) == pytest.approx(frozen)
    assert bridge.sim_time_for(clock.now) == pytest.approx(frozen)
    resumed_at = clock.now
    assert bridge.wall_time_for(.252) == pytest.approx(resumed_at+.001/.25)

    def spin(dt):
        clock.spins.append(dt)
        clock.now += dt
    bridge.spin = spin
    key, frame = e.step_to_next_frame()
    bridge.on_frame(key, frame)
    assert frame.t_start == .2
    assert .3 <= e.physics_time < .301
    assert e.ground_truth(.2) == original_gt
    truth = bridge.pub_gt_ball.messages[-1]
    assert seconds(truth.header.stamp) == pytest.approx(old_times[0])
    cloud = bridge.pubs[key].messages[-1]
    timestamps = unpack(mod, cloud)['timestamp']
    np.testing.assert_allclose(timestamps, bridge.wall_time_for(frame.to_structured()['timestamp']),
                               rtol=0., atol=1e-10)
    assert timestamps.min() < resumed_at-9.
    assert timestamps.max() <= clock.now+1e-9
    bridge.destroy_node()


def test_pause_before_first_clock_anchor_keeps_segments_sorted(bridge_module, monkeypatch, clock):
    bridge = make_bridge(bridge_module, monkeypatch, clock)
    bridge.engine.t = .251
    bridge.wall_time_for(.4)
    before = bridge.wall_time_for(np.array([.2, .25, .251]))
    bridge.set_paused(True)
    clock.now += 10.
    bridge.set_paused(False)
    assert [s[0] for s in bridge._time_segments] == sorted(s[0] for s in bridge._time_segments)
    np.testing.assert_array_equal(bridge.wall_time_for(np.array([.2, .25, .251])), before)
    assert bridge.wall_time_for(.252) == pytest.approx(clock.now+.001)


def test_published_difop_uses_each_simulated_devices_actual_calibration(bridge_module,monkeypatch):
    from rk_sim.airy_geometry import load_calibration,difop_packet
    mod=bridge_module
    monkeypatch.setattr(mod,'time',types.SimpleNamespace(time=lambda:1234.25))
    packets={}
    def packet():
        return types.SimpleNamespace(header=types.SimpleNamespace(stamp=None,frame_id=''))
    sensors={key:types.SimpleNamespace(frame_id=f'airy{sid}_link',p=types.SimpleNamespace(calibration=load_calibration(key)))
             for sid,key in enumerate(('lidar1','lidar2'),1)}
    pubs={key:types.SimpleNamespace(publish=lambda msg,key=key:packets.__setitem__(key,msg)) for key in sensors}
    bridge=types.SimpleNamespace(publish_difop=True,_difop_next=0.,pub_difop=pubs,_RslidarPacket=packet,
                                 engine=types.SimpleNamespace(sensors=sensors))
    mod.SimBridge.maybe_publish_difop(bridge)
    assert set(packets)==set(sensors)
    for key,msg in packets.items():
        assert msg.header.frame_id==sensors[key].frame_id and msg.is_difop==1
        assert bytes(msg.data)==difop_packet(sensors[key].p.calibration,1234.25)
    assert bytes(packets['lidar1'].data)!=bytes(packets['lidar2'].data)
