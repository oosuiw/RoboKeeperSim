"""ROS 연동 묶음: SimBridge(점군 발행·목표각 수신) + 실기 스택 상태 구독(타이밍·인지·레코더·MLP)."""
import json
import time

import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String
from geometry_msgs.msg import PointStamped

from .ros_bridge import SimBridge


class RosLink:
    def __init__(self, engine, seq, rate_scale=1.0, difop=True, log=print):
        self.log = log
        self.node = SimBridge(engine, publish_tf=False, rate_scale=rate_scale, publish_difop=difop)
        self.seq = seq
        self.exec = rclpy.executors.SingleThreadedExecutor()
        self.exec.add_node(self.node)
        self.node.spin = lambda timeout: self.exec.spin_once(timeout_sec=timeout)
        self.node.on_target = self._on_target           # 브리지 콜백을 시퀀서로
        n = self.node
        self.status = dict(timing=None, timing_reasons=[], perception=None, perception_track='', recorder='', mlp=None,
                           mlp_t=0.0, target_n=0, ready_n=0, record_n=0)
        n.create_subscription(String, '/dual_lidar/timing_status', self._timing, 10)
        n.create_subscription(String, '/robokeeper/perception/status', self._perception, 10)
        n.create_subscription(String, '/robokeeper/infer/mlp_status', self._mlp, 10)
        n.create_subscription(String, '/robokeeper/recorder/events', self._rec_event, 10)
        n.create_subscription(PointStamped, '/robokeeper/recorder/record_point', self._record_pt, qos_profile_sensor_data)
        n.create_subscription(PointStamped, '/robokeeper/recorder/ready_point', self._ready_pt,
                              QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.domain = __import__('os').environ.get('ROS_DOMAIN_ID', '0')
        self.ok = True
        self.disabled = set()          # 발행 끈 센서(고장 주입)

    def _on_target(self, msg):
        n = self.node
        ang = n.screen_target(msg.data)
        t_cmd = n.sim_time_for(time.time())
        self.status['target_n'] += 1
        self.seq.on_cmd(t_cmd, ang, 'ros')
        n.publish_event('target_angle', dict(motor_deg=float(msg.data), keeper_screen_deg=ang, t_cmd_sim=t_cmd))

    def _timing(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        st = d.get('status')
        self.status['timing'] = st
        self.status['timing_reasons'] = d.get('reasons', [])
        if st in ('OK', 'ERROR', 'WARN'):
            self.seq.met.on_timing(st == 'OK')

    def _perception(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        self.status['perception'] = d.get('status') or d.get('level')
        s = d.get('sensors') or d.get('1') and d
        try:
            tr = [v.get('tracking_state', '') for k, v in d.items() if isinstance(v, dict) and 'tracking_state' in v]
            self.status['perception_track'] = '/'.join(tr)
        except AttributeError:
            pass

    def _mlp(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        self.status['mlp'] = d
        self.status['mlp_t'] = time.time()

    def _rec_event(self, m):
        self.status['recorder'] = m.data[:120]

    def _record_pt(self, m):
        self.status['record_n'] += 1
        self.seq.record_points += 1
        if self.seq.rec is not None and not self.seq.rec.done:
            self.seq.rec.record_points += 1

    def _ready_pt(self, m):
        self.status['ready_n'] += 1
        if not self.seq.ready_seen:
            self.seq.ready_seen = True
            self.log(f'레코더 P1 포착 ({m.point.x:.2f}, {m.point.y:+.2f}, {m.point.z:.2f})')

    def on_frame(self, key, fr):
        if key in self.disabled:
            # 고장 주입: 발행하지 않되 실시간 페이싱은 유지
            self.node.pace_to(fr.t_emit if fr.t_emit is not None else fr.t_start + 0.1)
            return
        self.node.on_frame(key, fr)

    def spin(self, timeout=0.0):
        self.exec.spin_once(timeout_sec=timeout)

    def events(self, kind, data):
        self.node.publish_event(kind, data)

    def close(self):
        try:
            self.node.destroy_node()
        except Exception:        # noqa: BLE001
            pass
