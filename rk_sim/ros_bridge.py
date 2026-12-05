"""ROS 2 브리지: 엔진 프레임 → /lidar1/points, /lidar2/points (실기 rslidar_sdk 출력과 같은 레이아웃).

- PointCloud2: height=900(블록, 결손 때 859~899), width=96(링), point_step=27, 필드 x,y,z,intensity,ring,timestamp,feature.
  frame_id airy1_link / airy2_link, header.stamp = 프레임 시작 시각(+bag 에서 잰 지터·이동), 발행은 헤더 + ~117 ms. 미반환은 NaN.
- 실시간 모드: 벽시계로 페이싱하고 header 는 벽시계 시각. 실기 스택(interleaver stamp_with_now, 교차 발행, 인지)을
  그대로 붙일 수 있다. TF 는 실기 active_lidar_tf_publisher 가 내므로 기본은 발행하지 않음(--tf 로 켬).
- 정답: /ground_truth/ball (PointStamped, base_link), /ground_truth/keeper_angle (Float64), /sim/events (String JSON).
- 구독: /robokeeper/infer/target_angle_deg (Float64, 모터각) → 키퍼 모델 명령(화면각). 실기 output_angle_sign=-1 규약
  (모터각 = -화면각) 을 되돌리기 위해 target_sign=-1 을 곱한다. 엔진·정답 토픽의 키퍼각은 모두 화면각이다.
"""
import array, json, time
import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Float64, String
from geometry_msgs.msg import PointStamped, TransformStamped
from tf2_msgs.msg import TFMessage

from .airy import POINT_DTYPE
from .airy_geometry import difop_packet
from .keeper import ACCEPT_DEG

FIELDS = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
          PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
          PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
          PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
          PointField(name='ring', offset=16, datatype=PointField.UINT16, count=1),
          PointField(name='timestamp', offset=18, datatype=PointField.FLOAT64, count=1),
          PointField(name='feature', offset=26, datatype=PointField.UINT8, count=1)]


def to_stamp(t):
    t = float(t)
    if not np.isfinite(t):
        raise ValueError('ROS timestamp must be finite')
    sec = int(np.floor(t))
    carry, nanosec = divmod(int(round((t - sec) * 1e9)), 1_000_000_000)
    from builtin_interfaces.msg import Time
    return Time(sec=sec + carry, nanosec=nanosec)


def frame_to_msg(fr, t_header, rate_scale=1.0, time_mapper=None):
    """AiryFrame → PointCloud2, preserving acquisition time in the header clock.

    Point timestamps are absolute simulation acquisition times, even when the
    header is jittered or shifted after missing blocks. Scale their offsets as
    well as the header. A mapper also preserves earlier clock segments when a
    speed change occurs during acquisition or publication waiting.
    """
    rate_scale = float(rate_scale)
    if not np.isfinite(rate_scale) or rate_scale <= 0.0:
        raise ValueError('rate_scale must be finite and positive')
    arr = fr.to_structured()                       # 결손 행 제거됨 (height 859~900)
    if time_mapper is None:
        arr['timestamp'] = (arr['timestamp'] - fr.t_header) / rate_scale + t_header
    else:
        arr['timestamp'] = time_mapper(arr['timestamp'])
    msg = PointCloud2()
    msg.header.stamp = to_stamp(t_header)
    msg.header.frame_id = fr.frame_id
    msg.height, msg.width = arr.shape
    msg.fields = FIELDS
    msg.is_bigendian = False
    msg.point_step = POINT_DTYPE.itemsize
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = False
    msg.data = array.array('B', arr.tobytes())      # rclpy 가 요소별 검사 없이 받는 빠른 경로
    return msg


class SimBridge(Node):
    def __init__(self, engine, topics=None, publish_tf=False, target_sign=-1.0, realtime=True, rate_scale=1.0,
                 publish_difop=True):
        super().__init__('robokeeper_sim')
        self.engine = engine
        topics = topics or {'lidar1': '/lidar1/points', 'lidar2': '/lidar2/points'}
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pubs = {k: self.create_publisher(PointCloud2, t, qos) for k, t in topics.items()}
        self.pub_gt_ball = self.create_publisher(PointStamped, '/ground_truth/ball', 10)
        self.pub_gt_keeper = self.create_publisher(Float64, '/ground_truth/keeper_angle', 10)
        self.pub_events = self.create_publisher(String, '/sim/events', 10)
        self.publish_tf = publish_tf
        if publish_tf:
            tf_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.pub_tf = self.create_publisher(TFMessage, '/tf_static', tf_qos)
        self.target_sign = target_sign
        self.sub_target = self.create_subscription(Float64, '/robokeeper/infer/target_angle_deg', self._receive_target, 10)
        # 실기 레코더(SensorReadiness)가 요구하는 DIFOP 패킷: 1248 B, 헤더/꼬리/동기 상태/시각. 1 Hz, latched.
        self.publish_difop = publish_difop
        if publish_difop:
            from rslidar_msg.msg import RslidarPacket
            self._RslidarPacket = RslidarPacket
            difop_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.pub_difop = {k: self.create_publisher(RslidarPacket, f'/{k}/rslidar_packets_difop', difop_qos) for k in topics}
            self._difop_next = 0.0
        self.realtime = realtime
        self.t_wall0 = None
        self.t_sim0 = None
        self._time_segments = []
        self._pause_intervals = []
        self.paused = False
        self.rate_scale = rate_scale
        self.n_pub = {k: 0 for k in topics}
        # 대기 중 콜백 처리 방법. 다른 노드와 함께 돌릴 때는 executor.spin_once 로 바꿔 끼운다(run_batch 참고).
        self.spin = lambda timeout: rclpy.spin_once(self, timeout_sec=timeout)
        self._previous_observation_hook = getattr(engine, 'before_observation', None)
        self._observation_hook = self.before_observation
        engine.before_observation = self._observation_hook

    def _receive_target(self, msg):
        # RosLink replaces on_target, so the subscription itself owns the gate.
        if not self.paused:
            self.on_target(msg)

    def screen_target(self, motor_deg):
        """Translate a motor angle, including the legacy outer-zone targets."""
        angle = self.target_sign * float(motor_deg)
        if abs(angle) == 82.5:
            return math.copysign(ACCEPT_DEG, angle)
        return angle

    def on_target(self, msg):
        """MLP 목표각(모터각) 수신. 명령 시각은 '수신 벽시계'를 시뮬 시각으로 바꿔 쓴다(엔진이 프레임을 앞서 계산하므로)."""
        if self.paused:
            return
        ang = self.screen_target(msg.data)
        t_cmd = self.sim_time_for(time.time())
        self.engine.command_keeper(ang, t_cmd=t_cmd)
        self.publish_event('target_angle', dict(motor_deg=float(msg.data), keeper_screen_deg=ang, t_cmd_sim=t_cmd))

    def publish_event(self, kind, data):
        m = String()
        m.data = json.dumps(dict(kind=kind, t_sim=self.engine.t, t_wall=time.time(), **data))
        self.pub_events.publish(m)

    def wall_time_for(self, t_sim):
        """Simulation acquisition time → wall time, including speed changes."""
        value = np.asarray(t_sim, dtype=float)
        if self.t_wall0 is None:
            self.t_wall0 = time.time()
            self.t_sim0 = float(value.flat[0])
            self._time_segments.append((self.t_sim0, self.t_wall0, self.rate_scale))
        segments = self._time_segments
        starts = np.array([s[0] for s in segments])
        # A frozen boundary was already acquired before the pause. Only times
        # strictly after it use the resumed wall clock; old overlaps keep stamps.
        idx = np.maximum(np.searchsorted(starts, value, side='left') - 1, 0)
        sim0 = np.array([s[0] for s in segments])[idx]
        wall0 = np.array([s[1] for s in segments])[idx]
        scale = np.array([s[2] for s in segments])[idx]
        result = wall0 + (value - sim0) / scale
        return float(result) if value.ndim == 0 else result

    @property
    def rate_scale(self):
        return self._rate_scale

    @rate_scale.setter
    def rate_scale(self, value):
        value = float(value)
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError('rate_scale must be finite and positive')
        if getattr(self, '_rate_scale', None) == value:
            return
        if getattr(self, 't_wall0', None) is not None and not self.paused:
            # Anchor both clocks at the change, preserving previously acquired
            # timestamps rather than retroactively scaling the entire session.
            now = time.time()
            sim_now = self.sim_time_for(now)
            self.t_wall0, self.t_sim0 = now, sim_now
            self._time_segments.append((sim_now, now, value))
        self._rate_scale = value

    def set_paused(self, on):
        """Freeze receipt time at physical state, preserving acquired clock history."""
        on = bool(on)
        if on == self.paused:
            return
        now = time.time()
        if on:
            frozen = float(getattr(self.engine, 'physics_time', self.engine.t))
            self.wall_time_for(frozen)
            self._pause_intervals.append([now, None, frozen])
        else:
            interval = self._pause_intervals[-1]
            interval[1] = now
            frozen = interval[2]
            # Rate changes during publication waits may have planned an anchor
            # beyond physical time. Those times have not been acquired: discard
            # their mapping before appending the resumed physical boundary.
            history = [s for s in self._time_segments if s[0] < frozen]
            if not history:
                sim0, wall0, scale = self._time_segments[0]
                history = [(frozen, wall0 + (frozen - sim0) / scale, scale)]
            self._time_segments = history
            self._time_segments.append((frozen, now, self.rate_scale))
            self.t_sim0, self.t_wall0 = frozen, now
        self.paused = on

    def pace_to(self, t_sim):
        """Wait before acquisition/publication while receiving target commands."""
        if not self.realtime or self.paused:
            return
        while rclpy.ok():
            dt = self.wall_time_for(t_sim) - time.time()
            if dt <= 0.0:
                break
            self.spin(min(dt, 0.002))

    def before_observation(self, t_sim):
        """Engine hook: never receive new commands during a historical query."""
        if self.paused or t_sim < getattr(self.engine, 'physics_time', self.engine.t) - 1e-12:
            return
        self.pace_to(t_sim)
        if rclpy.ok():
            self.spin(0.0)

    def destroy_node(self):
        if getattr(self.engine, 'before_observation', None) is self._observation_hook:
            self.engine.before_observation = self._previous_observation_hook
        return super().destroy_node()

    def maybe_publish_difop(self):
        if not self.publish_difop:
            return
        now = time.time()
        if now < self._difop_next:
            return
        self._difop_next = now + 1.0
        for k, pub in self.pub_difop.items():
            m = self._RslidarPacket()
            m.header.stamp = to_stamp(now)
            m.header.frame_id = self.engine.sensors[k].frame_id
            m.is_difop = 1
            m.data = array.array('B', difop_packet(self.engine.sensors[k].p.calibration, now))
            pub.publish(m)

    def sim_time_for(self, t_wall):
        if self.t_wall0 is None:
            return self.engine.t
        for start, stop, frozen in reversed(self._pause_intervals):
            if t_wall >= start and (stop is None or t_wall <= stop):
                return frozen
        segments = self._time_segments
        idx = max(np.searchsorted([s[1] for s in segments], t_wall, side='right') - 1, 0)
        sim0, wall0, scale = segments[idx]
        return sim0 + (t_wall - wall0) * scale

    def publish_static_tf(self):
        tfm = TFMessage()
        for key, s in self.engine.sensors.items():
            T = s.T_bs
            ts = TransformStamped()
            ts.header.stamp = to_stamp(time.time())
            ts.header.frame_id = 'base_link'
            ts.child_frame_id = s.frame_id
            ts.transform.translation.x, ts.transform.translation.y, ts.transform.translation.z = map(float, T[:3, 3])
            q = rotmat_to_quat(T[:3, :3])
            ts.transform.rotation.x, ts.transform.rotation.y, ts.transform.rotation.z, ts.transform.rotation.w = map(float, q)
            tfm.transforms.append(ts)
        self.pub_tf.publish(tfm)

    def on_frame(self, key, fr):
        if self.realtime:
            # 실기 드라이버 발행 시점(헤더 + ~117 ms, bag 측정)까지 기다린다
            t_emit = (fr.t_emit if fr.t_emit is not None else
                      fr.t_start + fr.xyz.shape[0] * self.engine.sensors[key].p.block_dt)
            self.pace_to(t_emit)
        if not rclpy.ok():
            return
        t_hdr = self.wall_time_for(fr.t_header)
        self.maybe_publish_difop()
        self.pubs[key].publish(frame_to_msg(fr, t_hdr, rate_scale=self.rate_scale, time_mapper=self.wall_time_for))
        self.n_pub[key] += 1
        gt = self.engine.ground_truth(fr.t_start)
        if 'ball_center' in gt:
            p = PointStamped()
            p.header.stamp = to_stamp(self.wall_time_for(gt.get('t', fr.t_start)))
            p.header.frame_id = 'base_link'
            p.point.x, p.point.y, p.point.z = gt['ball_center']
            self.pub_gt_ball.publish(p)
        self.pub_gt_keeper.publish(Float64(data=float(gt['keeper_angle_deg'])))

    def spin_engine(self, t_end):
        if self.publish_tf:
            self.publish_static_tf()
        eng = self.engine
        while rclpy.ok() and eng.next_event_time() < t_end:
            key, fr = eng.step_to_next_frame()
            self.on_frame(key, fr)
            self.spin(0.0)


def rotmat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return q
