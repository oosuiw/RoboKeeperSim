"""시뮬레이션 엔진: 씬 + 두 Airy + 공 + 키퍼를 하나의 시뮬레이션 시계로 돈다.

프레임 일정: lidar1 은 t = k*0.1, lidar2 는 t = k*0.1 + phase(기본 0.05). 각 프레임은 100 ms 스윕이고
센서 모델이 chunk 마다 scene_update(t) 를 불러 공·몸통을 그 시각의 기록된 포즈로 옮긴다.
물리는 고정 시간 격자에서만 전진하고, 겹치는 스캔의 과거 조회는 상태를 바꾸지 않는다.
결과 프레임은 콜백(on_frame)으로 넘긴다. ROS 발행은 ros_bridge 가 담당하고 엔진은 ROS 비의존.
"""
from bisect import bisect_right

from pathlib import Path

import numpy as np
import yaml

from .ball import BallParams
from .keeper import KeeperModel
from .keeper_shape import KeeperShape
from .world import WorldTimeline

_MOUNTS = yaml.safe_load((Path(__file__).resolve().parents[1] / 'config/sim_dual_lidar_calibration.yaml').read_text())
DEFAULT_MOUNTS = {
    f'lidar{sid}': dict(xyz=_MOUNTS[f'lidar{sid}_xyz'], rpy=_MOUNTS[f'lidar{sid}_rpy'],
                       frame=f'airy{sid}_link', sensor_id=sid) for sid in (1, 2)
}


class Engine:
    ball_response = None

    def __init__(self, pattern_npz, scene_params=None, mounts=None, phase_s=None, sensor_kw=None, timing=None, timing_enabled=True,
                 ball_params=None, keeper=None, seed=0, timing_profile=None):
        # Pure timing/history tests can import the engine without loading CUDA.
        from . import rgl, scene as sc, airy

        kw = dict(chunk_blocks=15, range_noise_sd=0.01, beam_div_deg=0.2)
        kw.update(sensor_kw or {})
        from .response_mode import response_mode
        self.response_mode = response_mode(kw)
        kw.pop('empirical_ball', None)
        kw.pop('ball_response', None)
        if self.response_mode != 'raycast':
            from .ball_response import BallResponse, RADIUS
            params = dict(sc.DEFAULT_PARAMS, **(scene_params or {}))
            if (not np.isclose(params['ball_radius'], RADIUS, rtol=0., atol=1e-6)
                    or params['floor_z'] != 0. or mounts is not None
                    or (ball_params is not None and (abs(ball_params.radius-RADIUS) > 1e-6 or ball_params.floor_z != 0.))):
                raise ValueError('Empirical Airy mode requires default mounts, floor 0, 69 cm circumference and GPU capture')
            if self.response_mode == 'kick_v3':
                from .vertical_response import VerticalResponse
                self.ball_response = VerticalResponse(seed)
            elif self.response_mode == 'kick_v2':
                from .kick_response import KickResponse
                self.ball_response = KickResponse(seed)
            else:
                self.ball_response = BallResponse(seed)
        rgl.configure_logging()
        self.scene = sc.Scene(scene_params)
        mounts = mounts or DEFAULT_MOUNTS
        from .timing import TimingModel
        self.timing = timing if isinstance(timing, TimingModel) else TimingModel(
            timing, seed=seed, enabled=timing_enabled, profile=timing_profile)
        self.window_delivery = kw.pop('window_delivery', False)
        self.inactive_tail = {}
        self.sensors = {}
        for key, m in mounts.items():
            T = airy.pose_xyz_rpy(m['xyz'], m['rpy'])
            pattern = airy.AiryPattern(pattern_npz, key)
            if self.window_delivery:
                self.inactive_tail[key] = pattern.trim_inactive_tail()
            self.sensors[key] = airy.AirySensor(pattern, T, m['sensor_id'], m['frame'],
                                                seed=seed + m['sensor_id'], **kw)
        self.phase = {'lidar1': 0.0, 'lidar2': self.timing.phase if phase_s is None else phase_s}
        self.period = self.timing.period
        self.ball_params = ball_params or BallParams(radius=self.scene.p['ball_radius'], floor_z=self.scene.p['floor_z'])
        self.keeper = keeper or KeeperModel()
        self.next_frame = {k: self.phase[k] for k in self.sensors}
        self.rng = np.random.default_rng(seed)
        self.events = []
        self.kicker = None
        self.kicker_t0, self.kicker_c0, self._kicker_frame = None, 0.0, -1
        self._kicker_times, self._kicker_states = [0.0], [(None, None, 0.0)]
        self.net_x = self.scene.p['goal_x'] - 1.0        # 골망: 이 x 를 지나면 공을 치운다 (벽을 뚫고 날아가지 않게)
        self.before_observation = None                 # realtime bridge: poll commands before advancing physics
        self._world = WorldTimeline(self.keeper, self.ball_params, self._collide_body,
                                    retire=self._retire_ball, initial_ball=self.scene.ball_center)

    @property
    def t(self):
        return self._world.time

    @property
    def physics_time(self):
        return self._world.time

    @property
    def ball(self):
        return self._world.ball

    # ---- 물체 제어 ----
    def launch_ball(self, pos, vel, spin=(0, 0, 0), t0=None, knuckle=None):
        t0 = self.t if t0 is None else float(t0)
        if not np.isfinite(t0):
            raise ValueError('Ball launch time must be finite')
        if t0 > self.t + 1e-10:
            self.schedule(t0, lambda: self.launch_ball(pos, vel, spin, t0=t0, knuckle=knuckle))
            return
        if t0 < self.t - 1e-10:
            raise ValueError('Cannot launch a ball in an already acquired scene')
        self._world.launch_ball(pos, vel, spin, knuckle)
        self.scene.set_ball(pos)
        if getattr(self, 'response_mode', None) in ('kick_v2', 'kick_v3'):
            grounded = abs(pos[2] - self.ball_params.floor_z - self.ball_params.radius) < 1e-6
            self.ball_response.set_launch(pos, vel, t0, grounded)
        self.events.append(('launch', t0, dict(pos=list(map(float, pos)), vel=list(map(float, vel)))))

    BODY_RESTITUTION = 0.55       # 몸통(패드)에 맞은 공의 법선 반발 계수 (가정)
    BODY_FRICTION = 0.75          # 접선 속도 유지 비율 (가정)

    def _collide_body(self, pos, vel):
        """Physical contact at the integration time; rendering transforms are not physics inputs."""
        shape = getattr(self.scene, 'keeper_shape', None)
        if shape is None:
            shape = self.scene.keeper_shape = KeeperShape(self.scene.p)
        radius = self.scene.p['ball_radius']
        if abs(pos[0] - self.scene.pivot[0]) >= shape.half_depth + radius:
            return pos, vel, False
        a = np.radians(-self.keeper.angle)
        R = np.array([[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]])
        contact = shape.contact(R.T @ (pos - self.scene.pivot), radius)
        if contact is None:
            return pos, vel, False
        n_b, push = contact
        n = R @ n_b
        pos = pos + n * push
        vn = float(np.dot(vel, n))
        if vn < 0.0:
            vt = vel - vn * n
            vel = vt * self.BODY_FRICTION - vn * self.BODY_RESTITUTION * n
        return pos, vel, True

    def place_ball(self, pos):
        self._world.place_ball(pos)
        self.scene.set_ball(pos)

    def remove_ball(self):
        self._world.remove_ball()
        self.scene.hide_ball()

    def _retire_ball(self, ball, t):
        if ball.pos[0] < self.net_x:
            self.events.append(('net', t, dict(pos=ball.pos.tolist())))
            self._world.remove_ball()
        elif ball.pos[0] > self.scene.p.get('wall_front_x', 12.3) + 1.0:
            self._world.remove_ball()

    def schedule(self, t, callback):
        """Register scripted actions before acquiring scans, never retroactively."""
        self._world.schedule(t, callback)

    def schedule_observation(self, t, callback):
        """Deliver on the next physics tick without splitting an integration step."""
        self.schedule(self._world.grid_end(t), callback)

    def command_keeper(self, angle_deg, t_cmd=None):
        t_cmd = self.t if t_cmd is None else float(t_cmd)
        if t_cmd < self.t - 1e-10:
            raise ValueError('Keeper command predates already simulated physics')
        self._world.advance_to(t_cmd)
        return self.keeper.command(angle_deg, t_cmd)

    # ---- 키커 ----
    def set_kicker(self, placed, t_anim0=None, t_clip0=0.0):
        """placed: mocap.Placed. t_anim0 None 이면 정지(클립 t_clip0 프레임), 아니면 엔진 시각 t_anim0 에 클립 t_clip0 부터 재생."""
        self.kicker = placed
        self.kicker_t0, self.kicker_c0 = t_anim0, float(t_clip0)
        self._remember_kicker()
        self._kicker_frame = -1
        self.scene.ensure_kicker(placed.radius)
        self._update_kicker(self.t, force=True)

    def start_kicker(self, t_anim0, t_clip0):
        self.kicker_t0, self.kicker_c0 = float(t_anim0), float(t_clip0)
        self._remember_kicker()

    def clear_kicker(self):
        self.kicker = None
        self._remember_kicker()
        self.scene.hide_kicker()

    def _remember_kicker(self):
        self._kicker_times.append(self.t)
        self._kicker_states.append((self.kicker, self.kicker_t0, self.kicker_c0))
        self._kicker_frame = -1
        # 관측 이력 창(_world.history_seconds) 보다 오래된 상태는 버림 (창 시작 시점의 상태 하나는 남김)
        cutoff = self.t - self._world.history_seconds
        i = max(0, bisect_right(self._kicker_times, cutoff) - 1)
        if i > 0:
            del self._kicker_times[:i], self._kicker_states[:i]

    def kicker_clip_time(self, t_abs):
        if self.kicker is None:
            return None
        if self.kicker_t0 is None:
            return self.kicker_c0
        return self.kicker_c0 + (t_abs - self.kicker_t0)

    def _update_kicker(self, t_abs, force=False):
        index = max(0, bisect_right(self._kicker_times, t_abs) - 1)
        placed, t0, c0 = self._kicker_states[index]
        if placed is None:
            self.scene.hide_kicker()
            self._kicker_frame = -1
            return
        tc = c0 if t0 is None else c0 + t_abs - t0
        f = (id(placed), placed.frame_index(tc))
        if f != self._kicker_frame or force:
            self._kicker_frame = f
            self.scene.ensure_kicker(placed.radius)
            self.scene.set_kicker_pose(placed.pose(tc))

    def _ensure_physics(self, t_abs):
        boundary = self._world.grid_end(t_abs)
        if boundary > self.t + 1e-12:
            if self.before_observation is not None:
                self.before_observation(boundary)
            if boundary > self.t + 1e-12:
                self._world.advance_to(boundary)

    def scene_update(self, t_abs):
        """센서 chunk 시각마다 호출: 공·몸통·키커를 t_abs 의 포즈로."""
        self._ensure_physics(t_abs)
        state = self._world.sample(t_abs)
        if 'ball_center' in state:
            self.scene.set_ball(state['ball_center'])
        else:
            self.scene.hide_ball()
        self.scene.set_keeper_angle(state['keeper_angle_deg'])
        self._update_kicker(t_abs)

    # ---- 시간 진행 ----
    def next_event_time(self):
        return min(self.next_frame.values())

    def step_to_next_frame(self):
        """Return the next frame; physics reaches the first grid boundary at/after sweep end."""
        key = min(self.next_frame, key=self.next_frame.get)
        t0 = self.next_frame[key]
        s = self.sensors[key]
        fr = s.capture(t0, scene_update=self.scene_update)
        if self.ball_response is not None:
            self._ensure_physics(float(fr.timestamp.max()))
            if getattr(self, 'response_mode', None) == 'kick_v3':
                self.ball_response.apply_sweep(s, fr, self._world.ball_samples)
            else:
                centers, grounded = self._world.ball_samples(fr.timestamp.ravel())
                self.ball_response.apply(s, fr, centers, grounded)
        self.next_frame[key] = t0 + self.period
        # 실기 타이밍: 헤더 지터, 앞/뒤 블록 결손, 헤더 이동, 발행 지연
        ev = self.timing.stamp_frame(key, t0, block_dt=s.p.block_dt)
        fr.drop_head, fr.drop_tail = ev['drop_head'], ev['drop_tail']
        if getattr(self, 'window_delivery', False):
            # Packet loss refers to the original full revolution.
            fr.drop_tail = max(0, fr.drop_tail - self.inactive_tail[key])
        if fr.drop_head:
            fr.xyz[:fr.drop_head] = np.nan; fr.distance[:fr.drop_head] = np.nan
            fr.intensity[:fr.drop_head] = np.nan; fr.entity[:fr.drop_head] = 0
        if fr.drop_tail:
            fr.xyz[-fr.drop_tail:] = np.nan; fr.distance[-fr.drop_tail:] = np.nan
            fr.intensity[-fr.drop_tail:] = np.nan; fr.entity[-fr.drop_tail:] = 0
        fr.t_header, fr.t_emit = ev['t_header'], ev['t_emit']
        if getattr(self, 'window_delivery', False):
            # Local inference gets the scan when its sensor window closes.
            # Never infer from a point whose measurement is still in the future.
            fr.t_emit = max(t0 + s.p.frame_period, float(fr.timestamp.max()))
            # Preserve the input scale of the original policy. This fixed
            # reference needs no future sensor data or driver delay sample.
            fr.feature_reference = t0 + .117
        # Restore presentation to the current endpoint after past-time chunks.
        self._ensure_physics(max(self.t, t0 + s.p.frame_period))
        self.scene_update(self.t)
        return key, fr

    def run_until(self, t_end, on_frame):
        while self.next_event_time() < t_end:
            key, fr = self.step_to_next_frame()
            on_frame(key, fr)
        # 센서 프레임이 없어도 물체 상태는 t_end 까지 전진
        self.scene_update(max(self.t, t_end))

    # ---- 정답 ----
    def ground_truth(self, t_abs):
        return self._world.sample(t_abs)

    def destroy(self):
        for s in self.sensors.values():
            s.destroy()
        self.scene.destroy()
