"""실행 조건(cond) 정의, 엔진 생성, 슛 시퀀서. GUI 백엔드(server.py)와 회귀 실행기(tools/run_regress.py)가 함께 쓴다.

cond = {shot, keeper, sensor, scene, ros} (아래 DEFAULT_COND). 시나리오 YAML 의 같은 키로 덮어쓴다.
슛 1회 절차(실기 레코더 상태기계에 맞춤): P1(≈8.5 m) 배치 → hold 동안 정지 → 킥 → 골라인 통과 → settle → 공 제거 → interval → 다음.
"""
import copy
import os

import numpy as np

from . import ball as ballmod
from .indoor400 import RADIUS_M, indoor_params
from .engine import Engine
from .response_mode import response_mode
from . import shots as shotprof
from . import mocap
from .evaluate import Geometry, Metrics, ShotRecord, ZONE_ANGLE
from .keeper import ACCEPT_DEG, KeeperModel
from .scene import DEFAULT_PARAMS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERN = os.path.join(ROOT, 'config', 'airy_pattern.npz')

DEFAULT_COND = dict(
    shot=dict(auto=False, n=10, seed=1, rand_seed=False, x0=8.5, x0_jitter=0.1, y0_jitter=0.1,
              hold=3.0, settle=3.5, interval=1.0, warmup=3.0,
              fixed=False, y=-0.9, h=0.8, speed=24.0, speed_min=15.0, speed_max=30.0, y_min=-1.25, y_max=1.25,
              level='random', spin='random', spin_rate=0.0,
              lv_u12=True, lv_hs=True, lv_amateur=True, lv_pro=True, lv_custom=False,
              kicker=True, runup=1.2, deceive=6.0, kicker_clip='random', kicker_foot='random', kicker_h_min=1.66, kicker_h_max=1.90,
              sp_knuckle=True, sp_straight=True, sp_curve=True, sp_topspin=True, sp_backspin=True,
              h_min=0.25, h_max=1.8, spin_z=0.0, mode='fly'),
    keeper=dict(source='auto', ideal_delay=0.15, ideal_err=0,
                dead_time=0.016, v_max=620.0, a_max=9000.0, limit=ACCEPT_DEG, over_limit='fault',
                recovery_s=2.0, settle_s=2.0, tolerance=1.0, target_rpm=3000, return_rpm=3000),
    sensor=dict(empirical_ball=False, ball_response="auto", beam_div=0.2, n_sub=7, range_noise=0.01, chunk=15, timing=True,
                timing_profile='historical_20261110', dropout_deg=80.0,
                lidar1=True, lidar2=True),
    scene=dict(floor_z=DEFAULT_PARAMS['floor_z'], goal_x=-0.10, goal_width=2.90, goal_height=1.95, goal_depth=1.8,
               body_width=DEFAULT_PARAMS['body_width'], body_length=DEFAULT_PARAMS['body_length'],
               body_front_x=DEFAULT_PARAMS['body_x'] + DEFAULT_PARAMS['body_depth']/2,
               body_depth=DEFAULT_PARAMS['body_depth'], pivot_height=DEFAULT_PARAMS['pivot_height'], ball_radius=RADIUS_M, platform=False, rails=False,
               wall_y=4.5, ceiling_z=3.3, wall_front_x=12.3),
    ros=dict(enabled=True, stack=False, publish_mode='active', difop=True, wait_ready=True, ready_timeout=8.0),
)
SOURCE_KO = {'auto': '자동 (ROS 있으면 MLP, 없으면 이상 응답)', 'ros': 'ROS MLP 토픽', 'ideal': '이상 응답 (정답 구역)',
             'manual': '수동 (키보드)', 'none': '없음'}
MODE_KO = {'fly': '직접 비행', 'bounce': '한 번 바운드', 'roll': '굴림'}


def merge_cond(base, ov):
    out = copy.deepcopy(base)
    for g, d in (ov or {}).items():
        if g in out and isinstance(d, dict):
            out[g].update(d)
    # Older saved settings used a fixed, elevated P1 height.
    out.get('shot', {}).pop('z0', None)
    return out


def scene_params(c):
    s = c['scene']
    p = dict(DEFAULT_PARAMS)
    for k in ('floor_z', 'goal_x', 'goal_width', 'goal_height', 'goal_depth', 'body_width', 'body_length', 'pivot_height',
              'ball_radius', 'wall_y', 'ceiling_z', 'wall_front_x'):
        p[k] = float(s[k])
    # Airy returns were fitted with a 69 cm circumference. Keep the configured
    # indoor radius when the sensor mode is switched back off.
    if response_mode(c.get('sensor', {})) != 'raycast' and p['ball_radius'] == RADIUS_M:
        p['ball_radius'] = ballmod.DEFAULT_BALL_RADIUS
    p['body_depth'] = float(s.get('body_depth', p['body_depth']))
    p['body_x'] = float(s.get('body_front_x', .10)) - p['body_depth']/2
    p['platform'] = dict(x=(1.6, 2.3), y=(-1.5, 1.5), z_top=0.094, thickness=0.03, ignored_by_sensor=2) if s['platform'] else None
    p['rails'] = dict(x=(0.0, 1.8), y_abs=1.5, width=0.06, z=(0.08, 0.17)) if s['rails'] else None
    return p


def make_engine(cond, seed=0):
    if cond['shot'].get('kicker', True):
        mocap.preload()                           # 캐시(npz)에서 수 ms, 없으면 ASF/AMC 파싱 후 캐시 생성
    c = cond
    k = c['keeper']
    keeper = KeeperModel(dead_time=float(k['dead_time']), v_max_deg_s=float(k['v_max']), a_max_deg_s2=float(k['a_max']),
                         angle_limit_deg=float(k['limit']), over_limit=str(k['over_limit']), recovery_s=float(k['recovery_s']),
                         settle_s=float(k['settle_s']), tolerance_deg=float(k['tolerance']), target_rpm=int(k['target_rpm']),
                         return_rpm=int(k['return_rpm']))
    s = c['sensor']
    kw = dict(ball_response=response_mode(s),
              window_delivery=bool(s.get('window_delivery', False)),
              chunk_blocks=int(s['chunk']), range_noise_sd=float(s['range_noise']), beam_div_deg=float(s['beam_div']),
              n_subrays=int(s['n_sub']), dropout_incident_deg=float(s['dropout_deg']))
    scene = scene_params(c)
    ball_params = indoor_params(floor_z=scene['floor_z'], radius=scene['ball_radius'])
    eng = Engine(PATTERN, scene_params=scene, ball_params=ball_params, sensor_kw=kw,
                 timing_enabled=bool(s['timing']),
                 timing_profile=s.get('timing_profile', 'historical_20261110'), keeper=keeper, seed=seed)
    eng.remove_ball()
    eng.scene.set_keeper_angle(eng.keeper.angle)       # 실기 영점(0°)에서 시작
    return eng


class ShotSequencer:
    """슛 상태기계. 메인 루프가 프레임마다 on_frame(key, fr) 와 tick() 을 부른다.
    키퍼 명령은 on_cmd(t, screen_deg, src) 로 들어온다(ROS 브리지·이상 응답·키보드 공통)."""

    PHASES = {'idle': '대기', 'hold': 'P1 정지', 'runup': '도움닫기', 'flight': '비행', 'settle': '정리', 'wait': '다음 슛 대기'}

    def __init__(self, engine, cond, rng, log=print, metrics=None, events=None, prediction_only=False):
        self.prediction_only = prediction_only
        self.record_visuals = True
        # Separate stream so the observation schedule never determines the aim.
        self.timing_rng = (np.random.default_rng([cond['shot']['seed'], 0x54494D45])
                           if prediction_only and cond['shot'].get('vary_onset') else None)
        self._home_sent = False
        self.e, self.c, self.rng, self.log = engine, cond, rng, log
        self.geo = Geometry(engine.scene.p)
        self.met = metrics or Metrics()
        self.events = events                   # callable(kind, data) → ROS /sim/events (없으면 None)
        self.phase = 'idle'
        self.t_next = None
        self.rec = None
        self.placed = None
        self.kicker = None
        self.n_done = 0
        self.n_target = None                   # None = 무제한(개발 자동), 정수 = 시험
        self.auto = bool(cond['shot']['auto'])
        self.source = cond['keeper']['source']
        self.ros_ok = False                    # ROS 브리지 연결 여부 (auto 소스 결정)
        self.ready_seen = False                # 레코더 ready_point (P1 포착)
        self.record_points = 0
        self.trail = []
        self._cross_hook_t = None
        self._ideal_at = None
        self.last_cmd = None                   # (t, deg, src)
        eng = engine
        self._orig_update = eng.scene_update
        eng.scene_update = self._scene_update

    # ---- 엔진 훅: chunk 시각마다 → 통과 순간 키퍼각 정확히 포착
    def _scene_update(self, t_abs):
        self._orig_update(t_abs)
        if self.prediction_only:
            return
        r = self.rec
        if r is not None and not r.done and r.keeper_at_cross is None and t_abs >= r.t_cross:
            r.keeper_at_cross = float(self.e.ground_truth(r.t_cross)['keeper_angle_deg'])
            r.blocked, r.clearance = self.geo.blocked(r.plan['cross'][1], r.plan['cross'][2], r.keeper_at_cross)
            self.log(f'슛 #{r.id} 통과: 키퍼 {r.keeper_at_cross:+.1f}° → {"차단" if r.blocked else "실점"} ({"겹침" if r.blocked else "빗나감"} {abs(r.clearance):.3f} m)'
                     + (f' · 명령 구역 {r.row()["zone_at_cross"]}' if r.cmds else ' · 명령 없음'))
            if self.events:
                self.events('cross', dict(shot_id=r.id, keeper_deg=r.keeper_at_cross, blocked=bool(r.blocked), clearance=r.clearance))

    def effective_source(self):
        if self.prediction_only:
            return 'none'
        if self.source == 'auto':
            return 'ros' if self.ros_ok else 'ideal'
        return self.source

    # ---- 명령
    def on_prediction(self, t, zone):
        """Drive only the simulated motor. Scoring remains independent of contact."""
        if not self.prediction_only:
            raise RuntimeError('Zone stream requires prediction-only mode')
        angle = ZONE_ANGLE[zone]
        # Publication is delivered on a physics grid boundary (up to one tick
        # after t). Never rewind the pose of an already acquired LiDAR sweep.
        self.e.command_keeper(angle, t_cmd=max(self.e.t, t))
        self.last_cmd = (t, angle, 'policy')
        if self.rec is not None and not self.rec.done:
            self.rec.on_cmd(t, angle, zone, 'policy')
        if self.events:
            self.events('zone_command', dict(t=float(t), zone=int(zone), angle=float(angle)))

    def on_cmd(self, t, deg, src):
        if self.prediction_only:
            return
        zone = self.geo.zone_of(deg)
        self.last_cmd = (t, deg, src)
        if src == 'manual' or self.effective_source() == src or (src == 'ros' and self.effective_source() == 'ros'):
            res = self.e.command_keeper(deg, t_cmd=t)
            if res == 'fault':
                self.log(f'키퍼 FAULT: 유효한 목표각 범위 ±{ACCEPT_DEG:g}° (수신 {deg:+g}°). 다음 슛 배치 때 해제')
            elif res == 'clamped':
                self.log(f'키퍼 목표각 {deg:+.1f}° → ±{self.e.keeper.limit:g}° 로 클램프 ({src})')
            elif res == 'ignored':
                self.log(f'키퍼 FAULT 상태라 명령 {deg:+.1f}° 무시 ({src})')
        if self.rec is not None and not self.rec.done:
            self.rec.on_cmd(t, deg, zone, src)
            if src != 'manual' and len([c for c in self.rec.cmds if c[3] != 'manual']) == 1:
                self.log(f'슛 #{self.rec.id} 첫 명령 {deg:+.1f}° (구역 {zone}) · 출발 후 {t - self.rec.t_launch:.3f} s · {src}')

    def manual(self, deg):
        self.on_cmd(self.e.t, float(np.clip(deg, -self.e.keeper.limit, self.e.keeper.limit)), 'manual')

    # ---- 슛 계획
    def plan_shot(self, target=None):
        s = self.c['shot']
        p1 = np.array([s['x0'] + self.rng.uniform(-s['x0_jitter'], s['x0_jitter']),
                       self.rng.uniform(-s['y0_jitter'], s['y0_jitter']), self.geo.floor_z + self.geo.ball_r])
        lv_on = {k: bool(s.get('lv_' + k, True)) for k in shotprof.LEVEL_ORDER}
        sp_on = {k: bool(s.get('sp_' + k, True)) for k in shotprof.SPIN_ORDER}
        level = shotprof.pick(self.rng, shotprof.LEVEL_ORDER, lv_on, s['level'])
        if target is not None:                               # 시나리오 표적 [y, h, speed, (spin_rate), (spin_type), (level)]
            ty, th, sp = target[0], target[1], target[2]
            level = target[5] if len(target) > 5 and target[5] in shotprof.LEVELS else 'custom'
            stype = target[4] if len(target) > 4 and target[4] in shotprof.SPINS else ('curve' if len(target) > 3 and abs(float(target[3])) > 1e-6 else 'straight')
            rate = float(target[3]) if len(target) > 3 else (0.0 if stype == 'straight' else None)
            spn = shotprof.sample_spin(self.rng, stype, level, rate=rate)
            if len(target) > 3 and stype == 'curve' and float(target[3]) < 0:       # 부호 = 회전 방향
                spn['vec'] = [0.0, 0.0, float(target[3])]
        elif s['fixed']:
            ty, th, sp = s['y'], s['h'], s['speed']
            stype = shotprof.pick(self.rng, shotprof.SPIN_ORDER, sp_on, s['spin'])
            spn = shotprof.sample_spin(self.rng, stype, level, rate=(s['spin_rate'] if float(s['spin_rate']) > 0 else None))
        else:
            ty, th = self.rng.uniform(s['y_min'], s['y_max']), self.rng.uniform(s['h_min'], s['h_max'])
            sp = shotprof.sample_speed(self.rng, level, s)
            stype = shotprof.pick(self.rng, shotprof.SPIN_ORDER, sp_on, s['spin'])
            spn = shotprof.sample_spin(self.rng, stype, level)
        # A rolling shot has no vertical aiming degree of freedom.
        if s['mode'] == 'roll':
            th = self.geo.ball_r
        tgt = np.array([self.geo.goal_x, ty, self.geo.floor_z + th])
        r = ballmod.solve_shot(p1, tgt, sp, np.array(spn['vec']), self.e.ball_params, goal_x=self.geo.goal_x, mode=s['mode'], knuckle=spn['knuckle'])
        if not r['ok']:
            return None
        return dict(pos=p1.tolist(), vel=[float(v) for v in r['vel']], y=float(ty), h=float(th), speed=float(sp),
                    spin=float(spn['rate']), spin_vec=spn['vec'], spin_type=stype, level=level, knuckle=spn['knuckle'],
                    label=shotprof.label(level, stype, spn['rate']), aim=[float(v) for v in r['aim']],
                    t_cross=float(r['t_cross']), cross=[float(v) for v in r['cross']], mode=s['mode'],
                    floor_z=self.geo.floor_z, ball_radius=self.geo.ball_r)

    # ---- 조작
    def place(self, plan=None):
        plan = plan or self.plan_shot()
        if plan is None:
            self.log('슛 해 실패 (표적에 닿는 초기 속도 없음)')
            return False
        if self.prediction_only:
            self.rec = None
        self.pending = plan
        self.placed = np.array(plan['pos'])
        if self.e.keeper.state == 'FAULT':
            self.e.keeper.reset_fault()
            self.log('키퍼 FAULT 해제 (실기는 운영자 재활성에 해당)')
        self.e.place_ball(self.placed)
        s = self.c['shot']
        hold = float(s['hold'])
        self.feint = False
        solo = False
        if self.timing_rng is not None:
            rng = self.timing_rng
            hold += rng.uniform(0., .35)
            if rng.random() < s['long_hold_rate']:
                hold = 30. + rng.uniform(0., .1)
            solo = rng.random() < s['solo_rate']
            self.feint = not solo and s.get('kicker', True) and rng.random() < s['feint_rate']
        self._setup_kicker(plan, solo)
        self.ready_seen = False
        self.record_points = 0
        self.phase = 'hold'
        self.t_next = self.e.t + hold
        if self.timing_rng is not None:
            # Run within the sweep. Waiting for tick() would quantize all
            # contacts to the same two beam phases regardless of hold time.
            def start():
                if self.phase == 'hold' and self.pending is plan:
                    self.kick()
            self.e.schedule_observation(self.t_next, start)
        sid = self.n_done
        self.log(f'슛 #{sid} 공 배치 P1 ({self.placed[0]:.2f}, {self.placed[1]:+.2f}, {self.placed[2]:.2f}) · 표적 y {plan["y"]:+.2f} h {plan["h"]:.2f} · {plan["label"]} {plan["speed"]:.1f} m/s')
        if self.events:
            self.events('shot_place', dict(shot_id=sid, plan=plan))
        return True

    def _setup_kicker(self, plan, solo=False):
        """키커(모션캡처)를 공 뒤에 세운다: 몸 방향 = 슛 수평 방향 + 속임 오프셋, 접촉 발끝 = 공 위치. 정지 자세로 대기."""
        s = self.c['shot']
        self.kicker = None
        if solo or not s.get('kicker', True):
            self.e.clear_kicker()
            return
        names = mocap.clip_names()
        if not names:
            self.e.clear_kicker()
            return
        name = s.get('kicker_clip', 'random')
        if name not in names:
            name = names[self.rng.integers(len(names))]
        clip = mocap.load(name)
        foot = s.get('kicker_foot', 'random')
        if foot == 'random':
            foot = 'left' if self.rng.random() < .5 else 'right'
        mirror = (foot == 'left') != (clip.foot == 'l')
        height = float(self.rng.uniform(s.get('kicker_h_min', 1.66), s.get('kicker_h_max', 1.90)))
        dec = float(self.rng.normal(0.0, float(s.get('deceive', 0.0))))
        v = np.asarray(plan['vel'], float)
        ang = np.arctan2(v[1], v[0]) + np.radians(dec)
        fwd = np.array([np.cos(ang), np.sin(ang)])
        pos = np.asarray(plan['pos'], float)
        r = self.geo.ball_r
        contact = pos[:2] - fwd * (r + 0.02)
        pl = mocap.Placed(clip, contact, self.geo.floor_z, fwd, height=height, mirror=mirror)
        runup = min(float(s.get('runup', 1.2)), clip.t_contact)
        if self.timing_rng is not None:
            runup = min(clip.t_contact, self.timing_rng.uniform(.25, .95))
        # Optional miss to the kicking side. Reuse the same subject, aim and
        # timing without drawing extra random numbers for a paired trial.
        feint_foot = s.get('kicker_feint_foot', foot) if self.feint else None
        clearance = float(s.get('feint_clearance', 0.)) if self.feint else 0.
        if self.feint and (feint_foot not in ('left', 'right') or not np.isfinite(clearance) or clearance < 0.):
            raise ValueError('헛발질 발은 left 또는 right, 옆 오프셋은 0 이상의 유한한 거리(m)여야 합니다')
        attempts = s.get('feint_count', 1) if self.feint else 0
        if self.feint and (type(attempts) is not int or attempts < 1):
            raise ValueError('feint_count must be a positive integer')
        initial = pl
        if self.feint and (feint_foot != foot or clearance):
            left = np.array([-fwd[1], fwd[0]])
            offset = left * (clearance if feint_foot == 'left' else -clearance)
            initial = mocap.Placed(clip, contact + offset, self.geo.floor_z, fwd, height=height,
                                   mirror=(feint_foot == 'left') != (clip.foot == 'l'))
        self.kicker = dict(clip=name, placed=pl, t_clip0=clip.t_contact - runup, foot=foot,
                           height=height, deceive_deg=dec, runup=runup, feint_foot=feint_foot,
                           feint_clearance=clearance, feint_count=attempts, feints_left=attempts)
        self.e.set_kicker(initial, None, self.kicker['t_clip0'])
        self.log(f'키커 {name} · {self.kicker["foot"]} 발 · 키 {height:.2f} m · 몸 방향 오프셋 {dec:+.1f}° · 도움닫기 {runup:.1f} s')

    def kick(self):
        """킥 버튼: 키커가 있으면 도움닫기 → 접촉 시각에 발사, 없으면 즉시 발사."""
        if self.placed is None:
            if not self.place():
                return False
        if self.kicker is not None and self.phase != 'runup':
            now = self.e.t
            self.e.start_kicker(now, self.kicker['t_clip0'])
            self.phase = 'runup'
            self.t_next = now + self.kicker['runup']
            if self.timing_rng is not None:
                plan = self.pending
                if self.feint:
                    # Play through contact with a stationary ball, then take
                    # a real shot. Never reset the policy between attempts.
                    self.t_next += self.timing_rng.uniform(.35, .85)
                def contact():
                    if self.phase != 'runup' or self.pending is not plan:
                        return
                    if self.feint:
                        self.kicker['feints_left'] -= 1
                        self.feint = self.kicker['feints_left'] > 0
                        self.phase = 'hold'
                        if not self.feint and self.e.kicker is not self.kicker['placed']:
                            self.e.set_kicker(self.kicker['placed'], None, self.kicker['t_clip0'])
                        self.kick()
                    else:
                        self._launch()
                self.e.schedule_observation(self.t_next, contact)
            return True
        return self._launch()

    def _launch(self):
        plan = self.pending
        if self.kicker is not None:
            plan['kicker'] = dict(clip=self.kicker['clip'], foot=self.kicker['foot'], height=round(self.kicker['height'], 2),
                                  deceive_deg=round(self.kicker['deceive_deg'], 1))
            if self.timing_rng is not None:
                plan['kicker'].update(feint=self.kicker['feint_foot'] is not None, feint_foot=self.kicker['feint_foot'],
                                      feint_clearance=self.kicker['feint_clearance'],
                                      feint_count=self.kicker['feint_count'])
        # The next scan may overlap already acquired history. Launching there
        # would retroactively insert a moving ball into an earlier observation.
        t0 = self.e.t
        self.e.launch_ball(self.placed, plan['vel'], plan.get('spin_vec', (0, 0, plan['spin'])), t0=t0, knuckle=plan.get('knuckle'))
        if self.prediction_only:
            self.e.ball.collider = None
            self._home_sent = False
        self.rec = ShotRecord(self.n_done, plan, t0, self.geo)
        self.rec.p1_ready = self.ready_seen
        self.rec.record_points = self.record_points
        self.trail = []
        self.phase = 'flight'
        self.t_next = self.rec.t_cross + float(self.c['shot']['settle'])
        src = self.effective_source()
        self._ideal_at = t0 + float(self.c['keeper']['ideal_delay']) if src == 'ideal' else None
        if self._ideal_at is not None:
            record, due = self.rec, self._ideal_at

            def ideal_command():
                if self.rec is record and not record.done:
                    self._ideal_at = None
                    if self.effective_source() == 'ideal':
                        zone = int(np.clip(record.gt_zone + int(self.c['keeper']['ideal_err']), 1, 12))
                        self.on_cmd(due, ZONE_ANGLE[zone], 'ideal')

            self.e.schedule(due, ideal_command)
        self.placed = None
        self.log(f'슛 #{self.rec.id} 킥 {plan["label"]} {plan["speed"]:.1f} m/s → 통과 (y {plan["cross"][1]:+.2f}, z {plan["cross"][2] - self.geo.floor_z:.2f}) 구역 {self.rec.gt_zone} ({self.rec.gt_angle:+.1f}°), {plan["t_cross"]:.2f} s'
                 + (f' · 너클 편차 {np.hypot(plan["cross"][1] - plan["aim"][1], plan["cross"][2] - plan["aim"][2]):.2f} m' if plan.get('knuckle') else ''))
        if self.events:
            self.events('launch', dict(shot_id=self.rec.id, plan=dict(plan, t_launch=t0)))
        return True

    def abort(self):
        self.e.remove_ball()
        self.e.clear_kicker()
        self.kicker = None
        self.placed = None
        self.phase = 'idle'
        self.t_next = None
        if self.rec is not None and not self.rec.done:
            self.rec = None

    def start_series(self, n=None):
        """자동 연속 슛 시작 (n=None 무제한)."""
        self.n_target = n
        self.auto = True
        if self.phase == 'idle':
            self.phase = 'wait'
            self.t_next = self.e.t + float(self.c['shot']['warmup'])

    def remaining(self):
        return None if self.n_target is None else max(self.n_target - self.n_done, 0)

    # ---- 프레임
    def on_frame(self, key, fr):
        if self.record_visuals and self.rec is not None and not self.rec.done and self.e.ball is not None and self.e.ball.pos_at(fr.t_start)[0] > 3.0:
            self.rec.ball_pts.append(int((fr.entity[fr.hit] == 6).sum()))      # 검출 구간(x > 3 m)의 프레임만

    def tick(self):
        t = self.e.t
        b = self.e.ball
        if (self.prediction_only and self.phase == 'flight' and not self._home_sent
                and t >= self.rec.t_cross):
            # Training shots follow one another faster than the normal 2 s
            # timeout. Return through the same motor, outside the policy stream.
            self.e.command_keeper(0.)
            self._home_sent = True
        if b is not None and self.phase == 'flight' and self.rec is not None and not self.rec.done and b.hits and not self.rec.contact:
            self.rec.contact = True
            self.rec.t_contact = float(b.t_hit) - self.rec.t_launch
            self.log(f'슛 #{self.rec.id} 몸통에 맞고 튕김 (출발 후 {self.rec.t_contact:.3f} s, 키퍼 {self.e.scene.keeper_angle:+.1f}°)')
        if self.record_visuals and self.e.ball is not None and self.phase == 'flight':
            self.trail.append([float(v) for v in self.e.ball.pos_at(t)])
            if len(self.trail) > 200:
                self.trail = self.trail[-200:]
        if self.phase == 'hold' and self.timing_rng is None:
            ros_wait = self.ros_ok and self.c['ros']['wait_ready']
            if t >= self.t_next and (not ros_wait or self.ready_seen or t >= self.t_next + float(self.c['ros']['ready_timeout'])):
                if ros_wait and not self.ready_seen:
                    self.log(f'슛 #{self.n_done} P1 포착 대기 시간 초과 — 그냥 찬다')
                self.kick()
        elif self.phase == 'runup' and self.timing_rng is None:
            if t >= self.t_next:
                self._launch()
        elif self.phase == 'flight':
            if t >= self.t_next or (self.e.ball is None and self.rec.keeper_at_cross is not None and t >= self.rec.t_cross + 1.0):
                self._finish_shot()
        elif self.phase == 'wait':
            if t >= self.t_next:
                rem = self.remaining()
                if rem is None or rem > 0:
                    self.place()
                else:
                    self.phase = 'idle'
                    self.t_next = None

    def _finish_shot(self):
        r = self.rec
        if r is not None and not r.done:
            if not self.prediction_only and r.keeper_at_cross is None:          # 통과 전에 사라짐(골망 밖 등)
                r.keeper_at_cross = float(self.e.scene.keeper_angle)
                r.blocked, r.clearance = self.geo.blocked(r.plan['cross'][1], r.plan['cross'][2], r.keeper_at_cross)
            r.done = True
            if not self.prediction_only:
                self.met.add(r)
            self.n_done += 1
            if self.events:
                self.events('shot_end', dict(shot_id=r.id, row=r.row()))
        self.e.remove_ball()                   # 복귀는 키퍼 모델의 실기 사이클(마지막 명령 +2 s → 0°)이 한다
        self.phase = 'wait' if (self.auto and (self.remaining() is None or self.remaining() > 0)) else 'idle'
        self.t_next = self.e.t + float(self.c['shot']['interval']) if self.phase == 'wait' else None

    # ---- 화면용
    def status(self):
        d = dict(phase=self.phase, phase_ko=self.PHASES[self.phase], n_done=self.n_done, n_target=self.n_target,
                 auto=self.auto, source=self.effective_source(), src_ko=SOURCE_KO.get(self.effective_source(), ''),
                 p1_ready=self.ready_seen, record_points=self.record_points, keeper_state=self.e.keeper.state,
                 keeper_fault_n=self.e.keeper.n_fault,
                 kicker=(dict(clip=self.kicker['clip'], foot=self.kicker['feint_foot' if self.feint else 'foot'],
                              height=round(self.kicker['height'], 2),
                              deceive_deg=round(self.kicker['deceive_deg'], 1)) if self.kicker else None))
        if self.t_next is not None:
            d['t_next'] = self.t_next
        r = self.rec
        if r is not None:
            d['shot'] = dict(id=r.id, gt_zone=r.gt_zone, gt_angle=r.gt_angle, t_launch=r.t_launch, t_cross=r.t_cross,
                             cross=r.plan['cross'], y=r.plan['y'], h=r.plan['h'], speed=r.plan['speed'], done=r.done,
                             label=r.plan.get('label', ''), level=r.plan.get('level'), spin_type=r.plan.get('spin_type'),
                             keeper_at_cross=r.keeper_at_cross, blocked=r.blocked, clearance=r.clearance, contact=r.contact,
                             n_cmd=len([c for c in r.cmds if c[3] != 'manual']),
                             first_cmd_s=(r.cmds[0][0] - r.t_launch) if r.cmds else None,
                             zone_cmd=(r.cmds[-1][2] if r.cmds else None))
        elif self.placed is not None and getattr(self, 'pending', None):
            p = self.pending
            d['shot'] = dict(id=self.n_done, gt_zone=self.geo.zone_of(self.geo.screen_angle(p['cross'][1], p['cross'][2])),
                             gt_angle=self.geo.screen_angle(p['cross'][1], p['cross'][2]), cross=p['cross'], y=p['y'], h=p['h'],
                             speed=p['speed'], done=False, t_cross=None, label=p.get('label', ''), level=p.get('level'), spin_type=p.get('spin_type'))
        if self.last_cmd:
            d['last_cmd'] = dict(t=self.last_cmd[0], deg=self.last_cmd[1], src=self.last_cmd[2])
        return d
