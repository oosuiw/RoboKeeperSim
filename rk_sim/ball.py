"""축구공 비행 물리 (AbdSattout/football 물리 코드의 파이썬 이식, 실기 워크스페이스 vendor 와 동일 상수).

중력, 공기 저항(Cd), 마그누스(spin ratio 비례, 상한), 바닥 반발·굴림 감속. RK4, dt 기본 1 ms.
좌표계 = base_link: x 전방(필드 쪽), 공은 +x 에서 -x 방향(골대 쪽)으로 온다. 바닥 z = floor_z.
앱은 indoor400에서 낙하 시험으로 보정한 값을 전달한다. 독립 실행용 기본값은 유지한다.
"""
from bisect import bisect_right

import numpy as np


def _cross3(a, b):
    """Single 3-vector cross product without NumPy axis dispatch."""
    return np.array([a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]])


G = 9.81
# 사용자가 확인한 촬영 공의 근사 둘레 69cm.
DEFAULT_BALL_RADIUS = .69 / (2 * np.pi)


class BallParams:
    def __init__(self, radius=DEFAULT_BALL_RADIUS, mass=0.43, rho=1.225, cd=0.25, restitution=0.7,
                 ground_friction=0.997, magnus_slope=0.75, magnus_max=0.7, floor_z=0.0):
        self.radius, self.mass, self.rho, self.cd = radius, mass, rho, cd
        self.restitution, self.ground_friction = restitution, ground_friction
        self.magnus_slope, self.magnus_max = magnus_slope, magnus_max
        self.floor_z = floor_z
        self.floor_impact = None
        self.single_bounce = False
        self.area = np.pi * radius ** 2


def knuckle_accel(v, t, kn, p):
    """무회전 공의 비정상 측력: 진행 방향에 수직한 두 축에 서로 다른 위상의 저주파 진동(Cl 진폭 kn['cl']).
    속도 v_on 아래선 0, v_full 이상에서 최대(초임계 유동에서 솔기 방향에 따라 측력이 요동하는 실측을 단순화)."""
    speed = np.linalg.norm(v)
    if speed < 1e-6:
        return np.zeros(3)
    ramp = float(np.clip((speed - kn['v_on']) / max(kn['v_full'] - kn['v_on'], 1e-6), 0.0, 1.0))
    if ramp <= 0.0:
        return np.zeros(3)
    d = v / speed
    e1 = _cross3(d, [0.0, 0.0, 1.0])
    n1 = np.linalg.norm(e1)
    e1 = e1 / n1 if n1 > 1e-9 else np.array([0.0, 1.0, 0.0])
    e2 = _cross3(d, e1)
    w = 2 * np.pi * kn['freq'] * t
    cl = kn['cl'] * ramp
    q = (p.rho * p.area) / (2 * p.mass) * speed ** 2
    return q * cl * (np.sin(w + kn['phi'][0]) * e1 + np.sin(w + kn['phi'][1]) * e2)


def acceleration(v, w, p, t=0.0, knuckle=None):
    speed = np.linalg.norm(v)
    a = np.array([0.0, 0.0, -G])
    if speed < 1e-9:
        return a
    a += -(p.rho * p.cd * p.area) / (2 * p.mass) * speed * v
    if knuckle is not None:
        a += knuckle_accel(v, t, knuckle, p)
    wm = np.linalg.norm(w)
    if wm > 1e-9 and p.magnus_max > 0:
        d = _cross3(w, v)
        dn = np.linalg.norm(d)
        if dn > 1e-12:
            cl = min(p.magnus_slope * (p.radius * wm / speed), p.magnus_max)
            a += (d / dn) * (p.rho * p.area) / (2 * p.mass) * cl * speed ** 2
    return a


class Ball:
    """상태: 중심 위치 pos(3), 속도 vel(3), 각속도 spin(3, rad/s), 시각 t."""

    def __init__(self, pos, vel, spin=(0, 0, 0), params=None, t0=0.0, knuckle=None):
        self.p = params or BallParams()
        self.pos = np.asarray(pos, float).copy()
        self.vel = np.asarray(vel, float).copy()
        self.spin = np.asarray(spin, float).copy()
        self.knuckle = knuckle                  # dict(cl, freq, phi[2], v_on, v_full) | None
        self.collider = None                    # callable(pos, vel) -> (pos, vel, hit:bool)  (키퍼 몸통 등)
        self.hits = 0                           # 몸통에 맞은 횟수
        self.t_hit = None
        self.t0 = float(t0)
        self.t = float(t0)
        self.bounces = 0
        self.rolling = False
        self.history = [(self.t, *self.pos)]
        self._history_times = [self.t]
        self._velocity_history = [self.vel.copy()]

    def step(self, dt):
        p = self.p
        if self.rolling:
            # 굴림: 수평 속도 감속 (원본은 10 ms 당 0.997 배)
            k = p.ground_friction ** (dt / 0.01)
            self.vel[:2] *= k
            self.vel[2] = 0.0
            self.pos += self.vel * dt
            self.pos[2] = p.floor_z + p.radius
        else:
            x, v = self.pos, self.vel
            tr, kn = self.t - self.t0, self.knuckle
            k1v = acceleration(v, self.spin, p, tr, kn); k1x = v
            k2v = acceleration(v + 0.5 * dt * k1v, self.spin, p, tr + 0.5 * dt, kn); k2x = v + 0.5 * dt * k1v
            k3v = acceleration(v + 0.5 * dt * k2v, self.spin, p, tr + 0.5 * dt, kn); k3x = v + 0.5 * dt * k2v
            k4v = acceleration(v + dt * k3v, self.spin, p, tr + dt, kn); k4x = v + dt * k3v
            self.pos = x + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
            self.vel = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            ground = p.floor_z + p.radius
            if self.pos[2] < ground:
                self.pos[2] = ground
                if abs(self.vel[2]) < 0.5:
                    self.rolling = True
                    self.vel[2] = 0.0
                else:
                    impact = p.floor_impact
                    if impact is None:
                        self.vel[2] = -self.vel[2] * p.restitution
                        self.vel[:2] *= 0.95
                    else:
                        impact(self.vel, self.spin, p)
                    self.bounces += 1
        if self.collider is not None:
            self.pos, self.vel, hit = self.collider(self.pos, self.vel)
            if hit:
                self.hits += 1
                if self.t_hit is None:
                    self.t_hit = self.t
                self.rolling = False
        self.t += dt
        self.history.append((self.t, *self.pos))
        self._history_times.append(self.t)
        self._velocity_history.append(self.vel.copy())

    def advance_to(self, t_abs, dt=1e-3):
        while self.t + 1e-12 < t_abs:
            self.step(min(dt, t_abs - self.t))
        return self.pos

    def pos_at(self, t_abs):
        """이미 지난 시각이면 기록을 보간, 미래면 전진."""
        if t_abs >= self.t:
            return self.advance_to(t_abs).copy()
        h = np.asarray(self.history)
        return np.array([np.interp(t_abs, h[:, 0], h[:, i]) for i in (1, 2, 3)])

    def state_at(self, t_abs):
        """Read-only position and velocity at the same recorded physics time."""
        if not np.isfinite(t_abs) or t_abs < self.t0 - 1e-10 or t_abs > self.t + 1e-10:
            raise ValueError('Ball observation is outside recorded history')
        i = max(0, bisect_right(self._history_times, t_abs) - 1)
        j = min(i + 1, len(self.history) - 1)
        span = self._history_times[j] - self._history_times[i]
        a = (t_abs - self._history_times[i]) / span if span > 0 else 0.0
        p0, p1 = np.asarray(self.history[i][1:]), np.asarray(self.history[j][1:])
        v0, v1 = self._velocity_history[i], self._velocity_history[j]
        return p0 + a * (p1 - p0), v0 + a * (v1 - v0)


def simulate_shot(start, vel, spin=(0, 0, 0), params=None, goal_x=0.0, dt=1e-3, t_max=4.0, knuckle=None):
    """골라인 x=goal_x 를 지날 때까지 적분. 교차점(시각, 위치)과 궤적 반환."""
    b = Ball(start, vel, spin, params, knuckle=knuckle)
    prev = b.pos.copy(); tprev = b.t
    while b.t < t_max:
        b.step(dt)
        if b.pos[0] <= goal_x < prev[0]:
            f = (prev[0] - goal_x) / (prev[0] - b.pos[0])
            cross = prev + f * (b.pos - prev)
            return dict(ok=True, t_cross=tprev + f * dt, cross=cross, ball=b, bounces=b.bounces)
        if b.rolling and abs(b.vel[0]) < 0.05:
            break
        prev = b.pos.copy(); tprev = b.t
    return dict(ok=False, reason='no_goal_crossing', ball=b)


def solve_shot(start, target, speed_x, spin=0.0, params=None, goal_x=0.0, mode='fly', iters=12, tol=0.008, knuckle=None):
    """출발점 start 에서 골라인 목표점 target(x=goal_x) 에 도달하는 초기 속도 (vy, vz) 를 뉴턴법으로 구한다.
    spin: 스칼라(z축 사이드스핀) 또는 벡터(3). 회전(마그누스)은 차는 사람이 노리고 차는 것이라 풀이에 넣고,
    너클(knuckle)은 예측 불가한 흔들림이라 풀이에서 빼고 마지막에 실제 궤적만 다시 적분한다(→ 표적에서 벗어난 통과점).
    mode: fly(직접 비행) / bounce(한 번 바운드) / roll(굴림). 원본 러너와 같은 절차."""
    p = params or BallParams()
    spin_v = np.array([0.0, 0.0, float(spin)]) if np.isscalar(spin) else np.asarray(spin, float)
    start = np.asarray(start, float); target = np.asarray(target, float)
    travel = (start[0] - goal_x) / speed_x
    vy = (target[1] - start[1]) / travel
    single = mode == 'bounce' and p.single_bounce
    if single:
        # Seed Newton on the late, single-contact branch of two parabolas.
        # h = g/2 * ((1+e)*t_hit - T)*(T-t_hit) for a ground-level start.
        # The full integrator below still decides whether the shot is valid.
        down = max(1.0, -acceleration(np.array([-speed_x, vy, 0.]), spin_v, p)[2])
        drag = p.rho * p.cd * p.area / (2 * p.mass)
        # Seed only: first-order drag and 2.5% allowance for horizontal loss.
        duration = travel * (1 + .5 * drag * speed_x * travel + .025)
        height = max(0., target[2] - p.floor_z - p.radius)
        e = p.restitution
        disc = e*e - 8 * (1+e) * height / (down * duration**2)
        # Stay off the zero-slope vertex when estimating the initial Jacobian.
        hit_time = duration * (2 + e + max(.02, disc)**.5) / (2 * (1 + e))
        vz = .5 * down * hit_time
    elif mode == 'roll':
        vz = 0.0
    elif mode == 'bounce':
        vz = 1.5
    else:
        vz = (target[2] - start[2] + 0.5 * G * travel ** 2) / travel

    def run(vy_, vz_):
        return simulate_shot(start, (-speed_x, vy_, vz_), spin_v, p, goal_x)
    for _ in range(iters):
        a = run(vy, vz)
        if not a['ok']:
            return dict(ok=False, reason=a.get('reason', 'fail'))
        if single and (vz <= 0 or a['bounces'] > 1 or a['ball'].rolling):
            return dict(ok=False, reason='not_single_bounce')
        ey, ez = a['cross'][1] - target[1], a['cross'][2] - target[2]
        if np.hypot(ey, ez) < tol:
            if mode == 'bounce' and a['bounces'] < 1:
                return dict(ok=False, reason='bounce_not_reached')
            out = dict(ok=True, vel=np.array([-speed_x, vy, vz]), spin=spin_v, aim=a['cross'].copy(),
                       t_cross=a['t_cross'], cross=a['cross'], bounces=a['bounces'], error_m=float(np.hypot(ey, ez)))
            if knuckle is not None:                       # 실제 궤적(너클 포함)
                k = simulate_shot(start, out['vel'], spin_v, p, goal_x, knuckle=knuckle)
                if single and (not k['ok'] or k['bounces'] != 1 or k['ball'].rolling):
                    return dict(ok=False, reason='knuckle_not_single_bounce')
                if k['ok']:
                    out['t_cross'], out['cross'], out['bounces'] = k['t_cross'], k['cross'], k['bounces']
            return out
        h = 0.025 if single else 0.08
        b = run(vy + h, vz)
        if not b['ok']:
            return dict(ok=False, reason='jacobian_y')
        jy = (b['cross'][1] - a['cross'][1]) / h
        if mode == 'roll':
            if abs(jy) < 1e-5:
                return dict(ok=False, reason='singular_rolling')
            vy -= ey / jy
            continue
        c = run(vy, vz + h)
        if not c['ok']:
            return dict(ok=False, reason='jacobian_z')
        jz = (b['cross'][2] - a['cross'][2]) / h
        ky = (c['cross'][1] - a['cross'][1]) / h
        kz = (c['cross'][2] - a['cross'][2]) / h
        det = jy * kz - ky * jz
        if abs(det) < 1e-6:
            return dict(ok=False, reason='singular')
        vy -= float(np.clip((kz * ey - ky * ez) / det, -5, 5))
        vz -= float(np.clip((-jz * ey + jy * ez) / det, -5, 5))
        if abs(vy) > 20 or abs(vz) > 20:
            return dict(ok=False, reason='unrealistic_velocity')
    return dict(ok=False, reason='did_not_converge')
