"""rk_sim/keeper.py 의 DEFEND 구간 동작을 배치(N 개 환경)로 벡터화한 모터 모델 (RL·결정층·오라클용).

같은 식: 데드타임 → 목표 갱신, a = clip(kp·err − kd·rate, ±a_max), rate = clip(rate + a·dt, ±v_max), angle += rate·dt, ±min(limit+5, 82°) 경계.
슛 1회(< 1 s)만 다루므로 RECOVERY/IDLE 전이(2 s)는 넣지 않는다. 매개변수는 환경마다 다를 수 있다(도메인 랜덤화).
rk_sim.keeper.KeeperModel 과의 일치는 rl/check_keeper_vec.py 로 확인.
"""
import numpy as np

from rk_sim.keeper import ACCEPT_DEG


class KeeperVec:
    def __init__(self, n, dead_time=0.016, v_max=620.0, a_max=9000.0, kp=180.0, kd=18.0, limit=ACCEPT_DEG, dt=1e-3):
        f = lambda v: np.broadcast_to(np.asarray(v, np.float64), (n,)).copy()   # noqa: E731
        self.n, self.dt = n, dt
        self.dead, self.vmax, self.amax, self.kp, self.kd = f(dead_time), f(v_max), f(a_max), f(kp), f(kd)
        self.limit = float(np.clip(limit, 0.0, ACCEPT_DEG))
        self.travel_limit = min(self.limit + 5.0, ACCEPT_DEG)
        self.angle = np.zeros(n)
        self.rate = np.zeros(n)
        self.target = np.zeros(n)
        self.t = 0.0
        self.pend_t = np.full((n, 2), np.inf)   # 대기 명령 2칸 (데드타임 안에 두 번 오는 경우까지, 적용 시각 순)
        self.pend_a = np.zeros((n, 2))

    def command(self, mask, angle, t_cmd):
        """mask 인 환경에 t_cmd 시각 목표각 명령 (±limit 클램프)."""
        a = np.clip(np.asarray(angle, np.float64), -self.limit, self.limit)
        ta = np.broadcast_to(np.asarray(t_cmd, np.float64), (self.n,))
        m = np.asarray(mask, bool)
        a = np.broadcast_to(a, (self.n,))
        slot = np.where(np.isinf(self.pend_t[:, 0]), 0, 1)          # 빈 칸 0 이 있으면 0, 아니면 1 (1 은 덮어씀)
        i = np.where(m)[0]
        self.pend_t[i, slot[i]] = ta[i] + self.dead[i]
        self.pend_a[i, slot[i]] = a[i]

    def advance_to(self, t_end):
        while self.t + 1e-12 < t_end:
            dt = min(self.dt, t_end - self.t)
            for k in (0, 1):
                hit = self.pend_t[:, 0] <= self.t + 1e-12
                if not hit.any():
                    break
                self.target = np.where(hit, self.pend_a[:, 0], self.target)
                self.pend_t[hit, 0], self.pend_a[hit, 0] = self.pend_t[hit, 1], self.pend_a[hit, 1]
                self.pend_t[hit, 1] = np.inf
            err = self.target - self.angle
            a = np.clip(self.kp * err - self.kd * self.rate, -self.amax, self.amax)
            self.rate = np.clip(self.rate + a * dt, -self.vmax, self.vmax)
            self.angle = self.angle + self.rate * dt
            over = np.abs(self.angle) > self.travel_limit
            if over.any():
                self.angle = np.where(over, np.sign(self.angle) * self.travel_limit, self.angle)
                self.rate = np.where(over, 0.0, self.rate)
            self.t += dt
        return self.angle


def randomized(n, rng, scale=0.3, **kw):
    """모터 매개변수 ±scale 균등 랜덤 (실기 부하 응답 미측정 대비)."""
    u = lambda v: v * rng.uniform(1 - scale, 1 + scale, n)   # noqa: E731
    return KeeperVec(n, dead_time=u(0.016), v_max=u(620.0), a_max=u(9000.0), kp=u(180.0), kd=u(18.0), **kw)
