"""키퍼 몸통 회전 모델 (MD1K + 20:1 감속, 실측 응답에 맞춘 간이 모델) + 실기 모터 노드(robokeeper_control_MD1k)의 각도 사이클.

응답: 실측(2026-11-06, 무부하, 3000 RPM 지령, ±80°): 첫 0.5° 관측 약 29 ms, 목표 최초 통과 약 265 ms,
오버슈트 약 3.5°, 안정 구간 시작 약 770 ms. 모델은 데드타임 → 가속도·속도 제한이 있는 PD 추종이며 매개변수는
위 수치를 재현하도록 둔 임시값(부하 장착 실측을 받으면 교체).

사이클(실기 angle_control.AngleCycle 기반):
  - 목표각 수신: |각| ≤ 82° 면 ±limit(기본 82°)로 클램프 → DEFEND. 몸통 회전은 ±82° 이내.
    |각| > 82° 면 over_limit='fault' 에서 FAULT, 'clamp' 에서 목표각 한계를 적용한다.
  - DEFEND 에서 마지막 목표각 수신 뒤 recovery_s(2.0 s) 지나면 RECOVERY: 0° 로 복귀(return_rpm 속도).
  - RECOVERY 중 |각−0| ≤ tolerance(1.0°) 이고 정지 상태가 settle_s(2.0 s) 이어지면 IDLE.
  - RECOVERY/IDLE 중 새 목표각은 바로 받아 DEFEND. 전이 판정은 실기 피드백 폴링(50 Hz) 틱마다.
"""
import collections

import numpy as np

ACCEPT_DEG = 82.0          # 시뮬레이터 명령 허용각 및 최대 회전각


class KeeperModel:
    def __init__(self, dead_time=0.016, v_max_deg_s=620.0, a_max_deg_s2=9000.0, kp=180.0, kd=18.0,
                 angle_limit_deg=ACCEPT_DEG, dt=1e-3, output_sign=1.0, recovery_s=2.0, settle_s=2.0, tolerance_deg=1.0,
                 target_rpm=3000, return_rpm=3000, poll_dt=0.02, over_limit='fault'):
        self.dead_time, self.v_max, self.a_max = dead_time, v_max_deg_s, a_max_deg_s2
        self.kp, self.kd, self.dt = kp, kd, dt
        self.limit = float(np.clip(angle_limit_deg, 0.0, ACCEPT_DEG))
        self.travel_limit = min(self.limit + 5.0, ACCEPT_DEG)
        self.output_sign = output_sign          # 화면 목표각 → 모터 부호 (실기 output_angle_sign=-1)
        self.recovery_s, self.settle_s, self.tolerance = recovery_s, settle_s, tolerance_deg
        self.return_scale = float(return_rpm) / float(target_rpm) if target_rpm else 1.0
        self.poll_dt, self.over_limit = poll_dt, over_limit
        self.angle = 0.0                        # deg
        self.rate = 0.0                         # deg/s
        self.t = 0.0
        self.target = 0.0
        self.state = 'IDLE'                     # IDLE / DEFEND / RECOVERY / FAULT
        self.last_target_t = None
        self.home_since = None
        self.next_poll = 0.0
        self.n_fault = 0
        self._queue = []                        # (적용 시각, 목표각)
        self.log = collections.deque(maxlen=120_000)   # 최근 2 분 (1 ms 마다 쌓여서 무한히 늘던 것)

    # ---- 명령 (실기 node.on_angle + AngleCycle.command)
    def command(self, target_deg, t_cmd):
        """상위(MLP)가 t_cmd 에 보낸 목표각. 반환: 'ok' | 'clamped' | 'fault' | 'ignored'."""
        if self.state == 'FAULT':
            return 'ignored'
        a = float(target_deg)
        if np.isnan(a) or (self.over_limit == 'fault' and abs(a) > ACCEPT_DEG):
            self.state = 'FAULT'
            self.n_fault += 1
            self._queue.clear()
            self.target = self.angle                 # 실기: 구동 정지(제동) — 현재 각 유지로 근사
            return 'fault'
        res = 'clamped' if abs(a) > self.limit else 'ok'
        tgt = float(np.clip(a, -self.limit, self.limit))
        self._queue.append((t_cmd + self.dead_time, tgt))
        self.last_target_t = t_cmd
        self.state = 'DEFEND'
        self.home_since = None
        return res

    def reset_fault(self):
        """실기의 수동 재활성(enable 서비스)에 해당."""
        if self.state == 'FAULT':
            self.state = 'IDLE'
            self.home_since = None

    # ---- 적분
    def _poll(self):
        """실기 피드백 틱(50 Hz): DEFEND→RECOVERY, RECOVERY→IDLE 전이"""
        if self.state == 'DEFEND' and self.last_target_t is not None and self.t - self.last_target_t >= self.recovery_s:
            self.state = 'RECOVERY'
            self._queue.append((self.t + self.dead_time, 0.0))
            self.home_since = None
        elif self.state == 'RECOVERY':
            at_home = abs(self.angle) <= self.tolerance and abs(self.rate) <= 12.0     # 실기: |rpm| ≤ 2 (모터) ≈ 12 °/s 몸통
            if at_home:
                self.home_since = self.t if self.home_since is None else self.home_since
                if self.t - self.home_since >= self.settle_s:
                    self.state = 'IDLE'
            else:
                self.home_since = None

    def step(self, dt=None):
        dt = dt or self.dt
        if self.t + 1e-12 >= self.next_poll:
            self._poll()
            self.next_poll = self.t + self.poll_dt
        while self._queue and self._queue[0][0] <= self.t + 1e-12:
            self.target = self._queue.pop(0)[1]
        v_max = self.v_max * (self.return_scale if self.state == 'RECOVERY' else 1.0)
        err = self.target - self.angle
        a = np.clip(self.kp * err - self.kd * self.rate, -self.a_max, self.a_max)
        self.rate = float(np.clip(self.rate + a * dt, -v_max, v_max))
        self.angle += self.rate * dt
        if abs(self.angle) > self.travel_limit:
            self.angle = float(np.sign(self.angle) * self.travel_limit)
            self.rate = 0.0
        self.t += dt
        self.log.append((self.t, self.angle, self.target))

    def advance_to(self, t_abs):
        while self.t + 1e-12 < t_abs:
            self.step(min(self.dt, t_abs - self.t))
        return self.angle


def step_response_summary(target=70.0):
    """모델 점검용: 목표 target 으로의 스텝 응답 지표 + 복귀 사이클 시각."""
    k = KeeperModel()
    k.command(target, 0.0)
    k.advance_to(6.0)
    L = np.asarray(k.log)
    t, a = L[:, 0], L[:, 1]
    i05 = np.argmax(np.abs(a) >= 0.5)
    icross = np.argmax(np.abs(a) >= abs(target)) if np.any(np.abs(a) >= abs(target)) else None
    settle = np.where((np.abs(a - target) > 0.2) & (t < 1.5))[0]
    leave = np.where((t > 1.0) & (np.abs(a - target) > 1.0))[0]
    home = np.where((t > 1.0) & (np.abs(a) < 1.0))[0]
    return dict(first_0p5deg_ms=t[i05] * 1e3, first_cross_ms=(t[icross] * 1e3 if icross is not None else None),
                overshoot_deg=float(np.max(np.abs(a)) - abs(target)), settle_ms=(t[settle[-1]] * 1e3 if len(settle) else 0.0),
                peak_rate_deg_s=float(np.max(np.abs(np.diff(a) / np.diff(t)))),
                recovery_start_s=(t[leave[0]] if len(leave) else None), home_s=(t[home[0]] if len(home) else None),
                final_state=k.state)


if __name__ == '__main__':
    for tg in (70.0, -40.0):
        print(tg, step_response_summary(tg))
    for tg in (ACCEPT_DEG, ACCEPT_DEG + 0.5):
        k = KeeperModel()
        print(tg, '→', k.command(tg, 0.0), k.state)
