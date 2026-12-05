"""슛 평가: 구역·화면각·차단 판정, 슛별 기록, 세션 집계, 합격 기준 판정.

규약(실기 angle_layout): 키퍼 화면각 0 = 수직, + 는 몸통 끝이 +y(구역 1~6), − 는 −y(구역 7~12).
구역은 피벗(골문 중앙, 바닥 위 pivot_height)에서 본 통과점의 수직 기준 각을 15°씩 나눈다.
대표각은 구역 1·12에서 각각 +82°·−82°, 나머지는 구역 중앙각이다.
"""
import math
import time

from .keeper import ACCEPT_DEG

# 합격 기준: 키 → (한국어 라벨, 기본값, 정수 여부, ROS 전용 여부)
CRITERIA = {
    'min_block_rate': ('차단율 ≥', 0.8, False, False),
    'min_zone_rate': ('구역 일치율 ≥', 0.6, False, False),
    'max_zone_err': ('최대 구역 오차 ≤', 1, True, False),
    'max_first_cmd_s': ('첫 명령 지연 평균 ≤ (s)', 0.25, False, False),
    'min_cmd_rate': ('명령 발생률 ≥', 0.9, False, False),
    'min_ball_pts': ('비행 중 공 점수 평균 ≥', 3.0, False, False),
    'min_p1_rate': ('P1 포착률 ≥ (ROS)', 0.9, False, True),
    'min_timing_ok': ('타이밍 모니터 OK 비율 ≥ (ROS)', 0.9, False, True),
}
CRITERIA_KO = {k: v[0] for k, v in CRITERIA.items()}
CRITERIA_DEFAULT_VALUE = {k: v[1] for k, v in CRITERIA.items()}
INT_CRITERIA = {k for k, v in CRITERIA.items() if v[2]}
DEFAULT_CRITERIA = {k: v[1] for k, v in CRITERIA.items() if not v[3]}

ZONE_ANGLE = {
    1: ACCEPT_DEG, 2: 67.5, 3: 52.5, 4: 37.5, 5: 22.5, 6: 7.5,
    7: -7.5, 8: -22.5, 9: -37.5, 10: -52.5, 11: -67.5, 12: -ACCEPT_DEG,
}
SHOT_COLS = ['id', 't_launch', 'y', 'h', 'speed', 'level', 'spin_type', 'spin', 'gt_angle', 'gt_zone', 't_cross', 'keeper_at_cross', 'blocked', 'contact', 'kicker_clip', 'kicker_foot', 'kicker_h', 'kicker_dec',
             'clearance', 'n_cmd', 'first_cmd_s', 'first_zone', 'zone_at_cross', 'zone_err', 'ball_pts', 'p1_ready',
             'record_points', 'manual', 'src']


class Geometry:
    """씬 파라미터로 정해지는 구역·차단 기하."""

    def __init__(self, p):
        self.floor_z = float(p['floor_z'])
        self.pivot_z = self.floor_z + float(p['pivot_height'])
        self.half_w = float(p['body_width']) / 2
        self.below = float(p['pivot_height'])
        self.above = float(p['body_length']) - float(p['pivot_height'])
        self.ball_r = float(p['ball_radius'])
        self.goal_x = float(p.get('goal_line_x', 0.0))

    def screen_angle(self, y, z):
        return math.degrees(math.atan2(y, z - self.pivot_z))

    @staticmethod
    def zone_of(angle):
        a = max(-89.999, min(89.999, angle))
        return 6 - int(a // 15) if a >= 0 else 7 + int((-a) // 15)

    def blocked(self, y, z, keeper_deg):
        th = math.radians(keeper_deg)
        dy, dz = y, z - self.pivot_z
        s = dy * math.sin(th) + dz * math.cos(th)
        w = dy * math.cos(th) - dz * math.sin(th)
        ds = max(-self.below - s, s - self.above, 0.0)
        dw = max(abs(w) - self.half_w, 0.0)
        clr = math.hypot(ds, dw) - self.ball_r
        return clr <= 0.0, clr


class ShotRecord:
    def __init__(self, sid, plan, t_launch, geo):
        self.id = sid
        self.plan = plan                       # y, h, speed, spin, pos, vel, cross, t_cross(상대)
        self.t_launch = t_launch
        self.t_cross = t_launch + plan['t_cross']
        self.gt_angle = geo.screen_angle(plan['cross'][1], plan['cross'][2])
        self.gt_zone = geo.zone_of(self.gt_angle)
        self.cmds = []                         # (t_sim, screen_deg, zone, src)
        self.keeper_at_cross = None
        self.blocked = None
        self.clearance = None
        self.contact = False                   # 몸통에 실제로 맞음(물리 충돌)
        self.t_contact = None
        self.ball_pts = []                     # 비행 중 프레임별 공 점수
        self.p1_ready = False
        self.record_points = 0
        self.manual = 0
        self.done = False
        self.src = '-'

    def on_cmd(self, t, deg, zone, src):
        if t < self.t_launch - 0.5:
            return
        self.cmds.append((t, deg, zone, src))
        if src == 'manual':
            self.manual += 1
        self.src = src

    def row(self):
        c = [x for x in self.cmds if x[3] != 'manual']
        before = [x for x in c if x[0] <= self.t_cross + 0.02]
        zx = before[-1][2] if before else None
        p = self.plan
        return dict(id=self.id, t_launch=round(self.t_launch, 3), y=round(p['y'], 3), h=round(p['h'], 3),
                    speed=round(p['speed'], 2), level=p.get('level'), spin_type=p.get('spin_type'), spin=round(p.get('spin', 0.0), 2), gt_angle=round(self.gt_angle, 2),
                    gt_zone=self.gt_zone, t_cross=round(p['t_cross'], 3),
                    keeper_at_cross=None if self.keeper_at_cross is None else round(self.keeper_at_cross, 2),
                    blocked=self.blocked, contact=self.contact,
                    kicker_clip=self.plan.get('kicker', {}).get('clip'), kicker_foot=self.plan.get('kicker', {}).get('foot'),
                    kicker_h=self.plan.get('kicker', {}).get('height'), kicker_dec=self.plan.get('kicker', {}).get('deceive_deg'), clearance=None if self.clearance is None else round(self.clearance, 3),
                    n_cmd=len(c), first_cmd_s=round(c[0][0] - self.t_launch, 3) if c else None,
                    first_zone=c[0][2] if c else None, zone_at_cross=zx,
                    zone_err=None if zx is None else abs(zx - self.gt_zone),
                    ball_pts=round(sum(self.ball_pts) / len(self.ball_pts), 2) if self.ball_pts else 0.0,
                    p1_ready=self.p1_ready, record_points=self.record_points, manual=self.manual, src=self.src)


class Metrics:
    """세션 집계: 슛 기록 목록 + 실기 스택 모니터 상태 집계."""

    def __init__(self):
        self.shots = []
        self.timing = [0, 0]           # (OK 수, 전체 보고 수)
        self.manual = 0
        self.ros = False               # ROS 연동이면 P1·타이밍 지표 유효
        self.wall0 = time.time()

    def add(self, rec):
        self.shots.append(rec)

    def on_timing(self, ok):
        self.timing[1] += 1
        self.timing[0] += 1 if ok else 0

    def rows(self):
        return [s.row() for s in self.shots if s.done]

    def result(self, sim_t=0.0):
        rows = self.rows()
        n = len(rows)

        def rate(key):
            return round(sum(1 for r in rows if r[key]) / n, 3) if n else None
        fc = [r['first_cmd_s'] for r in rows if r['first_cmd_s'] is not None]
        ze = [r['zone_err'] for r in rows if r['zone_err'] is not None]
        bp = [r['ball_pts'] for r in rows]
        out = dict(n_shots=n, blocked=sum(1 for r in rows if r['blocked']), block_rate=rate('blocked'),
                   zone_ok=sum(1 for r in rows if r['zone_err'] == 0), zone_rate=round(sum(1 for r in rows if r['zone_err'] == 0) / n, 3) if n else None,
                   zone_err_max=max(ze) if ze else None, zone_err_mean=round(sum(ze) / len(ze), 2) if ze else None,
                   cmd_shots=sum(1 for r in rows if r['n_cmd']), cmd_rate=round(sum(1 for r in rows if r['n_cmd']) / n, 3) if n else None,
                   first_cmd_mean=round(sum(fc) / len(fc), 3) if fc else None, first_cmd_max=round(max(fc), 3) if fc else None,
                   ball_pts_mean=round(sum(bp) / len(bp), 2) if bp else None,
                   p1_ready=sum(1 for r in rows if r['p1_ready']), p1_rate=rate('p1_ready') if self.ros else None,
                   timing_ok_rate=round(self.timing[0] / self.timing[1], 3) if self.timing[1] else None,
                   timing_reports=self.timing[1], manual=sum(r['manual'] for r in rows),
                   sim_time_s=round(sim_t, 1), wall_s=round(time.time() - self.wall0, 1))
        return out


def judge(res, criteria):
    """(rows[[기준, 기대, 실제, PASS|FAIL|N/A]], ok)"""
    rows, ok = [], True
    val = {'min_block_rate': res.get('block_rate'), 'min_zone_rate': res.get('zone_rate'), 'max_zone_err': res.get('zone_err_max'),
           'max_first_cmd_s': res.get('first_cmd_mean'), 'min_cmd_rate': res.get('cmd_rate'), 'min_ball_pts': res.get('ball_pts_mean'),
           'min_p1_rate': res.get('p1_rate'), 'min_timing_ok': res.get('timing_ok_rate')}
    for k, want in (criteria or {}).items():
        if k not in CRITERIA:
            continue
        got = val.get(k)
        if got is None:
            st = 'N/A'
        elif k.startswith('min_'):
            st = 'PASS' if got >= want else 'FAIL'
        else:
            st = 'PASS' if got <= want else 'FAIL'
        if st == 'FAIL':
            ok = False
        rows.append([k, want, got, st])
    if res.get('n_shots', 0) == 0:
        ok = False
        rows.append(['n_shots', '≥1', 0, 'FAIL'])
    return rows, ok
