#!/usr/bin/env python3
"""0단계 오라클 (E2): 심 정답 공 위치 + 실기 수준 잡음 → 중력 포함 탄도 피팅 → 통과점 각으로 명령 → 모터 모델 → 차단율.

관측: 프레임에 공 점이 크롭 안에 min_pts 개 이상 찍힌 프레임만. 위치 = 정답(t_ball) + N(0, σ) + 센서별 Z 바이어스(lidar1 +b, lidar2 −b).
      도착 = 프레임 발행 시각(t_emit, 실기 타이밍 모델) + 스택 지연 36 ms (수신 → CAN).
정책(탐욕): 관측이 n_min 개 이상 모이면 새 관측마다 최근 5개로 피팅한 통과점의 화면각으로 명령.
상한 기준:
  gt_first : 첫 관측 도착 때 정답 각으로 명령 (센서 지연·모터만 남은 상한)
  gt_launch: 킥 순간 + 36 ms 에 정답 각 (센서 지연도 없는 모터 한계)
  stay0    : 움직이지 않음
결과: 수준·회전·속도별 차단율 표 (JSON + 콘솔).
  python3 rl/oracle.py DATA_DIR [--out results/rl/oracle.json]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rk_sim.evaluate import Geometry  # noqa: E402
from rk_sim.ball import DEFAULT_BALL_RADIUS  # noqa: E402
from rl.data import FCOL, chunks, load_chunk  # noqa: E402
from rl.keeper_vec import KeeperVec  # noqa: E402

G = 9.81
STACK = 0.036


def geometry_for_floor(floor_z, ball_radius=0.105):
    floor_z = float(floor_z)
    if not np.isfinite(floor_z):
        raise ValueError('Recorded floor_z must be finite')
    if not np.isfinite(ball_radius) or ball_radius <= 0:
        raise ValueError('Recorded ball radius must be positive and finite')
    return Geometry(dict(floor_z=floor_z, pivot_height=0.26, body_width=0.55, body_length=2.30, ball_radius=ball_radius))


GEO = geometry_for_floor(0.0, DEFAULT_BALL_RADIUS)  # Current live scene; unmarked historical shots retain their old floor below.
SIGMAS = (0.0, 0.025, 0.05)
BIASES = (0.0, 0.0335)
NMINS = (2, 3, 4)
VARIANTS = [f's{int(s * 1000)}_b{int(b * 1000)}_n{n}' for s in SIGMAS for b in BIASES for n in NMINS] + ['gt_first', 'gt_launch', 'stay0']


def fit_cross(ts, P, w=None):
    """중력 포함 등속 피팅 → (y, z, t*) at x = 0. ts 상대 시각 (마지막 = 0)."""
    A = np.c_[np.ones_like(ts), ts]
    cx, *_ = np.linalg.lstsq(A, P[:, 0], rcond=None)
    cy, *_ = np.linalg.lstsq(A, P[:, 1], rcond=None)
    cz, *_ = np.linalg.lstsq(A, P[:, 2] + 0.5 * G * ts ** 2, rcond=None)
    if cx[1] >= -0.5:
        return None
    t = -cx[0] / cx[1]
    return cy[0] + cy[1] * t, cz[0] + cz[1] * t - 0.5 * G * t ** 2, t


def screen_deg(y, z, geo=GEO):
    return float(np.degrees(np.arctan2(y, z - geo.pivot_z)))


def run_shot(sh, rng, min_pts=2):
    geo = geometry_for_floor(sh.meta.get('floor_z', sh.meta.get('plan', {}).get('floor_z', -0.21)),
                             sh.meta.get('ball_radius', sh.meta.get('plan', {}).get('ball_radius', 0.105)))
    f = sh.frames
    ok = (f[:, FCOL['n_ball_crop']] >= min_pts) & np.isfinite(f[:, FCOL['t_ball']]) & (f[:, FCOL['t_ball']] > sh.t_launch) & \
         (f[:, FCOL['t_ball']] < sh.t_cross)
    obs = f[ok]
    obs = obs[np.argsort(obs[:, FCOL['t_emit']])]
    nv = len(VARIANTS)
    kv = KeeperVec(nv)
    kv.t = sh.t_launch - 0.2
    gt_ang = screen_deg(sh.cross[1], sh.cross[2], geo)
    i_first, i_launch = VARIANTS.index('gt_first'), VARIANTS.index('gt_launch')
    m = np.zeros(nv, bool)
    m[i_launch] = True
    kv.advance_to(sh.t_launch + STACK)
    kv.command(m, np.full(nv, gt_ang), sh.t_launch + STACK)
    tb = obs[:, FCOL['t_ball']]
    truth = sh.pos(tb)
    sens = obs[:, FCOL['sensor']]
    noisy = {}
    for s in SIGMAS:
        for b in BIASES:
            P = truth + rng.normal(0, s, truth.shape) if s > 0 else truth.copy()
            P[:, 2] += np.where(sens == 0, b, -b)
            noisy[(s, b)] = P
    first_cmd = {}
    for k in range(len(obs)):
        t_arr = obs[k, FCOL['t_emit']] + STACK
        if t_arr >= sh.t_cross:
            break
        kv.advance_to(t_arr)
        ang = np.zeros(nv)
        m = np.zeros(nv, bool)
        if k == 0:
            m[i_first], ang[i_first] = True, gt_ang
        j = 0
        for s in SIGMAS:
            for b in BIASES:
                lo = max(0, k - 4)
                r = fit_cross(tb[lo:k + 1] - tb[k], noisy[(s, b)][lo:k + 1]) if k >= 1 else None
                for n in NMINS:
                    if k + 1 >= n and r is not None:
                        m[j], ang[j] = True, float(np.clip(screen_deg(r[0], r[1], geo), -75, 75))
                        first_cmd.setdefault(j, t_arr - sh.t_launch)
                    j += 1
        if m.any():
            kv.command(m, ang, t_arr)
    kv.advance_to(sh.t_cross)
    blocked = np.array([geo.blocked(sh.cross[1], sh.cross[2], a)[0] for a in kv.angle])
    return dict(level=sh.level, spin=sh.spin, speed=sh.speed, gt_angle=gt_ang, n_obs=int(len(obs)),
                t_flight=sh.t_cross - sh.t_launch, first_obs=(float(obs[0, FCOL['t_emit']] + STACK - sh.t_launch) if len(obs) else None),
                blocked=blocked.tolist(), first_cmd=[first_cmd.get(j) for j in range(nv)])


def work(fn):
    rng = np.random.default_rng(abs(hash(os.path.basename(fn))) % (2 ** 32))
    return [run_shot(s, rng) for s in load_chunk(fn)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data')
    ap.add_argument('--out', default=None)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    with Pool(a.procs) as p:
        rows = [r for rs in p.map(work, chunks(a.data)) for r in rs]
    B = np.array([r['blocked'] for r in rows], bool)
    lv = np.array([r['level'] for r in rows])
    out = dict(n=len(rows), variants=VARIANTS, overall=B.mean(0).round(4).tolist(),
               by_level={L: B[lv == L].mean(0).round(4).tolist() for L in ('u12', 'hs', 'amateur', 'pro')},
               by_spin={s: B[np.array([r['spin'] for r in rows]) == s].mean(0).round(4).tolist() for s in sorted({r['spin'] for r in rows})},
               n_level={L: int((lv == L).sum()) for L in ('u12', 'hs', 'amateur', 'pro')},
               first_obs_med=float(np.nanmedian([r['first_obs'] if r['first_obs'] is not None else np.nan for r in rows])),
               t_flight_by_level={L: float(np.median([r['t_flight'] for r in rows if r['level'] == L])) for L in ('u12', 'hs', 'amateur', 'pro')},
               n_obs_med=float(np.median([r['n_obs'] for r in rows])))
    print(f"슛 {out['n']}, 첫 관측 도착 중앙값 {out['first_obs_med'] * 1000:.0f} ms, 관측 수 중앙값 {out['n_obs_med']:.0f}")
    print(f"{'변형':16s} {'전체':>6s} " + ' '.join(f'{L:>8s}' for L in ('u12', 'hs', 'amateur', 'pro')))
    for j, v in enumerate(VARIANTS):
        print(f"{v:16s} {out['overall'][j]:6.3f} " + ' '.join(f"{out['by_level'][L][j]:8.3f}" for L in ('u12', 'hs', 'amateur', 'pro')))
    from rk_sim.result_paths import output_path
    path = output_path(a.out, 'oracle', 'oracle_val.json', group='experiments/학습')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        json.dump(dict(out, rows=rows), f)


if __name__ == '__main__':
    main()
