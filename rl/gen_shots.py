#!/usr/bin/env python3
"""슛 점군 시퀀스 대량 생성 (인지 지도학습 + RL 재생 환경 공용 데이터).

슛마다: P1 배치 → 키커 도움닫기 → 킥 → 골라인 통과 + 0.1 s. 킥 0.6 s 전부터만 레이캐스트한다(그 전 프레임은 시각만 넘김).
키퍼는 슛과 무관하게 랜덤으로 움직인다(정답 누출 방지: 키퍼 몸이 라이다에 보여도 정답과 상관없게).

저장 (청크 npz, 슛 50개):
  dist  (F, 48, 448) uint32  거리 mm (0 = 미반환), 센서별 전방 크롭 (rl/common.crop_index)
  ent   (F, 48, 448) uint8   정답 개체 ID (FLOOR 1 CEILING 2 WALL 3 GOAL 4 BODY 5 BALL 6 PROP 7 KICKER 8)
  frames (F, 12) float64     shot, sensor(0/1), t_start, t_header, t_emit, t_ball(공 셀 평균 시각, 없으면 nan),
                             n_ball_full, n_ball_crop, keeper_deg, drop_head, drop_tail, n_kicker_crop
  traj  (T, 5) float64       shot, t, x, y, z  (킥부터 통과 + 0.1 s 까지 2 ms, 몸통 충돌 없는 자유 비행)
  geometry_id str            빔/TF/거리 형식 식별자 (이전 자료와 혼합 금지)
  shots json                 슛별 plan·t_launch·t_cross(절대)·gt_angle·gt_zone·키퍼 명령·키커
  python3 rl/gen_shots.py --out DIR --n 500 --seed 1
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rk_sim.ball import Ball  # noqa: E402
from rk_sim.runner import DEFAULT_COND, ShotSequencer, make_engine, merge_cond  # noqa: E402
from rl.common import crop_index, current_geometry_id, SENSORS  # noqa: E402
from rk_sim.timing import AVAILABLE_PROFILES  # noqa: E402

PRE = 0.6           # 킥 전 저장 구간 [s]
POST = 0.1          # 통과 뒤 저장 구간 [s]
CHUNK = 50


def keeper_schedule(rng, t0, t1):
    """슛과 무관한 랜덤 키퍼 명령 [(t, deg)]: 30 % 없음, 나머지 1~3 개."""
    if rng.random() < 0.3:
        return []
    k = int(rng.integers(1, 4))
    ts = np.sort(rng.uniform(t0, t1, k))
    return [(float(t), float(rng.uniform(-75, 75))) for t in ts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--timing-profile', choices=AVAILABLE_PROFILES, default='historical_20261110')
    ap.add_argument('--log_every', type=int, default=50)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if glob.glob(os.path.join(a.out, f's{a.seed:04d}_*.npz')):
        raise FileExistsError('Output already contains this seed; use a new directory to preserve existing data')
    cond = merge_cond(DEFAULT_COND, dict(shot=dict(hold=0.0, settle=0.2, interval=0.0, warmup=0.0),
                                         keeper=dict(source='none'), ros=dict(enabled=False),
                                         sensor=dict(timing_profile=a.timing_profile)))
    rng = np.random.default_rng(a.seed)
    eng = make_engine(cond, seed=a.seed)
    seq = ShotSequencer(eng, cond, np.random.default_rng(a.seed + 7919), log=lambda *x: None)
    CI = crop_index()
    geometry_id = current_geometry_id()
    idx = {k: (CI[k]['blocks'], CI[k]['rings']) for k in SENSORS}
    buf = dict(dist=[], ent=[], frames=[], traj=[], shots=[])
    n_chunk = 0
    t_wall0 = time.time()
    n_frames = 0
    sid = 0
    while sid < a.n:
        plan = seq.plan_shot()
        if plan is None:
            continue
        seq.place(plan)
        seq.kick()
        t_launch_est = seq.t_next if seq.phase == 'runup' else seq.rec.t_launch
        t_win0 = t_launch_est - PRE
        cmds = keeper_schedule(rng, max(eng.t, t_win0), t_launch_est + plan['t_cross'])
        sent = []
        for t, angle in cmds:
            def send(t=t, angle=angle):
                eng.command_keeper(angle, t_cmd=t)
                sent.append((round(t, 4), round(angle, 2)))
            eng.schedule(t, send)
        local = len(buf['shots'])
        while True:
            key = min(eng.next_frame, key=eng.next_frame.get)
            t0 = eng.next_frame[key]
            if t0 + eng.period <= t_win0:                      # 저장 구간 전: 레이캐스트 없이 시각만
                eng.next_frame[key] = t0 + eng.period
                eng.scene_update(t0 + eng.period)
                seq.tick()
                continue
            key, fr = eng.step_to_next_frame()
            seq.on_frame(key, fr)
            b, r = idx[key]
            d = fr.distance[np.ix_(b, r)].T
            e = fr.entity[np.ix_(b, r)].T
            dm = np.where(np.isfinite(d), np.rint(d * 1000.0), 0).astype(np.uint32)
            ballm = fr.entity == 6
            t_ball = float(fr.timestamp[ballm].mean()) if ballm.any() else np.nan
            buf['dist'].append(dm)
            buf['ent'].append(e.astype(np.uint8))
            buf['frames'].append([local, SENSORS.index(key), fr.t_start, fr.t_header, fr.t_emit, t_ball, int(ballm.sum()),
                                  int((e == 6).sum()), float(eng.ground_truth(fr.t_start)['keeper_angle_deg']),
                                  fr.drop_head, fr.drop_tail, int((e == 8).sum())])
            n_frames += 1
            seq.tick()
            if seq.rec is not None and eng.t >= seq.rec.t_cross + POST:
                break
        rec = seq.rec
        p = rec.plan
        bl = Ball(p['pos'], p['vel'], p.get('spin_vec', (0, 0, p['spin'])), eng.ball_params, t0=rec.t_launch, knuckle=p.get('knuckle'))
        for t in np.arange(rec.t_launch, rec.t_cross + POST, 0.002):
            buf['traj'].append([local, t, *bl.pos_at(t)])
        buf['shots'].append(dict(seed=a.seed, id=sid, plan=p, t_launch=rec.t_launch, t_cross=rec.t_cross, gt_angle=rec.gt_angle,
                                 gt_zone=rec.gt_zone, keeper_cmds=sent, kicker=p.get('kicker'), t_win0=t_win0))
        seq.abort()
        sid += 1
        if len(buf['shots']) >= CHUNK or sid == a.n:
            fn = os.path.join(a.out, f's{a.seed:04d}_{n_chunk:04d}.npz')
            np.savez_compressed(fn, dist=np.stack(buf['dist']), ent=np.stack(buf['ent']), frames=np.array(buf['frames']),
                                traj=np.array(buf['traj']), shots=json.dumps(buf['shots'], ensure_ascii=False), geometry_id=geometry_id)
            n_chunk += 1
            buf = dict(dist=[], ent=[], frames=[], traj=[], shots=[])
        if sid % a.log_every == 0 or sid == a.n:
            el = time.time() - t_wall0
            print(f'{time.strftime("%H:%M:%S")} seed {a.seed}: 슛 {sid}/{a.n}, {sid / el:.2f} 슛/s, {n_frames / el:.1f} 프레임/s', flush=True)
    eng.destroy()


if __name__ == '__main__':
    main()
