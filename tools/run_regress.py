#!/usr/bin/env python3
"""회귀 시나리오 실행기: scenarios/*.yaml (cond + shots + criteria) 를 차례로 돌려 PASS/FAIL 리포트를 만든다.

  python3 tools/run_regress.py scenarios/            # 전체, ROS 없이 (키퍼: cond.keeper.source 가 auto 면 이상 응답)
  python3 tools/run_regress.py scenarios/R01_x.yaml --out results/regress/x
  source ... && python3 tools/run_regress.py scenarios/ --ros        # /lidar 발행 + 실기 스택 MLP 가 키퍼 조종 (실시간)
      --stack 을 주면 실기 스택도 자동으로 띄운다 (cond.ros.stack 과 같음)

YAML: name, description, cond{shot,keeper,sensor,scene,ros}, shots [[y, h, speed, spin], ...] (없으면 cond.shot.n·seed 로 무작위),
      criteria {기준: 값}, faults [{sensor: lidar1|lidar2, t0, t1}] (슛 번호 기준 구간: t0 ≤ 슛 id < t1 동안 발행 중단)
결과: <out>/report.md, report.json, <시나리오>/shots.csv. 하나라도 FAIL 이면 종료 코드 1.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from rk_sim.evaluate import SHOT_COLS, judge  # noqa: E402
from rk_sim.runner import DEFAULT_COND, ShotSequencer, make_engine, merge_cond  # noqa: E402
from rk_sim.result_paths import new_run  # noqa: E402
from rk_sim.timing import AVAILABLE_PROFILES  # noqa: E402


def run_one(sc, ros, stack_flag, log=print, timing_profile=None):
    cond = merge_cond(DEFAULT_COND, sc.get('cond'))
    if timing_profile is not None:
        cond['sensor']['timing_profile'] = timing_profile
    shots = sc.get('shots')
    n = len(shots) if shots else int(cond['shot']['n'])
    seed = int(cond['shot']['seed'])
    eng = make_engine(cond, seed=seed)
    seq = ShotSequencer(eng, cond, np.random.default_rng(seed), log=log)
    faults = sc.get('faults') or []
    link = stack = None
    t0 = time.time()
    if ros:
        import rclpy
        from rk_sim.roslink import RosLink
        rclpy.init()
        link = RosLink(eng, seq, difop=cond['ros']['difop'], log=log)
        seq.ros_ok = True
        seq.met.ros = True
        seq.events = link.events
        if stack_flag or cond['ros']['stack']:
            from rk_sim.stack import StackProc
            stack = StackProc(publish_mode=cond['ros']['publish_mode'], log=log)
            time.sleep(12.0)
    # 슛 표적을 미리 정해 두고(시나리오에 있으면 그대로) 시퀀서의 plan 을 덮어쓴다
    targets = [list(map(float, s)) for s in shots] if shots else None
    orig_plan = seq.plan_shot
    seq.plan_shot = lambda target=None: orig_plan(targets[seq.n_done] if targets and seq.n_done < len(targets) else None)
    seq.start_series(n)
    try:
        while seq.n_done < n and eng.t < 60.0 * n + 60.0:
            key, fr = eng.step_to_next_frame()
            if link is not None:
                sid = seq.n_done
                link.disabled = {f['sensor'] for f in faults if float(f.get('t0', 0)) <= sid < float(f.get('t1', 0))}
                link.on_frame(key, fr)
                link.spin(0.0)
            seq.on_frame(key, fr)
            seq.tick()
    finally:
        if stack is not None:
            stack.stop()
        if link is not None:
            import rclpy
            link.close()
            try:
                rclpy.shutdown()
            except Exception:       # noqa: BLE001
                pass
        eng.destroy()
    res = seq.met.result(eng.t)
    res['wall_s'] = round(time.time() - t0, 1)
    res['speedup'] = round(eng.t / max(res['wall_s'], 1e-3), 1)
    res['timing_profile'] = eng.timing.profile
    return res, seq.met.rows()


def fmt(v):
    if isinstance(v, float):
        return f'{v:g}'
    return '-' if v is None else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='*')
    ap.add_argument('--out')
    ap.add_argument('--ros', action='store_true')
    ap.add_argument('--stack', action='store_true')
    ap.add_argument('--timing-profile', choices=AVAILABLE_PROFILES, default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = str(new_run('experiments', 'regress'))
    root = os.path.join(os.path.dirname(__file__), '..')
    paths = a.paths or [os.path.join(root, 'scenarios')]
    files = []
    for p in paths:
        files += sorted(glob.glob(os.path.join(p, '*.yaml'))) if os.path.isdir(p) else [p]
    os.makedirs(a.out, exist_ok=True)
    report, all_ok = [], True
    for f in files:
        sc = yaml.safe_load(open(f)) or {}
        if 'cond' not in sc and 'criteria' not in sc:
            continue
        name = sc.get('name') or os.path.basename(f)
        print(f'▶ {name}: {sc.get("description", "")}', flush=True)
        res, rows = run_one(sc, a.ros, a.stack, timing_profile=a.timing_profile)
        crit, ok = judge(res, sc.get('criteria'))
        all_ok &= ok
        d = os.path.join(a.out, os.path.splitext(os.path.basename(f))[0])
        os.makedirs(d, exist_ok=True)
        import csv
        with open(os.path.join(d, 'shots.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=SHOT_COLS)
            w.writeheader()
            w.writerows(rows)
        summary = ' · '.join(f'{k} {fmt(g)}/{fmt(w_)}' for k, w_, g, s in crit if s == 'FAIL') or \
            f'차단 {res["blocked"]}/{res["n_shots"]} · 구역 {res["zone_ok"]}/{res["n_shots"]} · 첫 명령 {fmt(res["first_cmd_mean"])} s'
        print(f'   {"PASS" if ok else "FAIL"} {summary}  ({res["wall_s"]} s, x{res["speedup"]})', flush=True)
        report.append(dict(file=f, name=name, ok=ok, criteria=crit, metrics=res))
    md = [f'# 회귀 테스트 리포트 ({time.strftime("%Y-%m-%d %H:%M")})', '', '| 시나리오 | 판정 | 슛 | 차단 | 구역 일치 | 첫 명령 평균 | 실패 기준 |', '|---|---|---|---|---|---|---|']
    for r in report:
        m = r['metrics']
        fails = ', '.join(c[0] for c in r['criteria'] if c[3] == 'FAIL')
        md.append(f'| {r["name"]} | {"PASS" if r["ok"] else "FAIL"} | {m["n_shots"]} | {m["blocked"]} | {m["zone_ok"]} | {fmt(m["first_cmd_mean"])} | {fails} |')
    for r in report:
        md += ['', f'## {r["name"]}', '', '| 기준 | 기대 | 실제 | 판정 |', '|---|---|---|---|']
        md += [f'| {k} | {fmt(w_)} | {fmt(g)} | {s} |' for k, w_, g, s in r['criteria']]
    with open(os.path.join(a.out, 'report.md'), 'w') as fh:
        fh.write('\n'.join(md) + '\n')
    with open(os.path.join(a.out, 'report.json'), 'w') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=str)
    print(f'리포트: {os.path.join(a.out, "report.md")} → {"전체 통과" if all_ok else "실패 있음"}', flush=True)
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
