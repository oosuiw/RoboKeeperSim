#!/usr/bin/env python3
"""실기 bag 의 듀얼 Airy 타이밍 통계 → 심 엔진 타이밍 모델 입력.
측정: 프레임 주기 지터, 두 센서 위상(lidar2−lidar1 mod 100 ms)과 드리프트, 수신−헤더 지연, 프레임별 블록 수와
결손 위치(시간 간격), 블록 안 링 발사 시간 오프셋, 첫/마지막 블록 시각.
사용: analyze_bag_timing.py <bag> [<bag> ...] [-n 300] [--json config/airy_timing.json]"""
import argparse, json
from pathlib import Path
import sys

import numpy as np
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path


DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('ring', '<u2'), ('t', '<f8'), ('feature', 'u1')])
TOPICS = {'lidar1': '/lidar1/points', 'lidar2': '/lidar2/points'}


def collect(bags, max_frames):
    out = {k: dict(hdr=[], rx=[], height=[], gaps=[], first_rel=[], last_rel=[], ring_off=[], blk_dt=[]) for k in TOPICS}
    for bag in bags:
        with AnyReader([Path(bag)]) as r:
            conns = [c for c in r.connections if c.topic in TOPICS.values()]
            for c, ts, raw in r.messages(connections=conns):
                key = [k for k, t in TOPICS.items() if t == c.topic][0]
                d = out[key]
                if len(d['hdr']) >= max_frames:
                    continue
                m = r.deserialize(raw, c.msgtype)
                a = np.frombuffer(bytes(m.data), dtype=DT).reshape(m.height, m.width)
                hdr = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                d['hdr'].append(hdr)
                d['rx'].append(ts * 1e-9)
                d['height'].append(m.height)
                t = a['t']
                fin = np.isfinite(a['x'])
                tb = np.where(fin, t, np.nan)
                tmin = np.nanmin(tb, axis=1)                      # 블록 시작 시각
                ok = np.isfinite(tmin)
                if ok.sum() > 10:
                    idx = np.where(ok)[0]
                    dtb = np.diff(tmin[idx]) / np.diff(idx)      # 블록당 시간
                    d['blk_dt'].append(np.median(dtb))
                    gaps = np.diff(tmin[idx])
                    big = gaps > 1.6 * np.median(dtb)
                    for i in np.where(big)[0]:                   # 결손 블록: (프레임 내 위치 비율, 빠진 블록 수)
                        d['gaps'].append((idx[i] / m.height, round(gaps[i] / np.median(dtb)) - 1))
                    d['first_rel'].append(tmin[idx[0]] - hdr)
                    d['last_rel'].append(tmin[idx[-1]] - hdr)
                    # 블록 안 링 오프셋 (충분히 채워진 블록 20개 평균)
                    full = idx[fin[idx].sum(1) > 80][:20]
                    if len(full):
                        off = (tb[full] - tmin[full][:, None])
                        d['ring_off'].append(np.nanmean(off, axis=0))
    return out


def stats(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), mean=float(np.mean(x)), sd=float(np.std(x)), min=float(np.min(x)), max=float(np.max(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bags', nargs='+')
    ap.add_argument('-n', type=int, default=300)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()
    d = collect(a.bags, a.n)
    res = {}
    for k, v in d.items():
        hdr, rx = np.array(v['hdr']), np.array(v['rx'])
        per = np.diff(hdr)
        res[k] = dict(period_ms=stats(per * 1e3), rx_minus_hdr_ms=stats((rx - hdr) * 1e3), height=stats(v['height']),
                      height_hist={int(h): int(c) for h, c in zip(*np.unique(v['height'], return_counts=True))},
                      first_block_rel_ms=stats(np.array(v['first_rel']) * 1e3), last_block_rel_ms=stats(np.array(v['last_rel']) * 1e3),
                      block_dt_us=stats(np.array(v['blk_dt']) * 1e6), n_gaps=len(v['gaps']),
                      gap_pos_hist=np.histogram([g[0] for g in v['gaps']], bins=10, range=(0, 1))[0].tolist() if v['gaps'] else [],
                      gap_len_hist={int(g): int(c) for g, c in zip(*np.unique([g[1] for g in v['gaps']], return_counts=True))} if v['gaps'] else {},
                      ring_offset_us=(np.nanmean(np.array(v['ring_off']), axis=0) * 1e6).round(2).tolist() if v['ring_off'] else [])
    # 위상: lidar2 헤더 − 가장 가까운 lidar1 헤더 (mod 100 ms)
    h1, h2 = np.array(d['lidar1']['hdr']), np.array(d['lidar2']['hdr'])
    if len(h1) > 2 and len(h2) > 2:
        ph = np.array([((x - h1[np.argmin(np.abs(h1 - x))]) % 0.1) for x in h2])
        t = h2 - h2[0]
        drift = np.polyfit(t, ph, 1)[0] if len(t) > 5 else 0.0
        res['phase_l2_minus_l1_ms'] = dict(**stats(ph * 1e3), drift_us_per_s=float(drift * 1e6), span_s=float(t[-1]))
        # 수신 지연 차이 (두 센서 시계 상대 오프셋 추정: rx−hdr 평균 차)
        res['rx_minus_hdr_diff_ms'] = float((np.mean(np.array(d['lidar2']['rx']) - h2) - np.mean(np.array(d['lidar1']['rx']) - h1)) * 1e3)
    print(json.dumps(res, indent=1))
    path = output_path(a.json, 'bag_timing', 'timing.json', group='sim2real')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
