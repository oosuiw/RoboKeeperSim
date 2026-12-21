#!/usr/bin/env python3
"""관측 XYZ의 진단용 방향표를 sim2real/airy_pattern 아래에 저장한다.

운영 빔은 build_airy_pattern.py로 원시 발사 방위각과 DIFOP에서 만든다.

Airy 는 반구형 스캐너라 같은 링이라도 방위에 따라 고도각이 최대 1~2° 변한다. 그래서 링별 상수가 아니라
셀별 단위 방향 벡터 표 dir[blk, ring] 을 만든다. 프레임마다 블록 수(859~900)가 달라 블록 인덱스가
어긋날 수 있으므로, 블록의 실제 방위(저고도 링의 원형 평균)로 정규 블록 인덱스 k 를 정한다:
    k = round((start_az - az_blk) / step),  start_az = 180°, step = |omega| * block_dt ≈ 0.398°
각 셀의 방향은 여러 프레임 관측의 평균 단위 벡터, 관측이 없는 셀은 링 안에서 블록 방향으로 보간한다.
"""
import argparse, sys
import numpy as np
from pathlib import Path
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path


DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('i', '<f4'), ('ring', '<u2'), ('t', '<f8'), ('f', 'u1')])
N_RINGS = 96
N_BLOCKS = 900
START_AZ = 180.0


def analyze(bags, topic, max_frames):
    EL, AZO = [], []                              # 프레임별 (B,96) 고도각, 명목 방위 대비 오프셋
    cnt = np.zeros((N_BLOCKS, N_RINGS))
    fired = np.zeros((N_BLOCKS, N_RINGS))      # 창 안에 있어 반환 가능했던 횟수 (= 블록 관측 횟수)
    w_list, dt_list, heights, ring_order, frames = [], [], [], None, 0
    for bag in bags:
        with AnyReader([Path(bag)]) as r:
            conns = [c for c in r.connections if c.topic == topic]
            for c, ts, raw in r.messages(connections=conns):
                m = r.deserialize(raw, c.msgtype)
                a = np.frombuffer(bytes(m.data), dtype=DT).reshape(m.height, m.width)
                if ring_order is None:
                    ring_order = a['ring'][0].copy()
                hdr = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                xyz = np.stack([a['x'], a['y'], a['z']], -1).astype(np.float64)
                rng = np.linalg.norm(xyz, axis=-1)
                v = np.isfinite(rng) & (rng > 0.15)
                d = np.where(v[..., None], xyz / np.where(v, rng, 1)[..., None], np.nan)
                el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
                low = np.nanmedian(el, axis=0) < 30
                az = np.arctan2(d[..., 1], d[..., 0])
                cz = np.nanmean(np.where(v[:, low], np.exp(1j * az[:, low]), np.nan), axis=1)
                az_blk = np.degrees(np.angle(cz))
                okb = np.isfinite(az_blk) & (np.abs(cz) > 0.9)
                if okb.sum() < 100:
                    continue
                # 회전율: 블록 시간 vs 방위
                tb = np.nanmedian(np.where(v, a['t'] - hdr, np.nan), axis=1)
                okt = okb & np.isfinite(tb)
                azu = np.degrees(np.unwrap(np.radians(az_blk[okt])))
                w, _ = np.polyfit(tb[okt], azu, 1)
                w_list.append(w)
                blk = np.arange(m.height)
                kdt, _ = np.polyfit(blk[np.isfinite(tb)], tb[np.isfinite(tb)], 1)
                dt_list.append(kdt)
                step = abs(w) * kdt
                k = np.round(((START_AZ - az_blk[okb]) % 360.0) / step).astype(int) % N_BLOCKS
                # 셀 누적 (프레임별 표에 넣고 나중에 중앙값)
                el_f = np.full((N_BLOCKS, N_RINGS), np.nan)
                azo_f = np.full((N_BLOCKS, N_RINGS), np.nan)
                nominal = np.radians(START_AZ) - np.radians(step) * k
                el_f[k] = np.degrees(np.arcsin(np.clip(d[blk[okb], :, 2], -1, 1)))
                azo_f[k] = np.degrees((np.arctan2(d[blk[okb], :, 1], d[blk[okb], :, 0]) - nominal[:, None] + np.pi) % (2 * np.pi) - np.pi)
                EL.append(el_f.astype(np.float32)); AZO.append(azo_f.astype(np.float32))
                cnt[k] += v[blk[okb]]
                fired[k] += 1
                heights.append(m.height)
                frames += 1
                if frames >= max_frames:
                    break
        if frames >= max_frames:
            break
    omega = float(np.median(w_list))
    block_dt = float(np.median(dt_list))
    step = abs(omega) * block_dt
    # 셀 방향: 프레임 중앙값. 링 안에서 블록 방향 이동 중앙값과 0.25° 이상 다른 셀(다중 경로 등)은 치환.
    have = cnt > 0
    with np.errstate(all='ignore'):
        el_tab = np.nanmedian(np.stack(EL), axis=0)
        azoff_tab = np.nanmedian(np.stack(AZO), axis=0)
    nominal_az = np.radians(START_AZ) - np.radians(step) * np.arange(N_BLOCKS)
    from scipy.ndimage import median_filter
    for ring in range(N_RINGS):
        for tab, thr in ((el_tab, 0.25), (azoff_tab, 0.5)):
            col = tab[:, ring]
            ok = np.isfinite(col)
            if ok.sum() < 10:
                continue
            filled = col.copy()
            kb = np.arange(N_BLOCKS)
            filled[~ok] = np.interp(kb[~ok], kb[ok], col[ok])
            run = median_filter(filled, size=15, mode='nearest')
            bad = ok & (np.abs(col - run) > thr)
            col[bad] = run[bad]
            tab[:, ring] = col
    for ring in range(N_RINGS):
        ok = np.isfinite(el_tab[:, ring])
        if ok.sum() < 10:
            continue
        kb = np.arange(N_BLOCKS)
        # 창 안 블록은 보간, 바깥은 양끝값 유지(np.interp 기본)
        el_tab[~ok, ring] = np.interp(kb[~ok], kb[ok], el_tab[ok, ring])
        azoff_tab[~ok, ring] = np.interp(kb[~ok], kb[ok], azoff_tab[ok, ring])
    el = np.radians(el_tab)
    azf = nominal_az[:, None] + np.radians(azoff_tab)
    dir_full = np.stack([np.cos(el) * np.cos(azf), np.cos(el) * np.sin(azf), np.sin(el)], -1)
    valid_freq = np.where(fired > 0, cnt / np.maximum(fired, 1), np.nan)
    coverage = have.mean(axis=0)
    return dict(dir=dir_full.astype(np.float32), dir_measured=have, hit_freq=valid_freq.astype(np.float32),
                elev_deg=el_tab.astype(np.float32), az_offset_deg=azoff_tab.astype(np.float32),
                ring_order=ring_order, omega_deg_s=omega, block_dt_s=block_dt, start_az_deg=START_AZ,
                frames=frames, heights=np.array(heights), coverage_by_ring=coverage)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bags', nargs='+')
    ap.add_argument('-o', '--out', type=Path)
    ap.add_argument('-n', '--frames', type=int, default=100)
    args = ap.parse_args()
    out = {}
    for key, topic in (('lidar1', '/lidar1/points'), ('lidar2', '/lidar2/points')):
        d = analyze(args.bags, topic, args.frames)
        meas = d['dir_measured']
        win = slice(225, 675)   # 대략 ±90° 창
        print(f"== {key}: frames {d['frames']}, heights {sorted(set(d['heights'].tolist()))}")
        print(f"  omega {d['omega_deg_s']:.2f} deg/s, block dt {d['block_dt_s']*1e6:.2f} us, step {abs(d['omega_deg_s'])*d['block_dt_s']:.4f} deg/blk")
        print(f"  measured cells in window: {meas[win].mean()*100:.1f} %; rings with <50% coverage: {np.where(d['coverage_by_ring'] < 0.25)[0].tolist()}")
        e = d['elev_deg']
        for ring in (0, 1, 2, 3, 10, 40, 95):
            print(f"  ring {ring:2d} elev by blk 225/337/450/562/674: {np.round(e[[225, 337, 450, 562, 674], ring], 2).tolist()}  azoff@450 {d['az_offset_deg'][450, ring]:+.2f}")
        for n_, v in d.items():
            out[f'{key}_{n_}'] = np.asarray(v)
    args.out = output_path(args.out, 'airy_pattern', 'airy_pattern_from_bag.npz', group='sim2real')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print('saved', args.out)


if __name__ == '__main__':
    main()
