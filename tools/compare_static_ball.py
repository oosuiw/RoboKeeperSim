#!/usr/bin/env python3
"""정지 공 비교: 실기 bag 의 공 관측(센서별 점 수·범위·구 피팅 중심) vs 심(RGL) 같은 배치.

사용:  python3 tools/compare_static_ball.py <bag_dir> [--ball-z Z | --scan-z] [--frames 60]
공의 x,y 는 실기 두 센서 피팅의 평균으로 두고, z 는 지정하거나 스캔한다 (바닥 접촉이면 floor_z + 공 반지름).
"""
import argparse, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rk_sim import scene as sc  # noqa: E402
from rk_sim.indoor400 import RADIUS_M  # noqa: E402

DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('i', '<f4'), ('ring', '<u2'), ('t', '<f8'), ('f', 'u1')])
ROI = ((7.5, 9.5), (-0.6, 0.6), (-0.3, 1.0))   # base_link


def sphere_fit(P, r=RADIUS_M):
    c0 = P.mean(0) + np.array([r * 0.7, 0, 0])
    f = lambda c: np.linalg.norm(P - c, axis=1) - r
    s = least_squares(f, c0)
    return s.x, f(s.x)


def stats(frames_pts, radius=RADIUS_M):
    """frames_pts: 프레임별 (N,3) base_link 점 리스트."""
    cnt = np.array([len(P) for P in frames_pts])
    allP = np.concatenate([P for P in frames_pts if len(P)]) if cnt.sum() else np.zeros((0, 3))
    cents, resid = [], []
    for P in frames_pts:
        if len(P) >= 4:
            c, r = sphere_fit(P, radius); cents.append(c); resid += list(r)
    cents = np.array(cents) if cents else np.full((1, 3), np.nan)
    return dict(n_mean=cnt.mean(), n_sd=cnt.std(), n_min=cnt.min(), n_max=cnt.max(),
                ext=(allP.min(0), allP.max(0)) if len(allP) else None,
                center=cents.mean(0), center_sd=cents.std(0),
                resid_p50=np.percentile(np.abs(resid), 50) if resid else np.nan,
                resid_p95=np.percentile(np.abs(resid), 95) if resid else np.nan)


def fmt(s):
    e = s['ext']
    ext = f"y[{e[0][1]:+.3f},{e[1][1]:+.3f}] z[{e[0][2]:+.3f},{e[1][2]:+.3f}]" if e else 'none'
    return (f"pts/frame {s['n_mean']:5.1f}±{s['n_sd']:.1f} ({s['n_min']}..{s['n_max']}) | {ext} | "
            f"sphere c {np.round(s['center'], 3)} sd {np.round(s['center_sd'], 3)} | resid p50/p95 {s['resid_p50']*1e3:.1f}/{s['resid_p95']*1e3:.1f} mm")


def real_stats(bag, n_frames, radius=RADIUS_M):
    from rosbags.highlevel import AnyReader
    out, tfs = {}, {}
    with AnyReader([Path(bag)]) as r:
        for c, ts, raw in r.messages(connections=[x for x in r.connections if x.topic == '/tf']):
            m = r.deserialize(raw, c.msgtype)
            tfs = {t.child_frame_id: (t.transform.translation, t.transform.rotation) for t in m.transforms}
            break
        for key, topic in (('lidar1', '/lidar1/points'), ('lidar2', '/lidar2/points')):
            frames, n = [], 0
            for c, ts, raw in r.messages(connections=[x for x in r.connections if x.topic == topic]):
                m = r.deserialize(raw, c.msgtype)
                a = np.frombuffer(bytes(m.data), dtype=DT)
                tr, q = tfs[m.header.frame_id]
                P = np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)
                P = quat_rot(q, P) + np.array([tr.x, tr.y, tr.z])
                frames.append(P[roi_mask(P)]); n += 1
                if n >= n_frames:
                    break
            out[key] = stats(frames, radius)
    return out, tfs


def quat_rot(q, P):
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return P @ R.T


def roi_mask(P):
    ok = np.isfinite(P[:, 0])
    for i, (lo, hi) in enumerate(ROI):
        ok &= (P[:, i] > lo) & (P[:, i] < hi)
    return ok


def quat_to_T(tr, q):
    T = np.eye(4)
    T[:3, :3] = quat_rot(q, np.eye(3)).T
    T[:3, 3] = [tr.x, tr.y, tr.z]
    return T


def sim_stats(sensors, scn, ball_center, n_frames, seed=0):
    scn.set_ball(ball_center)
    out = {}
    for key, s in sensors.items():
        frames = []
        for i in range(n_frames):
            fr = s.capture(i * 0.1)
            P = fr.points().astype(np.float64)
            P = P @ s.T_bs[:3, :3].T + s.T_bs[:3, 3]
            frames.append(P[roi_mask(P)])
        out[key] = stats(frames, scn.p['ball_radius'])
    return out


def ring_summary_real(bag, n_frames=10):
    from rosbags.highlevel import AnyReader
    out = {}
    with AnyReader([Path(bag)]) as r:
        for key, topic in (('lidar1', '/lidar1/points'), ('lidar2', '/lidar2/points')):
            rows, n = [], 0
            for c, ts, raw in r.messages(connections=[x for x in r.connections if x.topic == topic]):
                m = r.deserialize(raw, c.msgtype)
                a = np.frombuffer(bytes(m.data), dtype=DT).reshape(m.height, m.width)
                sel = np.isfinite(a['x']) & (a['x'] > 7.5) & (a['x'] < 9.5) & (np.abs(a['y']) < 0.6) & (a['z'] < 0.9) & (a['z'] > -0.3)
                for b, rg in zip(*np.where(sel)):
                    pt = a[b, rg]; d = float(np.sqrt(pt['x'] ** 2 + pt['y'] ** 2 + pt['z'] ** 2))
                    rows.append((rg, np.degrees(np.arctan2(pt['y'], pt['x'])), np.degrees(np.arcsin(pt['z'] / d)), d, pt['z'], pt['i']))
                n += 1
                if n >= n_frames:
                    break
            out[key] = np.array(rows)
    return out


def ring_summary_sim(sensors, n_frames=10):
    out = {}
    for key, s in sensors.items():
        rows = []
        for i in range(n_frames):
            fr = s.capture(i * 0.1)
            hit = fr.hit & (fr.entity == sc.BALL)
            for b, rg in zip(*np.where(hit)):
                x, y, z = fr.xyz[b, rg]; d = float(fr.distance[b, rg])
                rows.append((rg, np.degrees(np.arctan2(y, x)), np.degrees(np.arcsin(z / d)), d, z, fr.intensity[b, rg]))
        out[key] = np.array(rows)
    return out


def print_rings(tag, rows_by_key, n_frames):
    for key, R in rows_by_key.items():
        if len(R) == 0:
            print(f'  [{tag}] {key}: no ball hits'); continue
        print(f'  [{tag}] {key}: {len(R)/n_frames:.1f} hits/frame')
        for rg in np.unique(R[:, 0]).astype(int):
            S = R[R[:, 0] == rg]
            print(f'      ring {rg:2d}: n/frame {len(S)/n_frames:4.1f}  az [{S[:,1].min():+6.2f},{S[:,1].max():+6.2f}]  el {S[:,2].mean():5.2f}  d {S[:,3].mean():.3f}±{S[:,3].std():.3f}  z_sensor {S[:,4].min():.3f}..{S[:,4].max():.3f}  int {S[:,5].mean():.1f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bag')
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--ball-radius', type=float, default=RADIUS_M,
                    help='공 반지름 (m, 기본값 %(default)s)')
    ap.add_argument('--ball-z', type=float, default=None, help='공 중심 z (base_link). 생략 시 floor_z+r')
    ap.add_argument('--scan-z', action='store_true', help='z 를 스캔해 두 센서 피팅 중심을 가장 잘 재현하는 값 탐색')
    ap.add_argument('--range-noise', type=float, default=0.01)
    ap.add_argument('--pattern', default=str(ROOT / 'config' / 'airy_pattern.npz'))
    ap.add_argument('--beam-div', type=float, default=0.0, help='빔 발산 반각 [deg], 0=중심 광선만')
    ap.add_argument('--lidar2-pitch', type=float, default=0.0, help='lidar2 장착 피치 보정 [deg] (+ = 위로)')
    ap.add_argument('--scan-pitch', action='store_true', help='lidar2 피치 -0.5..0.5 스캔 (ball-z 고정)')
    ap.add_argument('--rings', action='store_true', help='링별 히트(az, el, d, z) 실기 vs 심 출력')
    args = ap.parse_args()

    if not np.isfinite(args.ball_radius) or args.ball_radius <= 0:
        ap.error('--ball-radius must be positive and finite')

    from rk_sim import rgl, airy
    rgl.configure_logging()
    real, tfs = real_stats(args.bag, args.frames, args.ball_radius)
    print('[REAL]')
    for k, s in real.items():
        print(f'  {k}: {fmt(s)}')
    xy = np.mean([real['lidar1']['center'][:2], real['lidar2']['center'][:2]], axis=0)

    scn = sc.Scene(dict(ball_radius=args.ball_radius))
    z = args.ball_z if args.ball_z is not None else scn.p['floor_z'] + scn.p['ball_radius']
    sensors = {}
    for key, fid, sid in (('lidar1', 'airy1_link', 1), ('lidar2', 'airy2_link', 2)):
        tr, q = tfs[fid]
        T = quat_to_T(tr, q)
        if key == 'lidar2' and args.lidar2_pitch:
            T = T @ airy.pose_xyz_rpy((0, 0, 0), (0, -np.radians(args.lidar2_pitch), 0))
        sensors[key] = airy.AirySensor(airy.AiryPattern(args.pattern, key), T, sid, fid,
                                       range_noise_sd=args.range_noise, seed=sid, beam_div_deg=args.beam_div)
        print(f'  {key} chunks {len(sensors[key].chunks)} valid rays {sensors[key].valid.sum()} mount {np.round(T[:3,3],3)}')

    if args.rings:
        nf = 10
        print_rings('REAL', ring_summary_real(args.bag, nf), nf)
        scn.set_ball(np.array([xy[0], xy[1], z]))
        print_rings('SIM', ring_summary_sim(sensors, nf), nf)
    if args.scan_pitch:
        for pitch in np.arange(-0.5, 0.51, 0.1):
            T = quat_to_T(*tfs['airy2_link']) @ airy.pose_xyz_rpy((0, 0, 0), (0, -np.radians(pitch), 0))
            sensors['lidar2'].destroy()
            sensors['lidar2'] = airy.AirySensor(airy.AiryPattern(args.pattern, 'lidar2'), T, 2, 'airy2_link',
                                                range_noise_sd=args.range_noise, seed=2, beam_div_deg=args.beam_div)
            sim = sim_stats(sensors, scn, np.array([xy[0], xy[1], z]), args.frames)
            s = sim['lidar2']; e = s['ext']
            print(f"[SIM] lidar2 pitch {pitch:+.1f}: {fmt(s)}")
        return
    zs = [z]
    if args.scan_z:
        zs = np.unique(np.r_[z, np.arange(0.20, 0.42, 0.01)])
    best = None
    for z in zs:
        center = np.array([xy[0], xy[1], z])
        sim = sim_stats(sensors, scn, center, args.frames)
        err = sum(np.linalg.norm(sim[k]['center'] - real[k]['center']) for k in sim)
        err_n = sum(abs(sim[k]['n_mean'] - real[k]['n_mean']) for k in sim)
        print(f'[SIM] ball z={z:.3f} (true center {np.round(center,3)}) | center err sum {err*1e3:.1f} mm | count err {err_n:.1f}')
        for k, s in sim.items():
            print(f'  {k}: {fmt(s)}')
        if best is None or err < best[0]:
            best = (err, z, sim)
    if args.scan_z:
        print(f'\nbest z = {best[1]:.3f} (center err {best[0]*1e3:.1f} mm)')


if __name__ == '__main__':
    main()
