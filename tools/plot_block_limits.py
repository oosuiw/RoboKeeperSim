#!/usr/bin/env python3
"""지금 키퍼(실제 모터 모델)가 물리적으로 막을 수 있는 한계를 골대 평면 히트맵으로 그린다. 라이다·Godot 없이 rk_sim 물리만 쓴다.

셀(y, h)마다: P1(8.5 m)에서 그 점을 노린 직선 슛의 비행시간 t_cross(속도별, 항력 포함)와, 첫 명령이 출발 뒤 t_cmd 에 정답 각으로
들어갔을 때 모터 모델이 t_cross 까지 도달하는 각을 비교해 "막히는 최대 속도"를 구한다. 기준: 키퍼 윤곽과 공 원이 겹치면 차단
(rk_sim.evaluate.Geometry.blocked, 시뮬레이터의 목표각 한계 ±82° 적용).

  python3 tools/plot_block_limits.py [--out results/block_limits.png] [--latencies 0 0.07 0.10 0.15 0.19]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rk_sim import ball as ballmod, shots as shotprof              # noqa: E402
from rk_sim.result_paths import output_path
from rk_sim.indoor400 import indoor_params                            # noqa: E402
from rk_sim.runner import DEFAULT_COND, scene_params                 # noqa: E402
from rk_sim.evaluate import Geometry                                 # noqa: E402
from rk_sim.keeper import KeeperModel, ACCEPT_DEG                    # noqa: E402

SCENE = scene_params(DEFAULT_COND)
KMH = 3.6


def t_cross_table(speeds, geo, h=1.0):
    """속도별 비행시간 (골 중앙 높이 h 표적, 항력 포함). 표적 위치에 따른 차이는 2 % 미만."""
    params = indoor_params(geo.floor_z, geo.ball_r)
    start = np.array([DEFAULT_COND['shot']['x0'], 0.0, geo.floor_z + geo.ball_r])
    target = np.array([geo.goal_x, 0.0, geo.floor_z + h])
    out = {}
    for s in speeds:
        r = ballmod.solve_shot(start, target, s, params=params, goal_x=geo.goal_x)
        out[s] = r['t_cross'] if r['ok'] else np.nan
    return out


def keeper_traj(target_deg, horizon=1.2, dt=1e-3):
    """0°·IDLE 에서 t=0 에 target 명령 → 각(t) 표. 목표각 한계를 적용한다."""
    k = KeeperModel(dt=dt, over_limit='clamp')
    k.command(target_deg, 0.0)
    k.advance_to(horizon)
    L = np.asarray(k.log)
    return L[:, 0], L[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out')
    ap.add_argument('--latencies', type=float, nargs='+', default=[0.0, 0.07, 0.10, 0.15, 0.19])
    ap.add_argument('--ny', type=int, default=58)
    ap.add_argument('--nh', type=int, default=37)
    ap.add_argument('--ball-radius', type=float, default=SCENE['ball_radius'],
                    help='공 반지름 (m, 기본값 %(default)s)')
    a = ap.parse_args()
    a.out = str(output_path(a.out, 'block_limits', 'limits.png', group='experiments/기구'))
    if not np.isfinite(a.ball_radius) or a.ball_radius <= 0:
        ap.error('--ball-radius must be positive and finite')

    geo = Geometry(dict(SCENE, ball_radius=a.ball_radius))
    speeds = np.arange(8.0, 45.01, 0.5)
    tc = t_cross_table(speeds, geo)
    ys = np.linspace(-SCENE['goal_width'] / 2 + geo.ball_r, SCENE['goal_width'] / 2 - geo.ball_r, a.ny)
    hs = np.linspace(geo.ball_r, SCENE['goal_height'] - geo.ball_r, a.nh)

    # 목표각별 모터 궤적 (0.25° 간격) — 속도와 무관하므로 한 번만
    angs = np.arange(-90.0, 90.01, 0.25)
    trajs = {}
    for ang in angs:
        t, th = keeper_traj(ang)
        trajs[round(float(ang), 2)] = (t, th)

    def angle_at(target, dt_after_cmd):
        t, th = trajs[round(float(np.round(target / 0.25) * 0.25), 2)]
        if dt_after_cmd <= 0:
            return 0.0
        i = min(int(dt_after_cmd / 1e-3), len(th) - 1)
        return float(th[i])

    maps = []
    for lat in a.latencies:
        M = np.full((len(hs), len(ys)), np.nan)
        for j, h in enumerate(hs):
            z = geo.floor_z + h
            for i, y in enumerate(ys):
                gt = geo.screen_angle(y, z)
                target = float(np.clip(gt, -89.9, 89.9))
                best = 0.0
                for s in speeds:
                    t_c = tc[s]
                    if not np.isfinite(t_c):
                        continue
                    ang = angle_at(target, t_c - lat)
                    ok, _ = geo.blocked(y, z, ang)
                    if ok:
                        best = s
                    else:
                        break                              # 더 빠르면 더 못 막는다
                M[j, i] = best
        maps.append(M)

    # ---- 그림
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import BoundaryNorm, ListedColormap
    fp = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'godot', 'fonts', 'Pretendard-Medium.otf')
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=fp).get_name()
    plt.rcParams['axes.unicode_minus'] = False

    lv = {k: v['speed'][0] for k, v in shotprof.LEVELS.items() if 'speed' in v and k != 'custom'}
    bounds = [0, 40, 54, 70, 83, 90, 101, 115, 130, 162]           # km/h: 초등 54 · 고등 83 · 아마 86 · 프로 101
    cmap = ListedColormap(['#5b0f0f', '#a1281f', '#d9542b', '#f08a3c', '#f6c04d', '#cfd96a', '#8ccf6d', '#4fb37a', '#2a8f7a'])
    norm = BoundaryNorm(bounds, cmap.N)
    n = len(maps)
    cols = 3
    rows = int(np.ceil((n + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 5.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    ext = [ys[0] - (ys[1] - ys[0]) / 2, ys[-1] + (ys[1] - ys[0]) / 2, hs[0] - (hs[1] - hs[0]) / 2, hs[-1] + (hs[1] - hs[0]) / 2]
    pz = geo.pivot_z - geo.floor_z
    gw, gh = SCENE['goal_width'] / 2, SCENE['goal_height']
    for ax, lat, M in zip(axes, a.latencies, maps):
        im = ax.imshow(M * KMH, origin='lower', extent=ext, cmap=cmap, norm=norm, aspect='equal', interpolation='nearest')
        ax.plot([-gw, -gw, gw, gw], [0, gh, gh, 0], color='white', lw=2.2)
        for k in range(-5, 6):
            th = np.radians(15 * k)
            ax.plot([0, 3.0 * np.sin(th)], [pz, pz + 3.0 * np.cos(th)], color='white', lw=0.6, alpha=0.7)
        for zn in range(1, 13):
            mid = np.radians(90 - 15 * (zn - 0.5))
            r = 1.25 if abs(np.degrees(mid)) < 50 else 1.0
            yy, zz = r * np.sin(mid), pz + r * np.cos(mid)
            if abs(yy) < gw and 0 < zz < gh:
                ax.text(yy, zz, str(zn), color='white', ha='center', va='center', fontsize=9, alpha=0.9)
        ax.add_patch(plt.Rectangle((-geo.half_w, 0), 2 * geo.half_w, pz + geo.above, fill=False, ec='#9ad0ff', lw=1.0, ls='--'))
        for sgn in (-1, 1):
            th = np.radians(sgn * ACCEPT_DEG)
            ax.plot([0, 3.0 * np.sin(th)], [pz, pz + 3.0 * np.cos(th)], color='#ff5c5c', lw=1.3, ls=':')
        title = '킥 전 예측 (출발 즉시 명령)' if lat == 0 else f'첫 명령 {lat:.2f} s'
        if abs(lat - 0.19) < 1e-6:
            title += '  (현 실제 스택)'
        elif abs(lat - 0.07) < 1e-6:
            title += '  (센서 발행 지연 하한)'
        ax.set_title(title, fontsize=11, color='white')
        ax.set_xlabel('y (m)   슈터가 보는 왼쪽이 +', color='#ddd')
        ax.set_ylabel('바닥 위 높이 h (m)', color='#ddd')
        ax.set_xlim(-gw - 0.05, gw + 0.05); ax.set_ylim(-0.02, gh + 0.05)
        ax.tick_params(colors='#ccc'); ax.set_facecolor('#111318')
        for sp in ax.spines.values():
            sp.set_edgecolor('#444')

    # 구역별 요약: 골문 안 셀 중 그 구역에 속한 셀의 최솟값(가장 못 막는 지점)과 중앙값
    Z = np.array([[geo.zone_of(geo.screen_angle(y, geo.floor_z + h)) for y in ys] for h in hs])
    summ = {}
    for lat, M in zip(a.latencies, maps):
        summ[lat] = [(np.nanmin(M[Z == zn]) * KMH if np.any(Z == zn) else np.nan, np.nanmedian(M[Z == zn]) * KMH if np.any(Z == zn) else np.nan) for zn in range(1, 13)]
    axs = axes[n]
    zones = np.arange(1, 13)
    palette = ['#2a8f7a', '#4fb37a', '#cfd96a', '#f08a3c', '#d9542b', '#a1281f']
    for i, lat in enumerate(a.latencies):
        med = [v[1] for v in summ[lat]]; mn = [v[0] for v in summ[lat]]
        lab = '킥 전 예측 (출발 즉시)' if lat == 0 else f'첫 명령 {lat:.2f} s'
        axs.plot(zones, med, '-o', color=palette[i % len(palette)], lw=2, ms=4, label=lab)
        axs.plot(zones, mn, ':', color=palette[i % len(palette)], lw=1.2)
    for v, name in ((54, '초등'), (83, '고등'), (86, '아마'), (101, '프로')):
        axs.axhline(v, color='#888', lw=0.7, ls='--'); axs.text(12.4, v, f'{name} 평균', fontsize=8, color='#bbb', va='center')
    axs.set_xticks(zones); axs.set_xlim(0.5, 13.5); axs.set_ylim(0, 165)
    axs.set_xlabel('구역 (1 = 슈터 오른쪽 구석 … 12 = 왼쪽 구석)', color='#ddd'); axs.set_ylabel('막을 수 있는 최대 속도 (km/h)', color='#ddd')
    axs.set_title('구역별 한계 (실선 중앙값, 점선 구역 안 최악 지점)', fontsize=11, color='white')
    axs.legend(fontsize=8, title='실선 구역 중앙값 · 점선 구역 안 최악 지점', title_fontsize=8, loc='lower center', facecolor='#222', edgecolor='#444', labelcolor='white')
    axs.tick_params(colors='#ccc'); axs.set_facecolor('#111318'); axs.grid(alpha=0.15)
    for sp in axs.spines.values():
        sp.set_edgecolor('#444')
    for ax in axes[n + 1:]:
        ax.axis('off')
    cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.018, pad=0.02, ticks=bounds)
    cb.set_label('막을 수 있는 최대 공 속도 (km/h, 162 = 상한)   초등 54 · 고등 83 · 프로 101', color='#ddd')
    cb.ax.tick_params(colors='#ccc')
    fig.suptitle(f'로봇 키퍼 물리 차단 한계   P1 8.5 m 직선 슛 · 정답 각 명령 · 모터 모델(±{ACCEPT_DEG:g}° 클램프, 데드타임 16 ms, 620°/s, 9000°/s²)\n'
                 f'흰 선 12 구역 · 파선 정지 시 몸통({SCENE["body_width"]:.2f} × {SCENE["body_length"]:.2f} m) · 붉은 점선 아래 = 정답 각 {ACCEPT_DEG:g}° 초과 · 진한 적색 = 지연 0 이어도 못 막음',
                 fontsize=11, color='white', y=0.995)
    fig.subplots_adjust(top=0.90, hspace=0.32, wspace=0.22)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fig.savefig(a.out, dpi=130, bbox_inches='tight', facecolor='#111318')
    print('saved', a.out)

    # ---- 그림 2: 속도별 · 지연별 "막힘 / 뚫림 / FAULT" 지도
    sp_levels = [(15.0, '초등 평균 54 km/h'), (23.0, '고등 평균 83 km/h'), (28.0, '프로 평균 101 km/h'), (36.0, '130 km/h')]
    lat_sel = [l for l in a.latencies if l in (0.07, 0.10, 0.19)] or a.latencies[:3]
    GT = np.array([[geo.screen_angle(y, geo.floor_z + h) for y in ys] for h in hs])
    fig2, ax2 = plt.subplots(len(lat_sel), len(sp_levels), figsize=(4.9 * len(sp_levels), 4.3 * len(lat_sel)))
    ax2 = np.atleast_2d(ax2)
    cmap3 = ListedColormap(['#2a8f7a', '#c0392b', '#5a1010'])
    for r, lat in enumerate(lat_sel):
        M = maps[a.latencies.index(lat)]
        for c, (v, name) in enumerate(sp_levels):
            S = np.where(M >= v - 1e-9, 0, 1).astype(float)
            S[np.abs(GT) > ACCEPT_DEG] = 2
            ax = ax2[r, c]
            ax.imshow(S, origin='lower', extent=ext, cmap=cmap3, vmin=-0.5, vmax=2.5, aspect='equal', interpolation='nearest')
            ax.plot([-gw, -gw, gw, gw], [0, gh, gh, 0], color='white', lw=2)
            for k in range(-5, 6):
                th = np.radians(15 * k)
                ax.plot([0, 3.0 * np.sin(th)], [pz, pz + 3.0 * np.cos(th)], color='white', lw=0.5, alpha=0.6)
            for zn in range(1, 13):
                mid = np.radians(90 - 15 * (zn - 0.5)); rr = 1.25 if abs(np.degrees(mid)) < 50 else 1.0
                yy, zz = rr * np.sin(mid), pz + rr * np.cos(mid)
                if abs(yy) < gw and 0 < zz < gh:
                    ax.text(yy, zz, str(zn), color='white', ha='center', va='center', fontsize=8, alpha=0.9)
            ax.add_patch(plt.Rectangle((-geo.half_w, 0), 2 * geo.half_w, pz + geo.above, fill=False, ec='#9ad0ff', lw=0.9, ls='--'))
            frac = float(np.mean(S == 0)) * 100
            lt = '첫 명령 0.07 s (센서 하한)' if abs(lat - 0.07) < 1e-6 else ('첫 명령 0.19 s (현 스택)' if abs(lat - 0.19) < 1e-6 else f'첫 명령 {lat:.2f} s')
            ax.set_title(f'{name} · {lt}\n골문 면적의 {frac:.0f} % 차단', fontsize=10, color='white')
            ax.set_xlim(-gw - 0.05, gw + 0.05); ax.set_ylim(-0.02, gh + 0.05)
            ax.tick_params(colors='#ccc', labelsize=8); ax.set_facecolor('#111318')
            for spn in ax.spines.values():
                spn.set_edgecolor('#444')
            if r == len(lat_sel) - 1:
                ax.set_xlabel('y (m)', color='#ddd')
            if c == 0:
                ax.set_ylabel('높이 h (m)', color='#ddd')
    from matplotlib.patches import Patch
    fig2.legend(handles=[Patch(color='#2a8f7a', label='막힘 (정답 각 명령, 모터 모델 도달)'), Patch(color='#c0392b', label='뚫림 (시간 또는 회전각 부족)'),
                         Patch(color='#5a1010', label=f'정답 각 {ACCEPT_DEG:g}° 초과 → FAULT 정책 적용 시')],
                loc='lower center', ncol=3, fontsize=9, facecolor='#222', edgecolor='#444', labelcolor='white', bbox_to_anchor=(0.5, 0.0))
    fig2.suptitle('속도별 차단 지도   P1 8.5 m 직선 슛, 정답 각 명령, 실제 모터 모델', fontsize=12, color='white', y=0.995)
    fig2.subplots_adjust(top=0.92, bottom=0.08, hspace=0.35, wspace=0.15)
    out2 = os.path.splitext(a.out)[0] + '_by_speed.png'
    fig2.savefig(out2, dpi=120, bbox_inches='tight', facecolor='#111318')
    print('saved', out2)

    print('\n구역별 막을 수 있는 최대 속도 (km/h) — 골문 안 셀의 [최악 지점 / 중앙값]')
    print('구역  ' + '  '.join(f'{("킥전" if lat == 0 else f"{lat:.2f}s"):>11}' for lat in a.latencies))
    for zn in range(1, 13):
        print(f'{zn:>3}   ' + '  '.join(f'{summ[lat][zn-1][0]:>4.0f} / {summ[lat][zn-1][1]:>4.0f}' for lat in a.latencies))


if __name__ == '__main__':
    main()
