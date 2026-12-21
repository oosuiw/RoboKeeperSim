#!/usr/bin/env python3
"""Draw the oracle report from an optional JSON path into the same directory."""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if 'NotoSansCJK-Regular' in f:
        fm.fontManager.addfont(f)
plt.rcParams['font.family'] = 'Noto Sans CJK JP'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rk_sim.result_paths import results_root
if len(sys.argv) > 1:
    source = Path(sys.argv[1])
else:
    runs = results_root() / 'experiments/학습/oracle'
    legacy = Path(__file__).resolve().parents[1] / 'results/rl/oracle_val.json'
    source = max(runs.glob('*/oracle_val.json'), key=lambda p: p.stat().st_mtime_ns, default=legacy)
D = os.path.dirname(os.path.abspath(source))
with open(source) as f:
    o = json.load(f)
V = o['variants']
L = ['u12', 'hs', 'amateur', 'pro']
LK = {'u12': 'U12', 'hs': '고등', 'amateur': '아마추어', 'pro': '프로'}
S = [('stay0', '안 움직임', '#c8c8c8'), ('s50_b33_n4', '관측 4개 후 명령', '#9dc8f7'), ('s50_b33_n3', '관측 3개 후 명령', '#519ced'),
     ('s50_b33_n2', '관측 2개 후 명령', '#1757ac'), ('gt_first', '첫 관측 도착 때 정답 각 (상한)', '#383838')]
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
a = ax[0]
w = 0.16
for i, (k, lab, c) in enumerate(S):
    v = [o['by_level'][l][V.index(k)] for l in L]
    b = a.bar(np.arange(4) + (i - 2) * (w + 0.01), v, w, color=c, label=lab, zorder=3)
    for bb, vv in zip(b, v):
        a.text(bb.get_x() + w / 2, vv + 0.01, f'{vv:.2f}', ha='center', fontsize=7.5)
a.set_xticks(range(4))
a.set_xticklabels([f'{LK[l]}\n(비행 {o["t_flight_by_level"][l]:.2f} s, {o["n_level"][l]}슛)' for l in L])
a.set_ylim(0, 1.08)
a.set_ylabel('차단율')
a.set_title('수준별 차단율 — 잡음 σ 5 cm + 센서별 Z 바이어스 ±3.4 cm, 탐욕 정책', loc='left', fontsize=11)
a.legend(fontsize=9, frameon=False, loc='upper left', bbox_to_anchor=(0, -0.13), ncol=5)
a.grid(axis='y', color='#e6e6e6', zorder=0)
a2 = ax[1]
for n, c in zip((2, 3, 4), ('#1757ac', '#519ced', '#9dc8f7')):
    v = [o['overall'][V.index(f's{s}_b33_n{n}')] for s in (0, 25, 50)]
    a2.plot([0, 2.5, 5], v, 'o-', color=c, lw=2, label=f'관측 {n}개 후', zorder=3)
a2.axhline(o['overall'][V.index('gt_first')], color='#383838', ls='--', lw=1)
a2.text(0.1, o['overall'][V.index('gt_first')] + 0.008, '상한 (첫 관측 때 정답)', fontsize=8.5)
a2.set_xlabel('공 중심 잡음 σ [cm]')
a2.set_ylabel('전체 차단율')
a2.set_ylim(0.6, 1.02)
a2.set_title('잡음보다 커밋 시점이 크다', loc='left', fontsize=11)
a2.legend(fontsize=9, frameon=False, loc='center right')
a2.grid(color='#e6e6e6', zorder=0)
for x in ax:
    for sp in ('top', 'right'):
        x.spines[sp].set_visible(False)
fig.suptitle(f'0단계 오라클: 심 정답 공 위치 + 잡음 → 중력 탄도 피팅 → 모터 모델 ({o["n"]}슛, 첫 관측 도착 중앙 {o["first_obs_med"] * 1000:.0f} ms, 스택 지연 36 ms 포함)',
             x=0.01, ha='left', fontsize=12.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
if source.resolve().is_relative_to(Path(__file__).resolve().parents[1] / 'results'):
    from rk_sim.result_paths import new_run
    D = new_run('experiments/학습', 'oracle_plot')
fig.savefig(os.path.join(D, 'fig_oracle.png'), dpi=110)
print(os.path.abspath(os.path.join(D, 'fig_oracle.png')))
