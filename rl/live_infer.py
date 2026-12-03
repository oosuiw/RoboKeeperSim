#!/usr/bin/env python3
"""학습한 가중치로 RoboKeeperSim 을 닫힌 고리로 돌리며 추론 과정을 실시간 시각화 (ROS 없음).

프레임마다:  레인지 크롭 (48×448) → 인지 U-Net (GPU) → 공 검출 → 최근 8 검출 → TrackNet (통과점·σ)
            → PPO 관측 13개 → 명령(할지, 각도) → 심 키퍼에 바로 명령 (결정 시점 = t_emit + 36 ms, 학습과 같다).
재생 평가(rl/decide.py)와 달리 키퍼가 실제로 움직이고 그 몸이 다음 프레임 점군에 보인다.

화면: 두 라이다 크롭(거리 색 + 인지 확률 + 검출) · 위/옆에서 본 궤적 · 골 정면(예측 2σ 타원, 키퍼 몸) · 각도 타임라인 · 단계별 지연.
키: q 끝, space 일시정지.

  python3 rl/live_infer.py                       # 창 + 실시간 속도
  python3 rl/live_infer.py --headless --n 20 --save results/rl/live/run.mp4
  python3 rl/live_infer.py --policy greedy       # 비교용 정책 (ppo | greedy | classic)

ROS 모드 (--source ros): AppImage(ROS 모드)나 실환경 토픽에 붙는다. source /opt/ros/humble/setup.bash 뒤에.
  입력  /lidar1/points, /lidar2/points (rslidar 조직화 점군, 결손 행은 방위각으로 맞춤, 점별 timestamp 로 검출 시각)
  출력  /robokeeper/infer/target_angle_deg  Float64 모터각 (= −화면각, 실기 규약)
  키퍼  피드백 20 Hz + 우리 명령을 넣은 모터 모델로 결정 시점 각·각속도 추정
  --profile sim  : 피드백 /ground_truth/keeper_angle, /sim/events 로 정답·차단 표시
  --profile real : 피드백 /robokeeper/control/current_angle (×−1). --no-publish 로 명령 없이 관찰만.
  추론·발행은 이 프로세스, 그림은 별도 프로세스 (GIL 을 나누면 수신→발행 p95 가 25 → 8 ms).
  공이 골라인에 닿거나 튕겨 나오면 그 슛의 명령을 잠근다 (학습엔 통과 뒤 결정이 없어서 키퍼가 휘저었음).
"""
import argparse
import collections
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rk_sim.runner import DEFAULT_COND, ShotSequencer, make_engine, merge_cond  # noqa: E402
from rl.common import SENSORS, frame_points  # noqa: E402
from rl.decide import LIMIT, Actor, ang_stats  # noqa: E402
from rl.oracle import GEO, fit_cross  # noqa: E402
from rl.perc import CI, GEOMETRY_ID, Net, load_checkpoint  # noqa: E402
from rl.track import K, NF, STACK, TrackNet  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, 'results', 'rl', 'models')
PRE, POST = 0.6, 0.1
STAGES = ('전처리', '인지망', '검출 해석', 'TrackNet', 'PPO', '합계')


# ---------------------------------------------------------------- 추론기
def live_points(dist_mm, sensor, surface_xyz=None):
    if surface_xyz is None:
        return frame_points(dist_mm, sensor, CI)
    c = CI[SENSORS[sensor]]
    valid = (dist_mm > 0) & np.isfinite(surface_xyz).all(axis=-1)
    points = surface_xyz @ c['T'][:3, :3].astype(np.float32).T + c['T'][:3, 3].astype(np.float32)
    points[~valid] = 0.
    return points, valid


def surface_ranges_mm(xyz, sensor):
    """SDK range is measured from the optical origin, not the sensor frame origin."""
    origin = CI[SENSORS[sensor]]['origins']
    distance = np.linalg.norm(xyz - origin, axis=-1)
    return np.where(np.isfinite(distance), np.rint(distance / .005) * 5, 0).astype(np.uint32)


class Perception:
    """공통 SDK 좌표 복원 → GPU Net·decode. ROS 입력은 수신한 표면 XYZ를 보존한다."""

    def __init__(self, ckpt, bg_npz, dev, half=False):
        self.dev, self.half = dev, half
        self.net = Net().to(dev).eval()
        load_checkpoint(self.net, ckpt, dev)
        if half:
            self.net.half()
        with np.load(bg_npz) as z:
            if 'geometry_id' not in z or str(z['geometry_id']) != GEOMETRY_ID:
                raise ValueError('Live background beam geometry mismatch; use a matching SDK model and background')
            self.bg = {i: torch.from_numpy(z[f'bg{i}'].astype(np.float32)).to(dev) for i in range(2)}
        self.block_t = {i: CI[k]['block_t'] for i, k in enumerate(SENSORS)}
        self.cols = torch.arange(448, device=dev, dtype=torch.float32)[None, :]
        torch.backends.cudnn.benchmark = True

    @torch.inference_mode()
    def __call__(self, dist_mm, s, tm, ts_rel=None, surface_xyz=None):
        """ts_rel (48,448) float32 이 있으면 공 셀 가중 평균 시각(상대)도 낸다 (ROS 모드: 점별 timestamp)."""
        t0 = time.perf_counter()
        d = torch.from_numpy(dist_mm.astype(np.int32)).to(self.dev, non_blocking=True)
        r = d.float() / 1000.0
        points, valid = live_points(dist_mm, s, surface_xyz)
        P = torch.from_numpy(points).to(self.dev, non_blocking=True)
        m = torch.from_numpy(valid).to(self.dev, non_blocking=True)
        b = self.bg[s]
        res = torch.where(m & (b > 0), (b - r).clamp(-1.0, 3.0), torch.where(m, 3.0, 0.0))
        x = torch.stack([P[..., 0] / 10.0, P[..., 1] / 5.0, P[..., 2] / 2.0, m.float(), res, torch.full_like(r, float(s))])[None]
        if self.half:
            x = x.half()
        sync(self.dev)
        t1 = time.perf_counter()
        out = self.net(x).float()
        sync(self.dev)
        t2 = time.perf_counter()
        p = torch.sigmoid(out[0, 0])
        msk = p > 0.5
        w = p * msk
        sw = w.sum().clamp(min=1e-9)
        C = P.permute(2, 0, 1) + out[0, 1:]
        c = (C * w).sum((1, 2)) / sw
        col = (self.cols * w).sum() / sw
        tw = (torch.from_numpy(ts_rel).to(self.dev) * w).sum()[None] / sw if ts_rel is not None else torch.full((1,), float('nan'), device=self.dev)
        v = torch.cat([p.max()[None], msk.sum()[None].float(), c, col[None], tw]).cpu().numpy().astype(np.float64)
        t3 = time.perf_counter()
        tm['전처리'], tm['인지망'], tm['검출 해석'] = t1 - t0, t2 - t1, t3 - t2
        if v[1] == 0:
            v[2:] = np.nan
        return v, p                                                   # [conf, n, cx, cy, cz, col, t_rel], 확률 맵 (GPU)


def sync(dev):
    if dev == 'cuda':
        torch.cuda.synchronize()


class Brain:
    """슛 하나 동안의 검출 → TrackNet → PPO 관측·명령 (rl/track.build, rl/decide.observe 와 같은 규칙)."""

    def __init__(self, track_pt, ppo_pt, policy, window=False):
        self.track = TrackNet()
        self.track.load_state_dict(torch.load(track_pt, map_location='cpu'))
        self.track.eval()
        self.actor = Actor()
        self.actor.load_state_dict(torch.load(ppo_pt, map_location='cpu'))
        self.actor.eval()
        self.policy = policy
        self.window = window      # 슛 경계를 모르는 연속 입력(ROS·실환경): 학습 때처럼 '킥 0.6 s 전부터' 창을 흉내
        torch.set_num_threads(1)
        self.reset()

    def reset(self):
        self.dets = []            # [t_emit, sensor, conf, n, cx, cy, cz, t_det]
        self.p1 = None
        self.last, self.has, self.t_fl = 0.0, 0.0, np.nan
        self.passed = False       # 공이 골라인을 지났거나 튕겨 나옴 → 이번 슛 명령 잠금 (학습엔 통과 뒤 결정이 없음)
        self.xmin = np.inf

    def add(self, t_emit, s, v, block_t, t_start):
        conf, n, cx, cy, cz, col = v[:6]
        t_det = t_start + np.interp(col, np.arange(448), block_t) if np.isfinite(col) else np.nan
        self.dets.append([t_emit, s, conf, n, cx, cy, cz, t_det])
        return t_det

    def add_det(self, t_emit, s, v, t_det):
        self.dets.append([t_emit, s, v[0], v[1], v[2], v[3], v[4], t_det])
        if len(self.dets) > 200:
            self.dets = self.dets[-200:]

    def maybe_reset(self, t_now, gap=0.5, after_flight=1.5):
        """연속 입력용 에피소드 경계: 공 검출이 gap 넘게 끊기거나, 비행 시작 뒤 after_flight 가 지나면 새 슛."""
        ok = [d for d in self.dets if d[3] >= 1 and d[2] > 0.5]
        if (not ok or t_now - ok[-1][0] > gap) and (self.has or not np.isnan(self.t_fl) or self.p1 is not None):
            self.reset()
            return True
        if not np.isnan(self.t_fl) and t_now - self.t_fl > after_flight:
            keep = [d for d in self.dets if d[0] > t_now - 0.3]
            self.reset()
            self.dets = keep
            return True
        return False

    @torch.inference_mode()
    def decide(self, t_emit, kangle, krate, tm):
        """t_emit 까지 도착한 검출로 결정. 반환 dict (예측·고전·명령)."""
        t0 = time.perf_counter()
        t_now = t_emit + STACK
        D = np.array(self.dets) if self.dets else np.zeros((0, 8))
        D = D[np.argsort(D[:, 0], kind='stable')]
        av = D[(D[:, 0] <= t_emit + 1e-9) & (D[:, 3] >= 1) & (D[:, 2] > 0.5) & np.isfinite(D[:, 7])]
        if self.window:                      # 비행 전: 최근 0.6 s, 비행 판정 뒤: 판정 0.75 s 전부터 (≈ 킥 0.6 s 전)
            w0 = t_now - PRE if np.isnan(self.t_fl) else self.t_fl - PRE - 0.15
            av = av[av[:, 0] >= w0]
            if np.isnan(self.t_fl):
                self.p1 = np.median(av[:3, 4:7], 0) if len(av) >= 3 else None
        feat = np.zeros((K, NF), np.float32)
        last = av[-K:]
        if len(last):
            feat[-len(last):] = np.c_[last[:, 7] - t_now, last[:, 4], last[:, 5], last[:, 6], last[:, 1], last[:, 3] / 50.0, last[:, 2]]
        o = self.track(torch.from_numpy(feat)[None])[0].numpy().copy()
        o[0] = 1 / (1 + np.exp(-o[0]))
        o[4:7] = np.exp(np.clip(o[4:7], -6, 3))
        # 고전 탄도 피팅
        if self.p1 is None and len(av) >= 3:
            self.p1 = np.median(av[:3, 4:7], 0)
        cl = (np.nan, np.nan, np.nan, 0.0)
        if self.p1 is not None and len(av):
            mv = av[av[:, 4] < self.p1[0] - 0.25]
            if len(mv) >= 2 and mv[-1, 0] == av[-1, 0]:
                r = fit_cross(mv[-5:, 7] - mv[-1, 7], mv[-5:, 4:7])
                if r is not None:
                    cl = (r[0], r[1], r[2] + mv[-1, 7] - t_now, float(len(mv)))
        t1 = time.perf_counter()
        ang, sa = ang_stats(o)
        clf = np.isfinite(cl[0])
        cla = np.degrees(np.arctan2(cl[0], cl[1] - GEO.pivot_z)) if clf else 0.0
        if o[0] > 0.5 and np.isnan(self.t_fl):
            self.t_fl = t_now
        if not np.isnan(self.t_fl) and len(av):
            fresh = av[av[:, 0] >= self.t_fl - 0.2]
            if len(fresh):
                self.xmin = min(self.xmin, float(fresh[:, 4].min()))
                xl = float(av[-1, 4])
                if xl < 0.4 or xl > self.xmin + 0.3:           # 골라인 근처 도달, 또는 0.3 m 넘게 되돌아옴(튕김)
                    self.passed = True
        tsf = 0.0 if np.isnan(self.t_fl) else t_now - self.t_fl
        obs = np.array([o[0], ang / LIMIT, min(sa, 60) / 30, np.clip(o[3], -0.5, 2), min(o[6], 1), kangle / LIMIT, krate / 600,
                        self.last / LIMIT, self.has, min(len(av), 30) / 10, cla / LIMIT, float(clf), min(tsf, 1.0)], np.float32)
        lg, mu, _ = self.actor(torch.from_numpy(obs)[None])
        lg, a_ppo = float(lg[0]), float(LIMIT * np.tanh(float(mu[0])))
        if self.policy == 'ppo':
            commit, a = lg > 0, a_ppo
        elif self.policy == 'greedy':
            commit, a = o[0] > 0.5, float(np.clip(ang, -LIMIT, LIMIT))
        else:
            commit, a = bool(clf and cl[3] >= 3), float(np.clip(cla, -LIMIT, LIMIT))
        if self.passed:
            commit = False
        if commit:
            self.last, self.has = a, 1.0
        t2 = time.perf_counter()
        tm['TrackNet'], tm['PPO'] = t1 - t0, t2 - t1
        return dict(t_now=t_now, pred=o, ang=float(ang), sa=float(sa), cl=cl, cla=float(cla), logit=lg, commit=bool(commit), passed=self.passed,
                    cmd=float(a), n_av=len(av), obs=obs)


# ---------------------------------------------------------------- 그림
FONT = os.path.expanduser('~/.local/share/fonts/Pretendard/Pretendard-Regular.otf')
FONT_B = os.path.expanduser('~/.local/share/fonts/Pretendard/Pretendard-SemiBold.otf')
BG = (24, 26, 30)
PANEL = (34, 37, 43)
GRID = (58, 62, 70)
TXT = (225, 228, 234)
MUTED = (150, 156, 168)
C_S = [(64, 160, 255), (255, 150, 60)]      # 센서 1, 2 (RGB)
C_TRUTH = (90, 210, 120)
C_PRED = (235, 90, 200)
C_CLASSIC = (250, 220, 80)
C_KEEPER = (200, 205, 215)
C_CMD = (255, 150, 60)


def bgr(c):
    return (c[2], c[1], c[0])


class Viewer:
    W, H = 1600, 940

    def __init__(self, geo, scene_p):
        self.geo = geo
        self.sp = scene_p
        fnt = FONT if os.path.exists(FONT) else None
        self.f = {sz: (ImageFont.truetype(fnt, sz) if fnt else ImageFont.load_default()) for sz in (13, 15, 18)}
        self.fb = ImageFont.truetype(FONT_B, 20) if os.path.exists(FONT_B) else self.f[18]
        self.rimg = {0: np.zeros((144, 896, 3), np.uint8), 1: np.zeros((144, 896, 3), np.uint8)}
        self.rinfo = {0: '', 1: ''}

    def range_image(self, s, dist_mm, prob, ent, v):
        r = dist_mm.astype(np.float32) / 1000.0
        g = (np.clip(r / 12.0, 0, 1) * 255).astype(np.uint8)
        col = cv2.applyColorMap(255 - g, cv2.COLORMAP_BONE)
        col[dist_mm == 0] = (20, 20, 20)
        p = prob if isinstance(prob, np.ndarray) else prob.float().cpu().numpy()
        a = np.clip((p - 0.1) / 0.9, 0, 1)[..., None]
        col = (col * (1 - a) + np.array(bgr(C_PRED))[None, None] * a).astype(np.uint8)
        img = cv2.resize(col, (896, 144), interpolation=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(ent == 6)
        for y, x in zip(ys, xs):
            cv2.rectangle(img, (x * 2, y * 3), (x * 2 + 1, y * 3 + 2), bgr(C_TRUTH), 1)
        if v[1] > 0 and np.isfinite(v[5]):
            cx = int(v[5] * 2)
            cv2.line(img, (cx, 0), (cx, 143), bgr(C_PRED), 1)
            cv2.circle(img, (cx, int(np.mean(np.nonzero(p > 0.5)[0])) * 3 + 1), 9, bgr(C_PRED), 2)
        self.rimg[s] = img
        self.rinfo[s] = (f'conf {v[0]:.2f} · 셀 {int(v[1])} · ' + (f'({v[2]:.2f}, {v[3]:+.2f}, {v[4]:+.2f}) m' if v[1] > 0 else '공 없음')
                         + f' · 정답 공 셀 {len(ys)}')

    def render(self, st):
        img = np.full((self.H, self.W, 3), bgr(BG), np.uint8)
        T = []                                          # (xy, text, rgb, size)
        for s in (0, 1):
            y0 = 34 + s * 186
            img[y0:y0 + 144, 12:12 + 896] = self.rimg[s]
            T.append(((12, y0 - 22), f'{SENSORS[s]} 크롭 48×448 (위 44° → 아래 0.6°, 좌 +89° → 우 −89°)', C_S[s], 15))
            T.append(((12, y0 + 147), self.rinfo[s], MUTED, 13))
        self.side_panel(img, T, st)
        self.track_panel(img, T, st, (12, 400, 520, 528))
        self.goal_panel(img, T, st, (544, 400, 512, 528))
        self.timeline_panel(img, T, st, (1068, 400, 520, 528))
        pil = Image.fromarray(img[..., ::-1])
        dr = ImageDraw.Draw(pil)
        for xy, t, c, sz in T:
            dr.text(xy, t, fill=c, font=self.fb if sz == 20 else self.f[sz])
        return np.asarray(pil)[..., ::-1].copy()

    def side_panel(self, img, T, st):
        x0, y0 = 924, 14
        cv2.rectangle(img, (x0, y0), (1588, 388), bgr(PANEL), -1)
        sh = st['shot']
        T.append(((x0 + 14, y0 + 10), (f'슛 #{sh["id"]}  {sh["label"]}  {sh["level"]}  {sh["speed"]:.1f} m/s' if sh.get('speed') is not None
                                        else f'{st.get("source_name", "")}  에피소드 #{sh["id"]}') + f'   정책 {st["policy"]}', TXT, 20))
        T.append(((x0 + 14, y0 + 40), f'시각 {st["t_rel"]:+.3f} s (킥 기준)   단계 {st["phase"]}   실시간 배율 {st["rtf"]:.2f}×', MUTED, 15))
        d = st.get('dec')
        if d is not None:
            p = d['pred']
            T.append(((x0 + 14, y0 + 66), f'비행 확률 {p[0]:.2f}   예측 통과 y {p[1]:+.2f} z {p[2] - self.geo.floor_z:.2f} m '
                      f'(σ {p[4] * 100:.0f}/{p[5] * 100:.0f} cm)   남은 {p[3] * 1000:.0f} ms', C_PRED, 15))
            T.append(((x0 + 14, y0 + 88), f'예측 각 {d["ang"]:+.1f}° ± {d["sa"]:.1f}°   고전 ' +
                      (f'{d["cla"]:+.1f}° (n {int(d["cl"][3])})' if np.isfinite(d['cl'][0]) else '없음') +
                      f'   PPO logit {d["logit"]:+.2f} → ' + ('통과·튕김: 명령 잠금' if d.get('passed') else f'명령 {d["cmd"]:+.1f}°' if d['commit'] else '대기'), TXT, 15))
        T.append(((x0 + 14, y0 + 116), '단계별 지연 [ms]      지금      중앙      p95      최대', MUTED, 15))
        for i, k in enumerate(STAGES):
            h = st['lat'][k]
            arr = np.array(h) * 1000 if len(h) else np.zeros(1)
            cur = arr[-1]
            T.append(((x0 + 14, y0 + 138 + i * 20), f'{k:8s}', TXT, 15))
            T.append(((x0 + 140, y0 + 138 + i * 20), f'{cur:7.2f}   {np.median(arr):7.2f}   {np.percentile(arr, 95):7.2f}   {arr.max():7.2f}',
                      TXT if k != '합계' else C_PRED, 15))
        T.append(((x0 + 14, y0 + 264), (f'헤더→발행 {st["age_ms"]:.0f} ms   ' if 'age_ms' in st else f'심(레이캐스트) {np.median(st["lat_sim"]) * 1000 if st["lat_sim"] else 0:.1f} ms/프레임   ') +
                  f'그리기 {np.median(st["lat_draw"]) * 1000 if st["lat_draw"] else 0:.1f} ms   추론 예산 36 ms 안 {st["in_budget"]:.1%}', MUTED, 13))
        n, b = st['n_done'], st['n_block']
        T.append(((x0 + 14, y0 + 292), f'닫힌 고리 차단 {b}/{n}' + (f' = {b / n:.1%}' if n else ''), TXT, 20))
        last = st['results'][-12:]
        for i, r in enumerate(last):
            c = C_TRUTH if r['blocked'] else (240, 90, 90)
            x = x0 + 14 + i * 52
            cv2.rectangle(img, (x, y0 + 326), (x + 44, y0 + 362), bgr(c), -1 if r['blocked'] else 2)
            T.append(((x + 4, y0 + 333), f'#{r["id"]}', BG if r['blocked'] else c, 15))

    def track_panel(self, img, T, st, box):
        x0, y0, w, h = box
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), bgr(PANEL), -1)
        hh = (h - 26 - 40 - 22) // 2
        views = [('위에서 (x–y)', 1, (-3.0, 3.0)), ('옆에서 (x–z)', 2, (self.geo.floor_z - 0.1, 2.2))]
        for vi, (name, ax, (lo, hi)) in enumerate(views):
            py0 = y0 + 26 + vi * (hh + 62)
            T.append(((x0 + 10, py0 - 22), name + ' [m] — 회색 정답 궤적, 점 검출(파랑 lidar1·주황 lidar2), ◆ TrackNet, ■ 고전', MUTED, 13))

            def P(x, v):
                return (int(x0 + 10 + (12.5 - x) / 13.0 * (w - 20)), int(py0 + hh - (v - lo) / (hi - lo) * hh))
            cv2.rectangle(img, P(12.5, hi), P(-0.5, lo), bgr(GRID), 1)
            gx = self.geo.goal_x
            if ax == 1:
                cv2.line(img, P(gx, -1.45), P(gx, 1.45), bgr(TXT), 2)
            else:
                cv2.line(img, P(gx, self.geo.floor_z), P(gx, self.geo.floor_z + 1.95), bgr(TXT), 2)
                cv2.line(img, P(12.5, self.geo.floor_z), P(-0.5, self.geo.floor_z), bgr(GRID), 1)
            for xm in range(0, 13, 2):
                cv2.line(img, P(xm, lo), (P(xm, lo)[0], P(xm, lo)[1] - 4), bgr(MUTED), 1)
                T.append(((P(xm, lo)[0] - 4, P(xm, lo)[1] + 1), f'{xm}', MUTED, 13))
            tr = st['truth']
            if len(tr) > 1:
                pts = np.array([P(p[0], p[ax]) for p in tr], np.int32)
                cv2.polylines(img, [pts], False, bgr((120, 124, 132)), 1)
            for dd in st['dets']:
                if dd[3] >= 1 and dd[2] > 0.5:
                    cv2.circle(img, P(dd[4], dd[4 + ax]), 3, bgr(C_S[int(dd[1])]), -1)
            d = st.get('dec')
            if d is not None and d['pred'][0] > 0.5:
                p = d['pred']
                c = P(gx, p[ax])
                cv2.drawMarker(img, c, bgr(C_PRED), cv2.MARKER_DIAMOND, 12, 2)
                sg = p[3 + ax]
                cv2.line(img, P(gx, p[ax] - 2 * sg), P(gx, p[ax] + 2 * sg), bgr(C_PRED), 1)
            if d is not None and np.isfinite(d['cl'][0]):
                cv2.drawMarker(img, P(gx, d['cl'][ax - 1]), bgr(C_CLASSIC), cv2.MARKER_SQUARE, 9, 2)

    def goal_panel(self, img, T, st, box):
        x0, y0, w, h = box
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), bgr(PANEL), -1)
        T.append(((x0 + 10, y0 + 4), '골 정면 (차는 쪽에서) — ◯ 정답, 타원 TrackNet 2σ, ■ 고전, 흰 키퍼, 주황 명령', MUTED, 13))
        fz = self.geo.floor_z
        sc = (w - 40) / 3.6

        def P(y, z):
            return (int(x0 + w / 2 - y * sc), int(y0 + h - 30 - (z - fz) * sc))
        gw, gh = float(self.sp.get('goal_width', 2.9)), float(self.sp.get('goal_height', 1.95))
        cv2.rectangle(img, P(gw / 2, fz + gh), P(-gw / 2, fz), bgr(TXT), 2)
        cv2.line(img, P(1.8, fz), P(-1.8, fz), bgr(GRID), 1)
        for z in (0, 15, 30, 45, 60, 75):
            for sg in (-1, 1) if z else (1,):
                th = np.radians(sg * z)
                e = P(2.4 * np.sin(th), self.geo.pivot_z + 2.4 * np.cos(th))
                ok, p0, p1 = cv2.clipLine((x0, y0 + 24, w, h - 54), P(0, self.geo.pivot_z), e)
                if ok:
                    cv2.line(img, p0, p1, bgr(GRID), 1)

        def body(deg, color, fill):
            th = np.radians(deg)
            u, v = np.array([np.sin(th), np.cos(th)]), np.array([np.cos(th), -np.sin(th)])
            pv = np.array([0.0, self.geo.pivot_z])
            cs = [pv + s * u + q * v * self.geo.half_w for s, q in ((-self.geo.below, -1), (self.geo.above, -1), (self.geo.above, 1), (-self.geo.below, 1))]
            pts = np.array([P(*c) for c in cs], np.int32)
            if fill:
                ov = img.copy()
                cv2.fillPoly(ov, [pts], bgr(color))
                cv2.addWeighted(ov, 0.55, img, 0.45, 0, img)
            cv2.polylines(img, [pts], True, bgr(color), 2)
        if st.get('target') is not None:
            body(st['target'], C_CMD, False)
        body(st['keeper'], C_KEEPER, True)
        cv2.circle(img, P(0, self.geo.pivot_z), 4, bgr(BG), -1)
        sh = st['shot']
        if st['t_rel'] > 0 and sh.get('cross') is not None:
            cv2.circle(img, P(sh['cross'][1], sh['cross'][2]), max(int(self.geo.ball_r * sc), 3), bgr(C_TRUTH), 2)
        d = st.get('dec')
        if d is not None and d['pred'][0] > 0.5:
            p = d['pred']
            cv2.ellipse(img, P(p[1], p[2]), (max(int(2 * p[4] * sc), 2), max(int(2 * p[5] * sc), 2)), 0, 0, 360, bgr(C_PRED), 2)
            cv2.drawMarker(img, P(p[1], p[2]), bgr(C_PRED), cv2.MARKER_CROSS, 10, 2)
        if d is not None and np.isfinite(d['cl'][0]):
            cv2.drawMarker(img, P(d['cl'][0], d['cl'][1]), bgr(C_CLASSIC), cv2.MARKER_SQUARE, 9, 2)
        T.append(((x0 + 10, y0 + h - 24), f'키퍼 {st["keeper"]:+.1f}°' + (f' → 명령 {st["target"]:+.1f}°' if st.get('target') is not None else '')
                  + (f'   정답 통과각 {sh["gt_angle"]:+.1f}°' if st['t_rel'] > 0 and sh.get('gt_angle') is not None else ''), TXT, 15))

    def timeline_panel(self, img, T, st, box):
        x0, y0, w, h = box
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), bgr(PANEL), -1)
        T.append(((x0 + 10, y0 + 4), '각도 — 흰 키퍼, 분홍 예측각 ±σ, 주황 ● 명령, 초록 정답 · 막대 비행 확률', MUTED, 13))
        sh = st['shot']
        t_lo, t_hi = -PRE, max((sh.get('t_cross') or 0.6) + POST, 0.6)
        ph = h - 110

        def P(t, a):
            return (int(x0 + 40 + (t - t_lo) / (t_hi - t_lo) * (w - 56)), int(y0 + 30 + (80 - a) / 160 * ph))
        for a in (-75, -45, 0, 45, 75):
            cv2.line(img, P(t_lo, a), P(t_hi, a), bgr(GRID), 1)
            T.append(((x0 + 6, P(t_lo, a)[1] - 8), f'{a:+d}', MUTED, 13))
        for tm in np.arange(-0.6, t_hi + 1e-6, 0.2):
            T.append(((P(tm, -80)[0] - 12, P(tm, -80)[1] + 2), f'{tm:.1f}', MUTED, 13))
        cv2.line(img, P(0, -80), P(0, 80), bgr(MUTED), 1)
        if sh.get('gt_angle') is not None:
            cv2.line(img, P(sh['t_cross'], -80), P(sh['t_cross'], 80), bgr(C_TRUTH), 1)
            cv2.line(img, P(0, sh['gt_angle']), P(t_hi, sh['gt_angle']), bgr(C_TRUTH), 1)
        H = st['hist']
        if len(H) > 1:
            A = np.array([[e['t'], e['ang'], e['sa'], e['pf']] for e in H])
            fl = A[:, 3] > 0.5
            for i in range(1, len(A)):
                if fl[i] and fl[i - 1]:
                    cv2.line(img, P(A[i - 1, 0], A[i - 1, 1]), P(A[i, 0], A[i, 1]), bgr(C_PRED), 2)
                    for sg in (-1, 1):
                        cv2.line(img, P(A[i - 1, 0], A[i - 1, 1] + sg * A[i - 1, 2]), P(A[i, 0], A[i, 1] + sg * A[i, 2]), bgr((120, 60, 110)), 1)
            by = y0 + 30 + ph + 34
            for e in H:
                x = P(e['t'], 0)[0]
                hb = int(e['pf'] * 36)
                cv2.line(img, (x, by), (x, by - hb), bgr(C_PRED if e['pf'] > 0.5 else MUTED), 2)
            T.append(((x0 + 6, by - 30), '비행', MUTED, 13))
        K_ = st['khist']
        if len(K_) > 1:
            pts = np.array([P(t, a) for t, a in K_], np.int32)
            cv2.polylines(img, [pts], False, bgr(C_KEEPER), 2)
        for t, a in st['cmds']:
            cv2.circle(img, P(t, a), 4, bgr(C_CMD), -1)
        T.append(((x0 + w - 150, y0 + h - 22), '킥 기준 시각 [s]', MUTED, 13))


# ---------------------------------------------------------------- ROS 입력 (AppImage ROS 모드 · 실환경 공용)
class RowAligner:
    """조직화 점군 (H ≤ 900 블록, 96 링) 의 첫 행이 몇 번째 블록인지: 앞 블록 결손으로 행이 빠지면 인덱스가 밀리므로
    점 방위각을 패턴 방위각과 맞춰 찾는다 (결손을 NaN 행으로 채우는 드라이버면 0)."""

    def __init__(self):
        from rk_sim import airy
        from rl.common import PATTERN
        self.paz = {}
        for i, k in enumerate(SENSORS):
            p = airy.AiryPattern(PATTERN, k)
            self.paz[i] = np.arctan2(p.dir[..., 1], p.dir[..., 0]).astype(np.float32)
        self.nb = self.paz[0].shape[0]

    def offset(self, s, x, y):
        """x, y: (H, 96) 센서 좌표. 반환 b0 (첫 행의 블록 번호)."""
        H = x.shape[0]
        miss = self.nb - H
        if miss <= 0:
            return 0
        rows = np.linspace(0, H - 1, 48).astype(int)
        az = np.arctan2(y[rows], x[rows])                                       # (48, 96)
        cand = self.paz[s][np.arange(miss + 1)[:, None] + rows[None]]           # (miss+1, 48, 96)
        e = np.abs((az[None] - cand + np.pi) % (2 * np.pi) - np.pi)
        e = np.where(np.isfinite(e), e, np.nan)
        with np.errstate(all='ignore'):
            score = np.nanmean(e.reshape(miss + 1, -1), 1)
        return int(np.nanargmin(score)) if np.isfinite(score).any() else 0


class KeeperEst:
    """정책 관측용 키퍼 각·각속도. 피드백(20 Hz)은 느려서, 명령을 낸 직후에는 학습 때 모터 모델(rl/decide.Motor)에
    우리 명령을 넣어 예측하고, 한동안(0.5 s) 명령이 없으면 피드백을 그대로 따른다 (복귀 동작은 모터 노드가 함)."""

    def __init__(self):
        from rl.decide import Motor
        self.m = Motor(1)
        self.m.t[:] = time.time()
        self.t_cmd = -np.inf
        self.fb = collections.deque(maxlen=4)

    def _adv(self, t):
        if t > self.m.t[0]:
            self.m.advance(np.array([t]))

    def command(self, ang, t):
        self._adv(t)
        self.m.command(np.array([True]), np.array([ang]), t)
        self.t_cmd = t

    def feedback(self, ang, t):
        self.fb.append((t, ang))
        if t - self.t_cmd > 0.5:
            rate = 0.0
            if len(self.fb) >= 2 and self.fb[-1][0] - self.fb[-2][0] > 1e-3:
                rate = (self.fb[-1][1] - self.fb[-2][1]) / (self.fb[-1][0] - self.fb[-2][0])
            self.m.angle[:], self.m.rate[:], self.m.target[:] = ang, rate, ang
            self.m.pend_t[:] = np.inf
            self.m.t[:] = t

    def at(self, t):
        self._adv(t)
        return float(self.m.angle[0]), float(self.m.rate[0])


PROFILES = dict(
    sim=dict(feedback='/ground_truth/keeper_angle', feedback_sign=1.0, out_sign=-1.0, name='AppImage (ROS)'),
    real=dict(feedback='/robokeeper/control/current_angle', feedback_sign=-1.0, out_sign=-1.0, name='실환경'))


def cloud_dtype(msg):
    code = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}
    return np.dtype(dict(names=[f.name for f in msg.fields], formats=[code[f.datatype] for f in msg.fields],
                         offsets=[f.offset for f in msg.fields], itemsize=msg.point_step))


def viewer_proc(q, stop, headless, save, scene):
    """그림 전용 프로세스: (상태, 레인지 크롭) 를 받아 그리고 보여 주거나 mp4 로 저장."""
    import queue as _q

    from rk_sim.evaluate import Geometry
    view = Viewer(Geometry(scene), scene)
    writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*'mp4v'), 20, (Viewer.W, Viewer.H)) if save else None
    if not headless:
        cv2.namedWindow('RoboKeeper 추론', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('RoboKeeper 추론', Viewer.W, Viewer.H)
    lat_draw = collections.deque(maxlen=200)
    while not stop.is_set():
        try:
            st, rim = q.get(timeout=0.2)
        except _q.Empty:
            continue
        td = time.perf_counter()
        for s, dm, p, v in rim:
            view.range_image(s, dm, p, np.zeros_like(dm), v)
        st['lat_draw'] = lat_draw
        frame = view.render(st)
        lat_draw.append(time.perf_counter() - td)
        if writer is not None:
            writer.write(frame)
        if not headless:
            cv2.imshow('RoboKeeper 추론', frame)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                stop.set()
    if writer is not None:
        writer.release()
    if not headless:
        cv2.destroyAllWindows()


def run_ros(a, perc, brain):
    import threading

    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Float64, String

    from rk_sim.evaluate import Geometry
    prof = dict(PROFILES[a.profile])
    if a.feedback:
        prof['feedback'] = a.feedback
    if a.feedback_sign is not None:
        prof['feedback_sign'] = a.feedback_sign
    if a.out_sign is not None:
        prof['out_sign'] = a.out_sign
    print(f'ROS 모드 [{a.profile}] 입력 /lidar1/points /lidar2/points · 출력 {a.out_topic} (×{prof["out_sign"]:+.0f}, 모터각) · '
          f'피드백 {prof["feedback"]} (×{prof["feedback_sign"]:+.0f})' + ('' if a.publish else ' · 발행 끔(관찰만)'), flush=True)
    rclpy.init()
    node = rclpy.create_node('robokeeper_live_infer')
    pub = node.create_publisher(Float64, a.out_topic, 10)
    align = RowAligner()
    kest = KeeperEst()
    scene = DEFAULT_COND['scene']
    geo = Geometry(scene)
    idx = {i: (CI[k]['blocks'], CI[k]['rings']) for i, k in enumerate(SENSORS)}
    lock = threading.Lock()
    lat = {k: collections.deque(maxlen=4000) for k in STAGES}
    lat_e2e, lat_age = collections.deque(maxlen=4000), collections.deque(maxlen=4000)
    S = dict(ep=0, hist=[], khist=[], cmds=[], truth=[], dec=None, target=None, shot=None, t_launch=None, results=[], rimg=[],
             n_frames=0, n_cmd=0, n_dec=0, n_budget=0, t0=time.time(), dtype=None)

    def on_cloud(msg, s):
        t_recv = time.time()
        tp0 = time.perf_counter()
        tm = {}
        if S['dtype'] is None or S['dtype'].itemsize != msg.point_step:
            S['dtype'] = cloud_dtype(msg)
        arr = np.frombuffer(msg.data, S['dtype']).reshape(msg.height, msg.width)
        b0 = align.offset(s, arr['x'], arr['y'])
        t_head = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        b, r = idx[s]
        rows = b - b0                                                    # 크롭 열 → 메시지 행
        ok = (rows >= 0) & (rows < msg.height)
        sub = arr[np.clip(rows, 0, msg.height - 1)][:, r]                # (448, 48) 구조체 — 필요한 점만
        xyz = np.stack([sub['x'], sub['y'], sub['z']], -1).astype(np.float32)
        xyz[~ok] = np.nan
        surface_xyz = xyz.transpose(1, 0, 2)
        dm = surface_ranges_mm(surface_xyz, s)
        tsr = np.where(ok[:, None], sub['timestamp'] - t_head, 0.0).astype(np.float32).T
        tsr = np.nan_to_num(tsr)
        t_conv = time.perf_counter()
        v, prob = perc(dm, s, tm, tsr, surface_xyz=surface_xyz)
        tm['전처리'] += t_conv - tp0                                   # 메시지 → 크롭 변환 포함
        t_det = t_head + v[6] if v[1] >= 1 and np.isfinite(v[6]) else np.nan
        t_now = t_recv + STACK
        with lock:
            if brain.maybe_reset(t_now):
                S['ep'] += 1
                S['hist'], S['cmds'] = [], []
            brain.add_det(t_recv, s, v, t_det)
            ka, kr = kest.at(t_now)
            dec = brain.decide(t_recv, ka, kr, tm)
            if dec['commit']:
                if a.publish:
                    pub.publish(Float64(data=float(prof['out_sign'] * dec['cmd'])))
                kest.command(dec['cmd'], t_now)
                S['target'] = dec['cmd']
                S['cmds'].append((t_now, dec['cmd']))
                S['n_cmd'] += 1
            t_pub = time.time()
            tm['합계'] = t_pub - t_recv
            for k_ in STAGES:
                lat[k_].append(tm[k_])
            lat_e2e.append(t_pub - t_recv)
            lat_age.append(t_pub - t_head)
            S['n_dec'] += 1
            S['n_budget'] += tm['합계'] <= STACK
            S['dec'] = dec
            S['hist'].append(dict(t=t_now, ang=dec['ang'], sa=min(dec['sa'], 60), pf=float(dec['pred'][0])))
            S['hist'] = S['hist'][-200:]
            S['rimg'].append((s, dm, prob.float().cpu().numpy(), v))
            S['rimg'] = S['rimg'][-2:]
            S['n_frames'] += 1

    def on_fb(msg):
        t = time.time()
        ang = prof['feedback_sign'] * float(msg.data)
        with lock:
            kest.feedback(ang, t)
            S['khist'].append((t, ang))
            S['khist'] = [e for e in S['khist'] if e[0] > t - 3.0]

    def on_event(msg):
        try:
            e = json.loads(msg.data)
        except Exception:      # noqa: BLE001
            return
        with lock:
            if e.get('kind') == 'launch':
                p = e.get('plan', {})
                cr = p.get('cross')
                S['shot'] = dict(id=e.get('shot_id'), label=p.get('label', ''), level=p.get('level', ''), speed=p.get('speed'), cross=cr,
                                 t_cross=p.get('t_cross'), gt_angle=geo.screen_angle(cr[1], cr[2]) if cr else None)
                S['t_launch'] = time.time()
                S['truth'], S['cmds'] = [], []
            elif e.get('kind') == 'cross':
                S['results'].append(dict(id=e.get('shot_id'), blocked=bool(e.get('blocked')), keeper_deg=e.get('keeper_deg'),
                                         clearance=e.get('clearance'), shot=S['shot'], n_cmd=len(S['cmds']),
                                         first_cmd=(S['cmds'][0][0] - STACK - S['t_launch']) if S['cmds'] and S['t_launch'] else None))
                r = S['results'][-1]
                print(f'슛 #{r["id"]} {(S["shot"] or {}).get("level", "")} → {"차단" if r["blocked"] else "실점"} (키퍼 {r["keeper_deg"]:+.1f}°, '
                      f'정답 {(S["shot"] or {}).get("gt_angle") or 0:+.1f}°)  누적 {sum(x["blocked"] for x in S["results"])}/{len(S["results"])}  '
                      f'수신→발행 중앙 {np.median(lat_e2e) * 1000:.2f} ms', flush=True)

    def on_ball(msg):
        with lock:
            if S['t_launch'] is not None:
                S['truth'].append([msg.point.x, msg.point.y, msg.point.z])
                S['truth'] = S['truth'][-300:]

    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(PointCloud2, a.topic1, lambda m: on_cloud(m, 0), qos)
    node.create_subscription(PointCloud2, a.topic2, lambda m: on_cloud(m, 1), qos)
    node.create_subscription(Float64, prof['feedback'], on_fb, 10)
    node.create_subscription(String, '/sim/events', on_event, 50)
    node.create_subscription(PointStamped, '/ground_truth/ball', on_ball, 10)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    for _ in range(20):
        perc(np.full((48, 448), 5000, np.uint16), 0, {})
    # 그림은 별도 프로세스 (같은 프로세스에서 그리면 GIL 을 다퉈 수신→발행이 중앙 4.6 → 10 ms, p95 7.6 → 25 ms 로 늘었다)
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    q, stop = ctx.Queue(maxsize=2), ctx.Event()
    vp = None
    if not (a.headless and not a.save):
        vp = ctx.Process(target=viewer_proc, args=(q, stop, a.headless, a.save, scene), daemon=True)
        vp.start()
    last_n = -1
    t_end = time.time() + a.duration if a.duration else np.inf
    try:
        while time.time() < t_end and (a.n == 0 or len(S['results']) < a.n) and not stop.is_set():
            time.sleep(0.05)
            if vp is None:
                continue
            with lock:
                if S['n_frames'] == last_n:
                    continue
                last_n = S['n_frames']
                now = time.time()
                if S['t_launch'] is not None and now - S['t_launch'] < 2.0:
                    t_ref, shot = S['t_launch'], S['shot']
                else:
                    t_ref = (brain.t_fl - 0.15) if not np.isnan(brain.t_fl) else now
                    shot = dict(id=S['ep'], gt_angle=None, cross=None, t_cross=None)
                st = dict(shot=shot, policy=a.policy, source_name=prof['name'], phase='비행' if not np.isnan(brain.t_fl) else '대기',
                          t_rel=now - t_ref, rtf=1.0, dec=S['dec'], lat={k: np.array(lat[k])[-500:] for k in STAGES}, lat_sim=[],
                          in_budget=S['n_budget'] / max(S['n_dec'], 1), n_done=len(S['results']),
                          n_block=sum(x['blocked'] for x in S['results']), results=[dict(id=x['id'], blocked=x['blocked']) for x in S['results'][-12:]],
                          truth=list(S['truth']), dets=[d_ for d_ in brain.dets if d_[0] > now - 1.5],
                          keeper=S['khist'][-1][1] if S['khist'] else 0.0, target=S['target'],
                          hist=[dict(e, t=e['t'] - t_ref) for e in S['hist'] if e['t'] > t_ref - PRE],
                          khist=[(t - t_ref, x) for t, x in S['khist'] if t > t_ref - PRE], cmds=[(t - t_ref, x) for t, x in S['cmds']],
                          age_ms=float(np.median(lat_age) * 1000) if lat_age else 0.0)
                rim = list(S['rimg'])
            try:
                q.put_nowait((st, rim))
            except Exception:       # noqa: BLE001  (가득 차면 이번 그림은 건너뜀)
                pass
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        ex.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        q.cancel_join_thread()                 # 그림 프로세스가 먼저 닫혀도 남은 큐 때문에 종료가 멈추지 않게
        if vp is not None:
            vp.join(timeout=5)
            if vp.is_alive():
                vp.terminate()
    R_ = S['results']
    L = {k: np.array(lat[k]) * 1000 for k in STAGES if lat[k]}
    summ = dict(source='ros', profile=a.profile, policy=a.policy, frames=S['n_frames'], n=len(R_),
                block=float(np.mean([x['blocked'] for x in R_])) if R_ else None,
                latency_ms={k: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max())) for k, v in L.items()},
                header_to_publish_ms=dict(median=float(np.median(lat_age) * 1000), p95=float(np.percentile(lat_age, 95) * 1000)) if lat_age else None,
                in_budget=S['n_budget'] / max(S['n_dec'], 1), n_cmd=S['n_cmd'])
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    if a.log:
        os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
        json.dump(dict(summary=summ, shots=R_), open(a.log, 'w'), ensure_ascii=False, indent=1, default=str)


# ---------------------------------------------------------------- 메인 루프
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=0, help='슛 수 (0 = 무한)')
    ap.add_argument('--seed', type=int, default=9001, help='학습 데이터와 다른 시드')
    ap.add_argument('--policy', choices=('ppo', 'greedy', 'classic'), default='ppo')
    ap.add_argument('--models', default=MODELS)
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--no-realtime', action='store_true', help='심 시간을 벽시계에 맞추지 않음 (최대 속도)')
    ap.add_argument('--fp16', action='store_true')
    ap.add_argument('--draw-every', type=int, default=1, help='N 프레임마다 그림 (지연 측정은 매 프레임)')
    ap.add_argument('--save', help='mp4 저장 경로')
    ap.add_argument('--snap', help='슛마다 통과 직후 PNG 저장 폴더')
    ap.add_argument('--log', help='슛별 결과 JSON')
    ap.add_argument('--source', choices=('sim', 'ros'), default='sim', help='sim: 스크립트 안에서 심 직접 / ros: 토픽 (AppImage·실환경)')
    ap.add_argument('--profile', choices=tuple(PROFILES), default='sim', help='ros 모드: sim = AppImage, real = 실환경 (피드백 토픽·부호)')
    ap.add_argument('--topic1', default='/lidar1/points')
    ap.add_argument('--topic2', default='/lidar2/points')
    ap.add_argument('--out-topic', default='/robokeeper/infer/target_angle_deg')
    ap.add_argument('--out-sign', type=float, default=None, help='발행 각 = 부호 × 화면각 (기본 −1: 실기 모터각 규약)')
    ap.add_argument('--feedback', default=None, help='키퍼 각 피드백 토픽 (Float64)')
    ap.add_argument('--feedback-sign', type=float, default=None)
    ap.add_argument('--no-publish', dest='publish', action='store_false', help='명령 발행 없이 관찰만 (실환경 첫 확인용)')
    ap.add_argument('--duration', type=float, default=0, help='ros 모드: N 초 뒤 끝 (0 = 계속)')
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    perc = Perception(os.path.join(a.models, 'perc_best.pt'), os.path.join(a.models, 'bg.npz'), dev, a.fp16)
    brain = Brain(os.path.join(a.models, 'track.pt'), os.path.join(a.models, 'ppo.pt'), a.policy, window=a.source == 'ros')
    if a.source == 'ros':
        return run_ros(a, perc, brain)
    cond = merge_cond(DEFAULT_COND, dict(shot=dict(hold=0.0, settle=0.2, interval=0.0, warmup=0.0),
                                         keeper=dict(source='none'), ros=dict(enabled=False)))
    eng = make_engine(cond, seed=a.seed)
    seq = ShotSequencer(eng, cond, np.random.default_rng(a.seed + 7919), log=lambda *x: None)
    idx = {k: (CI[k]['blocks'], CI[k]['rings']) for k in SENSORS}
    view = Viewer(seq.geo, eng.scene.p)
    for _ in range(20):                                     # 워밍업 (cudnn 알고리즘 선택)
        perc(np.full((48, 448), 5000, np.uint16), 0, {})
    lat = {k: collections.deque(maxlen=2000) for k in STAGES}
    lat_sim, lat_draw = collections.deque(maxlen=500), collections.deque(maxlen=500)
    n_in_budget, n_dec = 0, 0
    writer = None
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*'mp4v'), 1.0 / eng.period * 2 / a.draw_every, (Viewer.W, Viewer.H))
    if a.snap:
        os.makedirs(a.snap, exist_ok=True)
    if not a.headless:
        cv2.namedWindow('RoboKeeper 추론', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('RoboKeeper 추론', Viewer.W, Viewer.H)
    results = []
    wall0, sim0 = time.perf_counter(), eng.t
    paused = False
    sid = 0
    quit_ = False
    while not quit_ and (a.n == 0 or sid < a.n):
        plan = seq.plan_shot()
        if plan is None:
            continue
        seq.place(plan)
        seq.kick()
        t_launch = seq.t_next if seq.phase == 'runup' else seq.rec.t_launch
        t_win0 = t_launch - PRE
        brain.reset()
        shot = dict(id=sid, label=plan.get('label', ''), level=plan.get('level', ''), speed=float(plan['speed']), cross=list(plan['cross']),
                    t_cross=float(plan['t_cross']), gt_angle=float(seq.geo.screen_angle(plan['cross'][1], plan['cross'][2])))
        st = dict(shot=shot, policy=a.policy, phase='', t_rel=0.0, rtf=0.0, dec=None, lat=lat, lat_sim=lat_sim, lat_draw=lat_draw,
                  in_budget=0.0, n_done=len(results), n_block=sum(r['blocked'] for r in results), results=results, truth=[], dets=[],
                  keeper=float(eng.keeper.angle), target=None, hist=[], khist=[], cmds=[])
        n_frame = 0
        decs = []
        mid_saved = False
        while True:
            key = min(eng.next_frame, key=eng.next_frame.get)
            t0 = eng.next_frame[key]
            if t0 + eng.period <= t_win0:                       # 저장 구간 전 (학습과 같게): 레이캐스트 없이 시각만
                eng.next_frame[key] = t0 + eng.period
                eng.scene_update(t0 + eng.period)
                seq.tick()
                continue
            ts = time.perf_counter()
            key, fr = eng.step_to_next_frame()
            seq.on_frame(key, fr)
            lat_sim.append(time.perf_counter() - ts)
            s = SENSORS.index(key)
            b, r = idx[key]
            dm = fr.distance[np.ix_(b, r)].T
            dm = np.where(np.isfinite(dm), np.rint(dm * 1000.0), 0).astype(np.uint32)
            # ---- 추론 (벽시계 측정)
            tm = {}
            tw = time.perf_counter()
            v, prob = perc(dm, s, tm)
            brain.add(fr.t_emit, s, v, perc.block_t[s], fr.t_start)
            kst = eng._world.sample(min(fr.t_emit + STACK, eng.physics_time)) if fr.t_emit + STACK <= eng.physics_time else None
            if kst is None:                                     # 결정 시점이 아직 미래: 그 시각의 키퍼 상태로 결정하도록 예약
                def cb(t_emit=fr.t_emit, tw=tw, tm=tm, tok=sid):
                    if tok != sid or seq.rec is None:          # 지난 슛의 늦은 예약은 버림
                        return
                    dec = brain.decide(t_emit, eng.keeper.angle, eng.keeper.rate, tm)
                    act(dec, tw, tm, late=False)
                eng.schedule(fr.t_emit + STACK, cb)
            else:
                dec = brain.decide(fr.t_emit, kst['keeper_angle_deg'], kst['keeper_rate_deg_s'], tm)

            def act(dec, tw, tm, late):
                nonlocal n_in_budget, n_dec
                tm['합계'] = tm['전처리'] + tm['인지망'] + tm['검출 해석'] + tm['TrackNet'] + tm['PPO']
                for k_ in STAGES:
                    lat[k_].append(tm[k_])
                n_dec += 1
                n_in_budget += tm['합계'] <= STACK
                if dec['commit']:
                    t_cmd = max(dec['t_now'], eng.physics_time)
                    eng.command_keeper(dec['cmd'], t_cmd=t_cmd)
                    if seq.rec is not None and not seq.rec.done:
                        seq.rec.on_cmd(t_cmd, dec['cmd'], seq.geo.zone_of(dec['cmd']), a.policy)
                    st['target'] = dec['cmd']
                    st['cmds'].append((t_cmd - t_launch, dec['cmd']))
                st['dec'] = dec
                st['hist'].append(dict(t=dec['t_now'] - t_launch, ang=dec['ang'], sa=min(dec['sa'], 60), pf=float(dec['pred'][0])))
                decs.append(dict(t=dec['t_now'] - t_launch, pf=float(dec['pred'][0]), y=float(dec['pred'][1]), z=float(dec['pred'][2]),
                                 ang=dec['ang'], commit=dec['commit'], cmd=dec['cmd'], late=late, ms=tm['합계'] * 1000))
            if kst is not None:
                act(dec, tw, tm, late=True)
            # ---- 그림
            seq.tick()
            n_frame += 1
            st['dets'] = [d_ for d_ in brain.dets]
            gt = eng.ground_truth(eng.physics_time)
            st['keeper'] = float(gt['keeper_angle_deg'])
            st['khist'].append((eng.physics_time - t_launch, st['keeper']))
            if 'ball_center' in gt and eng.physics_time >= t_launch:
                st['truth'].append(gt['ball_center'])
            st['t_rel'] = eng.t - t_launch
            st['phase'] = seq.PHASES.get(seq.phase, seq.phase)
            st['in_budget'] = n_in_budget / max(n_dec, 1)
            wall = time.perf_counter() - wall0
            st['rtf'] = (eng.t - sim0) / max(wall, 1e-6)
            done = seq.rec is not None and eng.t >= seq.rec.t_cross + POST
            mid = a.snap and not mid_saved and st['t_rel'] >= shot['t_cross'] * 0.6
            if n_frame % a.draw_every == 0 or done or mid:
                td = time.perf_counter()
                view.range_image(s, dm, prob, fr.entity[np.ix_(b, r)].T, v)
                frame = view.render(st)
                lat_draw.append(time.perf_counter() - td)
                if mid:
                    mid_saved = True
                    cv2.imwrite(os.path.join(a.snap, f'shot_{sid:03d}_mid.png'), frame)
                if writer is not None:
                    writer.write(frame)
                if not a.headless:
                    cv2.imshow('RoboKeeper 추론', frame)
                    k_ = cv2.waitKey(1) & 0xFF
                    if k_ == ord('q'):
                        quit_ = True
                    elif k_ == ord(' '):
                        paused = not paused
                    while paused and not quit_:
                        k_ = cv2.waitKey(50) & 0xFF
                        paused = k_ != ord(' ')
                        quit_ = k_ == ord('q')
            if not a.no_realtime:                                # 심 시간을 벽시계에 맞춤 (심이 빠를 때만 기다림)
                ahead = (eng.t - sim0) - (time.perf_counter() - wall0)
                if ahead > 0:
                    time.sleep(ahead)
            if done or quit_:
                break
        rec = seq.rec
        if rec is not None and rec.keeper_at_cross is not None:
            res = dict(id=sid, blocked=bool(rec.blocked), clearance=float(rec.clearance), keeper_at_cross=rec.keeper_at_cross,
                       gt_angle=shot['gt_angle'], level=shot['level'], label=shot['label'], speed=shot['speed'],
                       first_cmd=next((d_['t'] for d_ in decs if d_['commit']), None), n_cmd=sum(d_['commit'] for d_ in decs),
                       false_start=any(d_['commit'] and d_['t'] < 0 for d_ in decs), decisions=decs)
            results.append(res)
            st['n_done'], st['n_block'] = len(results), sum(r_['blocked'] for r_ in results)
            print(f'슛 #{sid:3d} {shot["level"]:8s} {shot["speed"]:5.1f} m/s 정답 {shot["gt_angle"]:+6.1f}° 키퍼 {rec.keeper_at_cross:+6.1f}° '
                  f'→ {"차단" if rec.blocked else "실점"}  첫 명령 ' + (f'{res["first_cmd"] * 1000:+.0f} ms' if res['first_cmd'] is not None else '없음')
                  + f'  누적 {st["n_block"]}/{st["n_done"]}  추론 중앙 {np.median(lat["합계"]) * 1000:.2f} ms', flush=True)
            if a.snap:
                cv2.imwrite(os.path.join(a.snap, f'shot_{sid:03d}.png'), view.render(st))
        seq.abort()
        sid += 1
        # 키퍼가 0° 로 돌아올 때까지 레이캐스트 없이 시각만 진행 (학습 때 슛마다 0° 에서 시작)
        t_lim = eng.t + 6.0
        while eng.t < t_lim and (abs(eng.keeper.angle) > 0.5 or abs(eng.keeper.rate) > 5 or eng.keeper.state == 'DEFEND'):
            key = min(eng.next_frame, key=eng.next_frame.get)
            eng.next_frame[key] += eng.period
            eng.scene_update(eng.next_frame[key])
            seq.tick()
        wall0 = time.perf_counter() - (eng.t - sim0) if not a.no_realtime else wall0     # 대기 구간은 벽시계에서 건너뜀
    if writer is not None:
        writer.release()
    if not a.headless:
        cv2.destroyAllWindows()
    n = len(results)
    if n:
        L = {k: np.array(lat[k]) * 1000 for k in STAGES}
        summ = dict(policy=a.policy, seed=a.seed, n=n, block=float(np.mean([r['blocked'] for r in results])),
                    false_start=float(np.mean([r['false_start'] for r in results])),
                    latency_ms={k: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(v.max())) for k, v in L.items()},
                    in_budget=n_in_budget / max(n_dec, 1), sim_ms_per_frame=float(np.median(lat_sim) * 1000), device=dev, fp16=a.fp16,
                    by_level={lv: float(np.mean([r['blocked'] for r in results if r['level'] == lv])) for lv in sorted({r['level'] for r in results})})
        print(json.dumps({k: v for k, v in summ.items()}, ensure_ascii=False, indent=1))
        if a.log:
            os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
            json.dump(dict(summary=summ, shots=results), open(a.log, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
