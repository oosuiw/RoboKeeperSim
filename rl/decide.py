#!/usr/bin/env python3
"""3단계 결정층: 슛 재생 환경 (track.py 예측 + 모터 모델) 에서 정책 비교.

에피소드 = 슛 1개. 결정 시점(프레임 도착 + 36 ms)마다 관측 → 명령(할지, 각도) → 모터 모델(rl/keeper_vec, 시점 사이 1 ms 적분) → 통과 순간 차단 판정.
레이캐스트가 없어 슛 수천 개를 동시에 돌린다(인지 출력은 미리 계산). 키퍼 몸이 점군에 보이는 효과는 생성 때 랜덤 키퍼로 이미 인지에 들어가 있다.

정책:
  greedy   : 비행 확률 > 0.5 면 매 시점 학습형 예측 통과각으로 명령
  classic  : 고전 탄도 피팅 예측이 있으면 그 각으로 명령
  mb       : 모델 기반 — 예측 분포(가우시안) 표본 64개로 후보각(−75~75, 1.5°)별 기대 차단 → 최대각.
             기대 차단 ≥ 0.6 이거나 마감(그 각까지 가는 시간 ≥ 남은 시간 − 50 ms)이면 명령
  ppo      : 학습한 정책 (관측 13개 → 명령 확률 + 각도), 크리틱은 정답 통과각·남은 시간도 본다(비대칭)
보상: 차단 1, 킥 전에 낸 명령마다 −0.02 (거짓 출발). 학습 때 모터 매개변수 ±30 % 랜덤.

  python3 rl/decide.py train --pred pred_train.npz --out ppo.pt [--iters 400]
  python3 rl/decide.py eval --pred pred_test.npz [--ppo ppo.pt] --out eval.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rk_sim.result_paths import output_path
from rl.oracle import GEO, geometry_for_floor  # noqa: E402

LIMIT = 75.0
PEN_EARLY = 0.02
LEVELS = ['u12', 'hs', 'amateur', 'pro']


# ---------------- 에피소드 묶음
class Episodes:
    def __init__(self, fn):
        z = np.load(fn)
        self.geo = geometry_for_floor(float(z['floor_z']) if 'floor_z' in z else -0.21,
                                      float(z['ball_radius']) if 'ball_radius' in z else .105)
        P, Y, M = z['P'], z['Y'], z['M']
        key = M[:, 0] * 100000 + M[:, 1]
        order = np.lexsort((M[:, 2], key))
        P, Y, M, key = P[order], Y[order], M[order], key[order]
        uk, start, cnt = np.unique(key, return_index=True, return_counts=True)
        E, Kx = len(uk), int(cnt.max())
        self.E, self.K = E, Kx
        self.valid = np.zeros((E, Kx), bool)
        self.t = np.zeros((E, Kx))
        self.P = np.zeros((E, Kx, 7), np.float32)
        self.cl = np.full((E, Kx, 4), np.nan)
        self.ndet = np.zeros((E, Kx))
        for e, (s, c) in enumerate(zip(start, cnt)):
            self.valid[e, :c] = True
            self.t[e, :c] = M[s:s + c, 2]
            self.t[e, c:] = M[s + c - 1, 2]
            self.P[e, :c] = P[s:s + c]
            self.cl[e, :c] = M[s:s + c, 5:9]
            self.ndet[e, :c] = M[s:s + c, 9]
        self.t_launch, self.t_cross = M[start, 3], M[start, 4]
        self.cy, self.cz = Y[start, 1].astype(float), Y[start, 2].astype(float)
        self.level = M[start, 10].astype(int)
        self.gt_ang = np.degrees(np.arctan2(self.cy, self.cz - self.geo.pivot_z))

    def subset(self, idx):
        o = object.__new__(Episodes)
        for k, v in self.__dict__.items():
            o.__dict__[k] = v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (self.E,) else v
        o.E = len(idx)
        return o


def blocked_vec(y, z, deg, geo=GEO):
    th = np.radians(deg)
    dy, dz = y, z - geo.pivot_z
    s = dy * np.sin(th) + dz * np.cos(th)
    w = dy * np.cos(th) - dz * np.sin(th)
    ds = np.maximum(np.maximum(-geo.below - s, s - geo.above), 0.0)
    dw = np.maximum(np.abs(w) - geo.half_w, 0.0)
    return np.hypot(ds, dw) - geo.ball_r <= 0.0


# ---------------- 환경 시간이 서로 다른 모터 모델
class Motor:
    def __init__(self, n, rng=None, scale=0.0, dt=1e-3):
        u = (lambda v: v * rng.uniform(1 - scale, 1 + scale, n)) if scale > 0 else (lambda v: np.full(n, float(v)))   # noqa: E731
        self.dead, self.vmax, self.amax, self.kp, self.kd = u(0.016), u(620.0), u(9000.0), u(180.0), u(18.0)
        self.n, self.dt = n, dt
        self.angle, self.rate, self.target = np.zeros(n), np.zeros(n), np.zeros(n)
        self.t = np.zeros(n)
        self.pend_t, self.pend_a = np.full(n, np.inf), np.zeros(n)

    def command(self, m, ang, t):
        self.pend_t = np.where(m, t + self.dead, self.pend_t)
        self.pend_a = np.where(m, np.clip(ang, -LIMIT, LIMIT), self.pend_a)

    def advance(self, t_end):
        steps = np.maximum(np.round((t_end - self.t) / self.dt).astype(int), 0)
        for i in range(int(steps.max()) if len(steps) else 0):
            act = steps > i
            hit = act & (self.pend_t <= self.t + 1e-9)
            self.target = np.where(hit, self.pend_a, self.target)
            self.pend_t = np.where(hit, np.inf, self.pend_t)
            a = np.clip(self.kp * (self.target - self.angle) - self.kd * self.rate, -self.amax, self.amax)
            rate = np.clip(self.rate + a * self.dt, -self.vmax, self.vmax)
            ang = self.angle + rate * self.dt
            over = np.abs(ang) > LIMIT + 5
            ang = np.where(over, np.sign(ang) * (LIMIT + 5), ang)
            rate = np.where(over, 0.0, rate)
            self.rate = np.where(act, rate, self.rate)
            self.angle = np.where(act, ang, self.angle)
            self.t = np.where(act, self.t + self.dt, self.t)


def reach_table():
    """정지 상태에서 Δ 도 이동해 5° 안에 처음 들어가는 시간 [s], Δ = 0..150."""
    d = np.arange(151, dtype=float)
    m = Motor(len(d))
    m.angle[:] = -d / 2
    m.command(np.ones(len(d), bool), d / 2, 0.0)
    tr = np.full(len(d), np.inf)
    for k in range(1, 800):
        m.advance(np.full(len(d), k * 1e-3))
        hit = (np.abs(m.angle - d / 2) < 5) & np.isinf(tr)
        tr[hit] = k * 1e-3
    tr[d <= 5] = 0.0
    return tr


REACH = None


def ang_stats(P, geo=GEO):
    """예측 → (통과각 평균, σ) [deg]."""
    y, z, sy, sz = P[..., 1], P[..., 2], P[..., 4], P[..., 5]
    zz = z - geo.pivot_z
    r2 = np.maximum(y ** 2 + zz ** 2, 1e-4)
    ang = np.degrees(np.arctan2(y, zz))
    sa = np.degrees(np.sqrt((zz * sy) ** 2 + (y * sz) ** 2) / r2)
    return ang, sa


OBS_N = 13


def observe(ep, k, mot, st):
    P = ep.P[:, k]
    ang, sa = ang_stats(P, ep.geo)
    cly, clz, clt = ep.cl[:, k, 0], ep.cl[:, k, 1], ep.cl[:, k, 2]
    clf = np.isfinite(cly)
    cla = np.where(clf, np.degrees(np.arctan2(np.nan_to_num(cly), np.nan_to_num(clz) - ep.geo.pivot_z)), 0.0)
    fl = P[:, 0] > 0.5
    st['t_fl'] = np.where(fl & np.isnan(st['t_fl']), ep.t[:, k], st['t_fl'])
    tsf = np.where(np.isnan(st['t_fl']), 0.0, ep.t[:, k] - st['t_fl'])
    o = np.stack([P[:, 0], ang / LIMIT, np.minimum(sa, 60) / 30, np.clip(P[:, 3], -0.5, 2), np.minimum(P[:, 6], 1),
                  mot.angle / LIMIT, mot.rate / 600, st['last'] / LIMIT, st['has'], np.minimum(ep.ndet[:, k], 30) / 10,
                  cla / LIMIT, clf.astype(float), np.minimum(tsf, 1.0)], 1).astype(np.float32)
    priv = np.stack([ep.gt_ang / LIMIT, np.clip(ep.t_cross - ep.t[:, k], -0.5, 2), (ep.t[:, k] > ep.t_launch).astype(float)], 1).astype(np.float32)
    return o, priv, ang, sa


# ---------------- 규칙 정책
def pol_greedy(ep, k, mot, st, o, ang, sa):
    return ep.P[:, k, 0] > 0.5, np.clip(ang, -LIMIT, LIMIT)


def pol_classic(ep, k, mot, st, o, ang, sa):
    cy, cz = ep.cl[:, k, 0], ep.cl[:, k, 1]
    m = np.isfinite(cy) & (ep.cl[:, k, 3] >= 3)
    a = np.degrees(np.arctan2(np.nan_to_num(cy), np.nan_to_num(cz) - ep.geo.pivot_z))
    return m, np.clip(a, -LIMIT, LIMIT)


CAND = np.arange(-75, 75.01, 1.5)


def pol_mb(ep, k, mot, st, o, ang, sa, rng=np.random.default_rng(0)):
    global REACH
    if REACH is None:
        REACH = reach_table()
    P = ep.P[:, k]
    fl = P[:, 0] > 0.5
    n = len(P)
    S = 64
    ys = P[:, 1][:, None] + P[:, 4][:, None] * rng.standard_normal((n, S))
    zs = P[:, 2][:, None] + P[:, 5][:, None] * rng.standard_normal((n, S))
    eb = np.stack([blocked_vec(ys, zs, a, ep.geo).mean(1) for a in CAND], 1)          # (n, C)
    j = eb.argmax(1)
    best = CAND[j]
    pb = eb[np.arange(n), j]
    need = REACH[np.clip(np.abs(best - mot.angle).astype(int), 0, 150)]
    deadline = need >= P[:, 3] - 0.05
    m = fl & ((pb >= 0.6) | deadline | (st['has'] > 0))
    return m, best


# ---------------- PPO
class Actor(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(OBS_N, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 2))
        self.log_std = nn.Parameter(torch.tensor(-0.5))

    def forward(self, o):
        out = self.f(o)
        return out[:, 0], out[:, 1], self.log_std.expand(len(o))      # 명령 logit, 각도 평균(tanh 전), log σ


class Critic(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(OBS_N + 3, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, o, p):
        return self.f(torch.cat([o, p], 1))[:, 0]


def pol_ppo_factory(actor, greedy=True):
    def pol(ep, k, mot, st, o, ang, sa):
        with torch.no_grad():
            lg, mu, _ = actor(torch.from_numpy(o))
        m = (lg.numpy() > 0) if greedy else (np.random.random(len(o)) < 1 / (1 + np.exp(-lg.numpy())))
        return m, LIMIT * np.tanh(mu.numpy())
    return pol


def run(ep, policy, motor_scale=0.0, seed=0, record=False):
    rng = np.random.default_rng(seed)
    mot = Motor(ep.E, rng, motor_scale)
    mot.t[:] = ep.t[:, 0] - 0.05
    st = dict(last=np.zeros(ep.E), has=np.zeros(ep.E), t_fl=np.full(ep.E, np.nan), n_early=np.zeros(ep.E),
              first=np.full(ep.E, np.nan), n_cmd=np.zeros(ep.E), flips=np.zeros(ep.E))
    for k in range(ep.K):
        v = ep.valid[:, k] & (ep.t[:, k] < ep.t_cross)
        if not v.any():
            continue
        mot.advance(np.where(v, ep.t[:, k], mot.t))
        o, priv, ang, sa = observe(ep, k, mot, st)
        m, a = policy(ep, k, mot, st, o, ang, sa)
        m = m & v
        early = m & (ep.t[:, k] < ep.t_launch)
        st['n_early'] += early
        st['flips'] += m & (st['has'] > 0) & (np.sign(a) != np.sign(st['last'])) & (np.abs(a - st['last']) > 15)
        st['first'] = np.where(m & np.isnan(st['first']), ep.t[:, k] - ep.t_launch, st['first'])
        st['n_cmd'] += m
        mot.command(m, a, ep.t[:, k])
        st['last'] = np.where(m, np.clip(a, -LIMIT, LIMIT), st['last'])
        st['has'] = np.where(m, 1.0, st['has'])
    mot.advance(ep.t_cross)
    blk = blocked_vec(ep.cy, ep.cz, mot.angle, ep.geo)
    return blk, st


def summarize(ep, blk, st):
    r = dict(block=float(blk.mean()), by_level={L: float(blk[ep.level == i].mean()) for i, L in enumerate(LEVELS)},
             false_start=float((st['n_early'] > 0).mean()), first_cmd_ms=float(np.nanmedian(st['first']) * 1000),
             no_cmd=float(np.isnan(st['first']).mean()), flips=float(st['flips'].mean()), n_cmd=float(st['n_cmd'].mean()))
    return r


def train(a):
    torch.manual_seed(0)
    ep_all = Episodes(a.pred)
    print(f'학습 에피소드 {ep_all.E}, 최대 결정 시점 {ep_all.K}', flush=True)
    actor, critic = Actor(), Critic()
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=3e-4)
    rng = np.random.default_rng(1)
    log = open(a.out + '.log', 'w')
    t0 = time.time()
    for it in range(a.iters):
        idx = rng.choice(ep_all.E, a.batch, replace=False)
        ep = ep_all.subset(idx)
        mot = Motor(ep.E, rng, 0.3)
        mot.t[:] = ep.t[:, 0] - 0.05
        st = dict(last=np.zeros(ep.E), has=np.zeros(ep.E), t_fl=np.full(ep.E, np.nan))
        buf = dict(o=[], p=[], c=[], u=[], lp=[], v=[], act=[], r=[])
        for k in range(ep.K):
            v = ep.valid[:, k] & (ep.t[:, k] < ep.t_cross)
            mot.advance(np.where(v, ep.t[:, k], mot.t))
            o, priv, ang, sa = observe(ep, k, mot, st)
            with torch.no_grad():
                ot, pt = torch.from_numpy(o), torch.from_numpy(priv)
                lg, mu, ls = actor(ot)
                c = torch.bernoulli(torch.sigmoid(lg))
                u = mu + ls.exp() * torch.randn_like(mu)
                lp = -nn.functional.binary_cross_entropy_with_logits(lg, c, reduction='none') + \
                    torch.distributions.Normal(mu, ls.exp()).log_prob(u)
                val = critic(ot, pt)
            m = (c.numpy() > 0.5) & v
            angc = LIMIT * np.tanh(u.numpy())
            mot.command(m, angc, ep.t[:, k])
            st['last'] = np.where(m, angc, st['last'])
            st['has'] = np.where(m, 1.0, st['has'])
            r = -PEN_EARLY * (m & (ep.t[:, k] < ep.t_launch))
            for n_, x in zip(('o', 'p', 'c', 'u', 'lp', 'v', 'act', 'r'), (ot, pt, c, u, lp, val, v, r)):
                buf[n_].append(x if torch.is_tensor(x) else torch.as_tensor(x))
        mot.advance(ep.t_cross)
        blk = blocked_vec(ep.cy, ep.cz, mot.angle, ep.geo)
        act = torch.stack(buf['act'], 1).float()             # (E, K)
        R = torch.stack(buf['r'], 1).float()
        last = (act.cumsum(1) == act.sum(1, keepdim=True)) & (act > 0)
        lastidx = act.shape[1] - 1 - torch.flip(act, [1]).argmax(1)
        R[torch.arange(ep.E), lastidx] += torch.from_numpy(blk.astype(np.float32))
        V = torch.stack(buf['v'], 1) * act
        adv = torch.zeros_like(R)
        g = torch.zeros(ep.E)
        for k in reversed(range(act.shape[1])):
            nv = V[:, k + 1] if k + 1 < act.shape[1] else torch.zeros(ep.E)
            nv = nv * act[:, k + 1] if k + 1 < act.shape[1] else nv
            delta = R[:, k] + nv - V[:, k]
            g = (delta + 0.95 * g * (act[:, k + 1] if k + 1 < act.shape[1] else 0)) * act[:, k]
            adv[:, k] = g
        ret = adv + V
        sel = act.flatten() > 0
        O = torch.stack(buf['o'], 1).flatten(0, 1)[sel]
        Pp = torch.stack(buf['p'], 1).flatten(0, 1)[sel]
        C = torch.stack(buf['c'], 1).flatten()[sel]
        U = torch.stack(buf['u'], 1).flatten()[sel]
        LP = torch.stack(buf['lp'], 1).flatten()[sel]
        A_ = adv.flatten()[sel]
        RT = ret.flatten()[sel]
        A_ = (A_ - A_.mean()) / (A_.std() + 1e-8)
        n = len(O)
        for _ in range(4):
            perm = torch.randperm(n)
            for i in range(0, n, 8192):
                b = perm[i:i + 8192]
                lg, mu, ls = actor(O[b])
                lp = -nn.functional.binary_cross_entropy_with_logits(lg, C[b], reduction='none') + \
                    torch.distributions.Normal(mu, ls.exp()).log_prob(U[b])
                ratio = (lp - LP[b]).exp()
                l_pi = -torch.min(ratio * A_[b], ratio.clamp(0.8, 1.2) * A_[b]).mean()
                l_v = ((critic(O[b], Pp[b]) - RT[b]) ** 2).mean()
                ent = (torch.distributions.Bernoulli(logits=lg).entropy() + ls).mean()
                loss = l_pi + 0.5 * l_v - 0.003 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                opt.step()
        s = f'{time.strftime("%H:%M:%S")} 반복 {it} 차단 {blk.mean():.3f} 거짓출발 {(R < -0.001).any(1).float().mean():.3f} σ {actor.log_std.exp().item():.3f} ({time.time() - t0:.0f} s)'
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()
        if (it + 1) % 50 == 0 or it + 1 == a.iters:
            torch.save(actor.state_dict(), a.out)


def evaluate(a):
    ep = Episodes(a.pred)
    pols = dict(greedy=pol_greedy, classic=pol_classic, mb=pol_mb)
    if a.ppo:
        act = Actor()
        act.load_state_dict(torch.load(a.ppo))
        act.eval()
        pols['ppo'] = pol_ppo_factory(act)
    res = {}
    for name, pol in pols.items():
        for sc in (0.0, 0.3):
            blk, st = run(ep, pol, motor_scale=sc, seed=5)
            res[f'{name}_m{int(sc * 100)}'] = summarize(ep, blk, st)
            r = res[f'{name}_m{int(sc * 100)}']
            print(f'{name:8s} 모터±{int(sc * 100):2d}%  차단 {r["block"]:.3f}  ' + ' '.join(f'{L} {r["by_level"][L]:.3f}' for L in LEVELS) +
                  f'  거짓출발 {r["false_start"]:.3f}  첫명령 {r["first_cmd_ms"]:.0f} ms  무명령 {r["no_cmd"]:.3f}  뒤집기 {r["flips"]:.2f}', flush=True)
    blk = blocked_vec(ep.cy, ep.cz, np.clip(ep.gt_ang, -LIMIT, LIMIT), ep.geo)
    res['n'] = ep.E
    res['static_gt_bound'] = float(blk.mean())
    json.dump(res, open(a.out, 'w'), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'eval'])
    ap.add_argument('--pred', required=True)
    ap.add_argument('--out')
    ap.add_argument('--ppo')
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--batch', type=int, default=4096)
    a = ap.parse_args()
    if a.out is None:
        filename = 'ppo.pt' if a.cmd == 'train' else 'eval.json'
        a.out = str(output_path(None, 'decide_' + a.cmd, filename, group='experiments/학습'))
    train(a) if a.cmd == 'train' else evaluate(a)


if __name__ == '__main__':
    main()
