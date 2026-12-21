#!/usr/bin/env python3
"""2단계 후반: 공 검출 시퀀스 → 통과점 예측 (학습형) + 고전 탄도 피팅 비교 → 결정 시점(이벤트) 표.

결정 시점 = 프레임 도착(t_emit) + 스택 지연 36 ms. 그때까지 도착한 검출(conf > 0.5, n ≥ 1) 중 최근 8개를 입력으로:
  각 검출 [t_det − t_now, x, y, z, 센서, n/50, conf]
출력: 비행 중 확률(최근 검출이 킥 뒤인가), 통과점 y·z, 통과까지 남은 시간 — 평균과 log σ (가우시안 NLL).
고전: 최근 검출들이 P1(처음 3 검출 중앙값)에서 0.25 m 넘게 골 쪽으로 오면 비행으로 보고 최근 5개 중력 피팅.

  python3 rl/track.py build --dets dets.npz --data DIR --out ev.npz          # 결정 시점 표 (정답 포함)
  python3 rl/track.py train --ev ev_train.npz [--fold 0|1|-1] --out model.pt
  python3 rl/track.py predict --ev ev.npz --model model.pt [--fold ...] --out pred.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rk_sim.result_paths import output_path
from rl.data import chunks, load_chunk  # noqa: E402
from rl.oracle import fit_cross, geometry_for_floor  # noqa: E402

STACK = 0.036
K = 8
NF = 7


def build(a):
    Z = np.load(a.dets)
    D = Z['dets']          # chunk, shot, frame, sensor, t_start, t_emit, t_ball, n_ball_crop, conf, n, cx, cy, cz, t_det
    files = chunks(a.data)
    X, Y, M, info = [], [], [], []
    floors, radii = set(), set()
    for ci, fn in enumerate(files):
        shots = load_chunk(fn)
        Dc = D[D[:, 0] == ci]
        for si, sh in enumerate(shots):
            floors.add(geometry_for_floor(sh.meta.get('floor_z', sh.meta.get('plan', {}).get('floor_z', -0.21))).floor_z)
            radii.add(sh.meta.get('ball_radius', sh.meta.get('plan', {}).get('ball_radius', .105)))
            if len(radii) > 1:
                raise ValueError('Do not mix recordings with different ball radii')
            if len(floors) > 1:
                raise ValueError('Do not mix recordings with different floor registrations')
            d = Dc[Dc[:, 1] == si]
            d = d[np.argsort(d[:, 5])]
            ok = (d[:, 9] >= 1) & (d[:, 8] > 0.5) & np.isfinite(d[:, 13])
            dets = d[ok]
            p1 = None
            for k in range(len(d)):
                t_now = d[k, 5] + STACK
                if t_now > sh.t_cross:
                    break
                av = dets[dets[:, 5] <= d[k, 5]]
                feat = np.zeros((K, NF), np.float32)
                last = av[-K:]
                if len(last):
                    feat[-len(last):] = np.c_[last[:, 13] - t_now, last[:, 10], last[:, 11], last[:, 12], last[:, 3], last[:, 9] / 50.0, last[:, 8]]
                flight = float(len(av) > 0 and av[-1, 13] > sh.t_launch)
                # 고전
                if p1 is None and len(av) >= 3:
                    p1 = np.median(av[:3, 10:13], 0)
                cl = (np.nan, np.nan, np.nan, 0.0)
                if p1 is not None and len(av):
                    mv = av[av[:, 10] < p1[0] - 0.25]
                    if len(mv) >= 2 and mv[-1, 5] == av[-1, 5]:
                        r = fit_cross(mv[-5:, 13] - mv[-1, 13], mv[-5:, 10:13])
                        if r is not None:
                            cl = (r[0], r[1], r[2] + mv[-1, 13] - t_now, float(len(mv)))
                X.append(feat)
                Y.append([flight, sh.cross[1], sh.cross[2], sh.t_cross - t_now])
                M.append([ci, si, t_now, sh.t_launch, sh.t_cross, *cl, len(av), {'u12': 0, 'hs': 1, 'amateur': 2, 'pro': 3}.get(sh.level, 4),
                          sh.meta['seed']])
        print(f'{time.strftime("%H:%M:%S")} {ci + 1}/{len(files)}', flush=True)
    np.savez(a.out, X=np.array(X), Y=np.array(Y, np.float32), M=np.array(M, np.float64), floor_z=next(iter(floors), -0.21),
             ball_radius=next(iter(radii), .105), mcols=np.array(['chunk', 'shot', 't_now', 't_launch', 't_cross', 'cl_y', 'cl_z', 'cl_t', 'cl_n', 'n_det', 'level', 'seed']))


class TrackNet(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(K * NF, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 7))

    def forward(self, x):
        x = x.clone()
        x[..., 1] = x[..., 1] / 10.0
        return self.f(x.flatten(1))


def nll(out, y):
    fl = y[:, 0]
    l_f = nn.functional.binary_cross_entropy_with_logits(out[:, 0], fl)
    mu, ls = out[:, 1:4], out[:, 4:7].clamp(-6, 3)
    l_g = (((y[:, 1:4] - mu) / ls.exp()) ** 2 / 2 + ls).sum(1)
    l_g = (l_g * fl).sum() / fl.sum().clamp(min=1)
    return l_f, l_g


def fold_mask(M, fold):
    if fold < 0:
        return np.ones(len(M), bool)
    return (M[:, 11].astype(int) % 2) != fold          # fold f 로 학습 = 시드 홀짝이 f 가 아닌 것


def train(a):
    Z = np.load(a.ev)
    X, Y, M = Z['X'], Z['Y'], Z['M']
    sel = fold_mask(M, a.fold)
    X, Y = torch.from_numpy(X[sel]), torch.from_numpy(Y[sel])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = TrackNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(X)
    bs = min(1024, n)
    steps = a.epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    st = 0
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        tot = np.zeros(2)
        for i in range(0, n - bs + 1, bs):
            b = perm[i:i + bs]
            out = net(X[b].to(dev))
            lf, lg = nll(out, Y[b].to(dev))
            loss = lf + 0.1 * lg
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            st += 1
            tot += [lf.item(), lg.item()]
        print(f'에폭 {ep} 비행 {tot[0] / (n // bs):.4f} 가우시안 {tot[1] / (n // bs):.3f}', flush=True)
    torch.save(dict(state_dict=net.state_dict(), floor_z=geometry_for_floor(float(Z['floor_z']) if 'floor_z' in Z else -0.21).floor_z), a.out)


def load_track_checkpoint(net, checkpoint, floor_z):
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        stored, state = geometry_for_floor(checkpoint['floor_z']).floor_z, checkpoint['state_dict']
    else:
        stored, state = -0.21, checkpoint
    if stored != geometry_for_floor(floor_z).floor_z:
        raise ValueError('Tracking checkpoint floor mismatch; retrain with matching recordings')
    net.load_state_dict(state)


def predict(a):
    Z = np.load(a.ev)
    X, Y, M = Z['X'], Z['Y'], Z['M']
    P = np.zeros((len(X), 7), np.float32)
    models = a.model.split(',')
    for f, mfile in enumerate(models):
        net = TrackNet()
        load_track_checkpoint(net, torch.load(mfile, map_location='cpu'), float(Z['floor_z']) if 'floor_z' in Z else -0.21)
        net.eval()
        sel = ~fold_mask(M, f) if len(models) == 2 else np.ones(len(X), bool)    # 2 폴드: 각 모델은 자기가 안 본 시드만
        with torch.no_grad():
            o = net(torch.from_numpy(X[sel])).numpy()
        o[:, 0] = 1 / (1 + np.exp(-o[:, 0]))
        o[:, 4:7] = np.exp(np.clip(o[:, 4:7], -6, 3))
        P[sel] = o
    np.savez(a.out, P=P, Y=Y, M=M, floor_z=geometry_for_floor(float(Z['floor_z']) if 'floor_z' in Z else -0.21).floor_z,
             ball_radius=float(Z['ball_radius']) if 'ball_radius' in Z else .105,
             pcols=np.array(['p_flight', 'y', 'z', 't', 'sy', 'sz', 'st']))
    fl = Y[:, 0] > 0.5
    err = np.hypot(P[fl, 1] - Y[fl, 1], P[fl, 2] - Y[fl, 2])
    cl = np.isfinite(M[:, 5]) & fl
    errc = np.hypot(M[cl, 5] - Y[cl, 1], M[cl, 6] - Y[cl, 2])
    acc = ((P[:, 0] > 0.5) == fl).mean()
    print(f'비행 판정 정확도 {acc:.4f}; 통과점 오차 중앙 학습형 {np.median(err) * 100:.1f} cm (비행 시점 {fl.sum()}), '
          f'고전 {np.median(errc) * 100:.1f} cm (고전 예측 있는 시점 {cl.sum()})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'train', 'predict'])
    ap.add_argument('--dets')
    ap.add_argument('--data')
    ap.add_argument('--ev')
    ap.add_argument('--model')
    ap.add_argument('--fold', type=int, default=-1)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.out is None:
        filename = {'build': 'events.npz', 'train': 'model.pt', 'predict': 'pred.npz'}[a.cmd]
        a.out = str(output_path(None, 'track_' + a.cmd, filename, group='experiments/학습'))
    dict(build=build, train=train, predict=predict)[a.cmd](a)


if __name__ == '__main__':
    main()
