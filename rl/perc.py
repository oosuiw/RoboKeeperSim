#!/usr/bin/env python3
"""2단계 인지 모델: 라이다 프레임(센서별 전방 크롭 48×448) → 공 셀 분할 + 셀별 공 중심 오프셋 → 프레임별 공 중심·시각.

입력 6채널: base_link x/10, y/5, z/2, 유효 마스크, 배경 대비 거리 차(배경 − 거리, [−1, 3] m, 배경 없던 곳의 새 반환은 3), 센서 번호.
  배경 = 센서별 셀 중앙값 거리 (검증 데이터 앞 청크들로 한 번 계산, SDK: rl/bg_sdk.npz / 이전: rl/bg.npz). 실기에서는 빈 골대 기록으로 같은 것을 만든다.
정답: 개체 ID 6(공) 셀 = 1, 오프셋 = 공 중심(그 프레임 공 셀 평균 시각의 정답 위치) − 셀 점 (m).
추론: p > 0.5 셀들의 (점 + 오프셋) 을 p 가중 평균 → 공 중심, 시각 = 그 셀들의 블록 시각 평균 (실기 점별 timestamp 와 같은 정보).
  python3 rl/perc.py train --train DIR --val DIR --out RUN [--hours 3]
  python3 rl/perc.py infer --ckpt RUN/best.pt --data DIR --out dets.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from rk_sim.result_paths import output_path
from rl.common import ROOT, SENSORS, LEGACY_GEOMETRY, load_crop_index, frame_points  # noqa: E402
from rl.data import FCOL, chunks, load_chunk, dataset_geometry  # noqa: E402

CI = load_crop_index()
GEOMETRY_ID = CI[SENSORS[0]]['geometry_id']
BG = os.path.join(ROOT, 'rl', 'bg_sdk.npz')


def configure_geometry(files):
    global CI, GEOMETRY_ID, BG
    geometry_id = dataset_geometry(files)
    ci = load_crop_index(geometry_id=geometry_id)
    CI, GEOMETRY_ID = ci, geometry_id
    BG = os.path.join(ROOT, 'rl', 'bg.npz' if geometry_id == LEGACY_GEOMETRY else 'bg_sdk.npz')
    return geometry_id


def make_bg(files, n_files=6):
    geometry_id = configure_geometry(files)
    acc = {0: [], 1: []}
    for fn in files[:n_files]:
        with np.load(fn) as z:
            F, D = z['frames'], z['dist']
        for sensor in (0, 1):
            acc[sensor].append(D[F[:, FCOL['sensor']] == sensor][::3])
    bg = {}
    for sensor in (0, 1):
        A = np.concatenate(acc[sensor]).astype(np.float32) / 1000.0
        A[A == 0] = np.nan
        with np.errstate(all='ignore'):
            med = np.nanmedian(A, 0)
            frac = np.mean(np.isfinite(A), 0)
        bg[f'bg{sensor}'] = np.where(frac > 0.5, med, 0.0).astype(np.float32)
    np.savez(BG, **bg, geometry_id=geometry_id)
    return {0: bg['bg0'], 1: bg['bg1']}


def load_bg():
    with np.load(BG) as z:
        stored = str(z['geometry_id']) if 'geometry_id' in z else LEGACY_GEOMETRY
        if stored != GEOMETRY_ID:
            raise ValueError('Background beam geometry mismatch; rebuild the background from matching data')
        return {0: z['bg0'], 1: z['bg1']}


def load_checkpoint(net, fn, dev):
    checkpoint = torch.load(fn, map_location=dev, weights_only=True)
    if 'state_dict' in checkpoint:
        stored, state = checkpoint['geometry_id'], checkpoint['state_dict']
    else:
        stored, state = LEGACY_GEOMETRY, checkpoint
    if stored != GEOMETRY_ID:
        raise ValueError('Model beam geometry mismatch; use a checkpoint trained with this data geometry')
    net.load_state_dict(state)


def frame_input(dist, sensor, bg, ci=None):
    """Range image in mm → model input and SDK surface points in base_link."""
    P, m = frame_points(dist, sensor, CI if ci is None else ci)
    r = dist.astype(np.float32) / 1000.0
    b = bg[sensor]
    res = np.where(m & (b > 0), np.clip(b - r, -1.0, 3.0), np.where(m, 3.0, 0.0))
    x = np.stack([P[..., 0] / 10.0, P[..., 1] / 5.0, P[..., 2] / 2.0, m.astype(np.float32), res, np.full_like(r, float(sensor))])
    return x.astype(np.float32), P, m


class Frames(torch.utils.data.IterableDataset):
    """청크 단위로 읽어 프레임을 섞어 내보낸다 (워커마다 다른 청크)."""

    def __init__(self, files, bg, shuffle=True, epoch_seed=0):
        self.files, self.bg, self.shuffle, self.seed = files, bg, shuffle, epoch_seed
        self.geometry_id = dataset_geometry(files)
        if self.geometry_id != GEOMETRY_ID:
            raise ValueError('Configure matching data/background geometry before creating Frames')
        self.ci = CI

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        files = self.files[wi.id::wi.num_workers] if wi else self.files
        rng = np.random.default_rng(self.seed + (wi.id if wi else 0))
        if self.shuffle:
            files = [files[i] for i in rng.permutation(len(files))]
        for fn in files:
            shots, D, E = load_chunk(fn, arrays=True, geometry_id=self.geometry_id)
            order = []
            for sh in shots:
                for fi in sh.fidx:
                    order.append((sh, fi))
            if self.shuffle:
                order = [order[i] for i in rng.permutation(len(order))]
            for sh, fi in order:
                row = sh.frames[np.searchsorted(sh.fidx, fi)]
                s = int(row[FCOL['sensor']])
                x, P, m = frame_input(D[fi], s, self.bg, ci=self.ci)
                seg = (E[fi] == 6) & m
                off = np.zeros((3,) + seg.shape, np.float32)
                tb = row[FCOL['t_ball']]
                if seg.any() and np.isfinite(tb):
                    c = sh.pos(tb).astype(np.float32)
                    off[:, seg] = (c[None, :] - P[seg]).T
                yield torch.from_numpy(x), torch.from_numpy(seg.astype(np.float32)), torch.from_numpy(off)


def block(ci, co, stride=1, dil=1):
    return nn.Sequential(nn.Conv2d(ci, co, 3, stride, padding=dil, dilation=dil, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class Net(nn.Module):
    """세로 해상도 유지 U-Net (48×448 → 48×224 → 24×112 → 되돌림). 약 0.6 M 매개변수."""

    def __init__(self, cin=6, c=32):
        super().__init__()
        self.e1 = nn.Sequential(block(cin, c), block(c, c))
        self.e2 = nn.Sequential(block(c, 2 * c, (1, 2)), block(2 * c, 2 * c))
        self.e3 = nn.Sequential(block(2 * c, 4 * c, (2, 2)), block(4 * c, 4 * c, dil=2), block(4 * c, 4 * c, dil=4))
        self.d2 = nn.Sequential(block(6 * c, 2 * c), block(2 * c, 2 * c))
        self.d1 = nn.Sequential(block(3 * c, c), block(c, c))
        self.head = nn.Conv2d(c, 4, 1)
        nn.init.constant_(self.head.bias[:1], -4.6)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(a)
        c = self.e3(b)
        d = self.d2(torch.cat([b, Fn.interpolate(c, size=b.shape[-2:], mode='nearest')], 1))
        e = self.d1(torch.cat([a, Fn.interpolate(d, size=a.shape[-2:], mode='nearest')], 1))
        return self.head(e)


def losses(out, seg, off):
    logit = out[:, 0]
    p = torch.sigmoid(logit)
    ce = Fn.binary_cross_entropy_with_logits(logit, seg, reduction='none')
    pt = torch.where(seg > 0.5, p, 1 - p)
    w = torch.where(seg > 0.5, 0.75, 0.25)
    npos = seg.sum().clamp(min=1.0)
    l_seg = (w * (1 - pt) ** 2 * ce).sum() / npos
    m = seg > 0.5
    l_off = Fn.smooth_l1_loss(out[:, 1:].permute(0, 2, 3, 1)[m], off.permute(0, 2, 3, 1)[m], beta=0.05, reduction='sum') / npos
    return l_seg, l_off


def decode(out, x, thr=0.5):
    """배치 출력 → 프레임별 (conf, n, cx, cy, cz, col_mean) (공 셀 없으면 conf = 최대 p, n = 0)."""
    p = torch.sigmoid(out[:, 0])
    P = torch.stack([x[:, 0] * 10, x[:, 1] * 5, x[:, 2] * 2], 1)
    C = P + out[:, 1:]
    res = []
    for i in range(out.shape[0]):
        pi = p[i]
        m = pi > thr
        if m.sum() == 0:
            res.append([float(pi.max()), 0, np.nan, np.nan, np.nan, np.nan])
            continue
        w = pi[m]
        c = (C[i][:, m] * w).sum(1) / w.sum()
        cols = torch.nonzero(m)[:, 1].float()
        res.append([float(pi.max()), int(m.sum()), *c.tolist(), float((cols * w).sum() / w.sum())])
    return np.array(res)


def evaluate(net, files, bg, dev, max_frames=20000):
    net.eval()
    dl = torch.utils.data.DataLoader(Frames(files, bg, shuffle=False), batch_size=64, num_workers=8)
    errs, tp, fn_, fp, npos, nneg = [], 0, 0, 0, 0, 0
    n = 0
    with torch.no_grad():
        for x, seg, off in dl:
            x = x.to(dev)
            out = net(x)
            d = decode(out, x)
            ng = seg.sum((1, 2)).numpy()
            P = torch.stack([x[:, 0] * 10, x[:, 1] * 5, x[:, 2] * 2], 1).cpu()
            for i in range(len(d)):
                if ng[i] >= 2:
                    npos += 1
                    mk = seg[i] > 0.5
                    gt = (P[i][:, mk] + off[i][:, mk]).mean(1).numpy()
                    if d[i, 1] > 0:
                        tp += 1
                        errs.append(np.linalg.norm(d[i, 2:5] - gt))
                    else:
                        fn_ += 1
                elif ng[i] == 0:
                    nneg += 1
                    fp += int(d[i, 1] > 0)
            n += len(d)
            if n >= max_frames:
                break
    net.train()
    e = np.array(errs) if errs else np.array([np.nan])
    return dict(recall=tp / max(npos, 1), fp_rate=fp / max(nneg, 1), err_med=float(np.median(e)), err_p90=float(np.percentile(e, 90)),
                n_pos=npos, n_neg=nneg)


def train(a):
    dev = 'cuda'
    tr, va = chunks(a.train), chunks(a.val)
    configure_geometry(tr + va)
    bg = load_bg() if os.path.exists(BG) else make_bg(va)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, 'train.log'), 'a')
    pr = lambda s: (print(s, flush=True), log.write(s + '\n'), log.flush())   # noqa: E731
    pr(f'[시작] 학습 청크 {len(tr)}, 검증 청크 {len(va)}, 매개변수 {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M')
    t0 = time.time()
    total_s = a.hours * 3600
    best = -1
    step = 0
    ep = 0
    while time.time() - t0 < total_s:
        dl = torch.utils.data.DataLoader(Frames(tr, bg, epoch_seed=ep * 1000), batch_size=a.bs, num_workers=a.workers, drop_last=True)
        for x, seg, off in dl:
            frac = min((time.time() - t0) / total_s, 1.0)
            for g in opt.param_groups:
                g['lr'] = a.lr * 0.5 * (1 + np.cos(np.pi * frac))
            x, seg, off = x.to(dev, non_blocking=True), seg.to(dev), off.to(dev)
            out = net(x)
            ls, lo = losses(out, seg, off)
            loss = ls + lo
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 200 == 0:
                pr(f'{time.strftime("%H:%M:%S")} 에폭 {ep} 스텝 {step} 분할 {ls.item():.4f} 오프셋 {lo.item():.4f} lr {opt.param_groups[0]["lr"]:.2e}')
            if step % a.eval_every == 0 or time.time() - t0 >= total_s:
                ev = evaluate(net, va, bg, dev)
                score = ev['recall'] - ev['fp_rate'] - ev['err_med']
                pr(f'[검증 {step}] 재현 {ev["recall"]:.4f} 오검출 {ev["fp_rate"]:.4f} 중심 오차 중앙 {ev["err_med"] * 100:.1f} cm p90 {ev["err_p90"] * 100:.1f} cm (양성 {ev["n_pos"]} 음성 {ev["n_neg"]})')
                torch.save(dict(state_dict=net.state_dict(), geometry_id=GEOMETRY_ID), os.path.join(a.out, 'last.pt'))
                if score > best:
                    best = score
                    torch.save(dict(state_dict=net.state_dict(), geometry_id=GEOMETRY_ID), os.path.join(a.out, 'best.pt'))
                if time.time() - t0 >= total_s:
                    break
        ep += 1
    pr('[끝]')


def infer(a):
    dev = 'cuda'
    files = chunks(a.data)
    configure_geometry(files)
    bg = load_bg()
    net = Net().to(dev)
    load_checkpoint(net, a.ckpt, dev)
    net.eval()
    rows = []
    for ci_, fn in enumerate(files):
        shots, D, E = load_chunk(fn, arrays=True, geometry_id=GEOMETRY_ID)
        X, meta = [], []
        for si, sh in enumerate(shots):
            for j, fi in enumerate(sh.fidx):
                row = sh.frames[j]
                s = int(row[FCOL['sensor']])
                X.append(frame_input(D[fi], s, bg)[0])
                meta.append((ci_, si, fi, s, row[FCOL['t_start']], row[FCOL['t_emit']], row[FCOL['t_ball']], row[FCOL['n_ball_crop']]))
        with torch.no_grad():
            dets = []
            for i in range(0, len(X), 128):
                x = torch.from_numpy(np.stack(X[i:i + 128])).to(dev)
                dets.append(decode(net(x), x))
            dets = np.concatenate(dets)
        for (c, si, fi, s, ts, te, tb, nb), d in zip(meta, dets):
            col = d[5]
            t_det = ts + np.interp(col, np.arange(448), CI[SENSORS[s]]['block_t']) if np.isfinite(col) else np.nan
            rows.append([c, si, fi, s, ts, te, tb, nb, *d[:5], t_det])
        print(f'{time.strftime("%H:%M:%S")} {ci_ + 1}/{len(files)} {os.path.basename(fn)}', flush=True)
    np.savez(a.out, geometry_id=GEOMETRY_ID, dets=np.array(rows), files=np.array([os.path.basename(f) for f in chunks(a.data)]),
             cols=np.array(['chunk', 'shot', 'frame', 'sensor', 't_start', 't_emit', 't_ball', 'n_ball_crop', 'conf', 'n', 'cx', 'cy', 'cz', 't_det']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'infer', 'bg'])
    ap.add_argument('--train')
    ap.add_argument('--val')
    ap.add_argument('--data')
    ap.add_argument('--out')
    ap.add_argument('--ckpt')
    ap.add_argument('--hours', type=float, default=3.0)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--eval_every', type=int, default=3000)
    a = ap.parse_args()
    if a.out is None and a.cmd != 'bg':
        filename = 'model' if a.cmd == 'train' else 'dets.npz'
        a.out = str(output_path(None, 'perc_' + a.cmd, filename, group='experiments/학습'))
    if a.cmd == 'train':
        train(a)
    elif a.cmd == 'infer':
        infer(a)
    else:
        make_bg(chunks(a.val))


if __name__ == '__main__':
    main()
