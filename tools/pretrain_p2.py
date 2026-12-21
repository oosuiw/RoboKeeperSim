#!/usr/bin/env python3
"""Warm-start a point-only student. Neither teacher nor GT is required for inference."""
import argparse
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rl.p2 import Policy
from rl.p2_input import geometry_id
from rl.warm_data import load_base, prepare, samples


def dataset(records, teacher):
    for rec, frames in records:
        rows = prepare(rec, frames, teacher)
        if not rows:
            continue
        target = int(rec.gt_zone) - 1
        clouds, labels, soft, gate = [], [], [], []
        for r in rows:
            clouds.append(r['points'])
            labels.append(r['ball'])
            scores = r['scores']
            truth = torch.zeros(12)
            if scores is not None:
                truth[target] = 1.
                # The teacher is imperfect and its sigmoid outputs aren't calibrated.
                weight = .25 if int(scores.argmax()) == target else .07
                truth.lerp_(scores / scores.sum().clamp_min(1e-8), weight)
            soft.append(truth)
            # Soft timing prior for initialization only. Live PPO selects when to stop.
            progress = (r['t']-rec.t_launch) / (rec.t_cross-rec.t_launch)
            gate.append(min(1., max(0., (progress-.33)/.28)) if r['raw'] else 0.)
        yield clouds, labels, torch.stack(soft), torch.tensor(gate)


def train_batch(net, optimizer, batch):
    clouds, labels, soft, gates = [], [], [], []
    for seq, ball, target, gate in batch:
        # Vary the ready history so elapsed scan count is not a reliable kick signal.
        start = int(torch.randint(max(1, min(10, len(seq)-1)), (1,)))
        pts = seq[start:]
        y = target[start:]
        if torch.rand(()) < .5:
            sign = pts[0].new_ones(pts[0].size(1))
            sign[1] = sign[5] = -1
            pts = [p * sign for p in pts]
            y = y.flip(-1)
        clouds.append(pts)
        labels.extend(ball[start:])
        soft.append(y)
        gates.append(gate[start:])
    logits, _, ball_logits = net.sequences(clouds)
    target = torch.cat(soft)
    valid = target.sum(1) > 0
    timing = logits[:, 1:].logsumexp(1) - logits[:, 0]
    loss = F.binary_cross_entropy_with_logits(ball_logits, torch.cat(labels))
    loss = loss + F.binary_cross_entropy_with_logits(timing, torch.cat(gates))
    if valid.any():
        loss = loss + F.cross_entropy(logits[valid, 1:], target[valid])
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def fit(records, output, seed=31001, epochs=80):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    teacher = load_base()
    data = list(dataset(records, teacher))
    if not data or not any(row[2].sum() for row in data):
        raise ValueError('No flight returns for warm start')
    print(f'Warm start: {len(data)} shots, teacher {teacher.digest}', flush=True)
    net = Policy()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
    for epoch in range(epochs):
        for ids in torch.randperm(len(data)).split(12):
            loss = train_batch(net, optimizer, [data[i] for i in ids])
        if (epoch+1) % 10 == 0:
            print(f'epoch {epoch+1}, loss {loss:.4f}', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.tmp')
    torch.save(dict(version=3, geometry=geometry_id(), model=net.state_dict(),
                    shots_used=len(data), teacher_sha256=teacher.digest, seed=seed, epochs=epochs), tmp)
    os.replace(tmp, output)
    return net


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=31001)
    parser.add_argument('--shots', type=int, default=120)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    args.out = output_path(args.out, 'pretrain_p2', 'warm.pt', group='experiments/학습')
    if min(args.epochs, args.shots) < 1:
        parser.error('shots and epochs must be positive')
    fit(samples(args.seed, args.shots), args.out, args.seed, args.epochs)
