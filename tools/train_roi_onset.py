"""Train on temporal ball/person evidence. Calibrate only on development shots."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from rl.roi_semantic import KickEvidence, evidence, load_points, prior_step, temporal_input
from rl.zone_control import file_digest, load_perception
from rk_sim.result_paths import new_run
from tools.train_roi_semantic import files, seeds


@torch.no_grad()
def pack(paths, segment, prior=None):
    seqs, truth, old = [], [], []
    for path in paths:
        rows = torch.load(path, weights_only=True, map_location='cpu')
        first = next(i for i, r in enumerate(rows) if r['moving_count'])
        sequence, scores = [], []
        hist, last, state = (), None, None
        for row in rows[:first+3]:
            p = row['points']
            dt = .05 if last is None else (row['ms']-last)*.001
            last = row['ms']
            x, hist = temporal_input(p, hist, dt)
            sequence.append(evidence(x, segment(x).softmax(-1)))
            if prior is not None:
                value, state = prior_step(prior, p, state)
                scores.append(value if (p[:, 5] != 0).any() else value.new_tensor(-1000.))
        seqs.append(torch.stack(sequence))
        truth.append(first)
        if scores:
            old.append(torch.stack(scores))
        if len(seqs)%200 == 0:
            print('encoded',len(seqs),flush=True)
    packed = pad_sequence(seqs, batch_first=True)
    mask = torch.arange(packed.size(1))[None] < torch.tensor(list(map(len, seqs)))[:, None]
    return packed, mask, torch.tensor(truth), pad_sequence(old, batch_first=True) if old else None


def summarize(score, mask, onset):
    t = torch.arange(mask.shape[1])[None].expand_as(mask)
    fired = t.masked_fill(~mask | (score < 0), mask.shape[1]).amin(1)
    return dict(on_time=int((fired==onset).sum()), early=int((fired<onset).sum()),
                late_or_missing=int((fired>onset).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('gate', type=Path)
    ap.add_argument('points', type=Path)
    ap.add_argument('--train', nargs='+', type=Path, required=True)
    ap.add_argument('--dev', nargs='+', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(32711)
    train, dev = files(args.train), files(args.dev)
    if seeds(train) & seeds(dev):
        raise ValueError('Shared seeds')
    out = new_run('experiments/학습', 'semantic_onset')
    print(out, flush=True)
    gate = load_perception(args.gate)
    segment = load_points(gate, args.gate, args.points)
    x, mask, first, _ = pack(train, segment)
    dx, dm, df, baseline = pack(dev, segment, gate)
    m = KickEvidence()
    m.mean.copy_(x[mask].mean(0))
    m.scale.copy_(x[mask].std(0).clamp_min(.02))
    opt = torch.optim.AdamW(m.parameters(), lr=.004)
    t = torch.arange(x.size(1))[None]
    label = (t >= first[:, None]).float()
    weight = torch.where(t==first[:, None], 12., torch.where(t<first[:, None], 2., 1.))
    best = None
    for epoch in range(45):
        for batch in torch.randperm(len(x)).split(64):
            pred, _ = m(x[batch])
            loss = F.binary_cross_entropy_with_logits(pred, label[batch], reduction='none')
            opt.zero_grad(set_to_none=True)
            (loss*weight[batch])[mask[batch]].mean().backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.)
            opt.step()
        with torch.no_grad():
            extra, _ = m(dx)
            independent = summarize(extra, dm, df)
            merit = independent['on_time']-2*independent['early']
            if best is None or merit > best[0]:
                best = merit, epoch+1, copy.deepcopy(m.state_dict())
    m.load_state_dict(best[2])
    with torch.no_grad():
        extra = m(dx)[0].clamp(-6, 6)
        comparison = {k:summarize(baseline+k*extra,dm,df) for k in [0.,.1,.25,.5,1.,2.,4.]}
        mix = max(comparison, key=lambda k: (comparison[k]['on_time']-2*comparison[k]['early'],
                                            -comparison[k]['early'], -abs(k-.25)))
    torch.save(dict(model=m.state_dict(), mix=mix, points_hash=file_digest(args.points)),out/'onset.pt')
    report = dict(train=len(train), dev=len(dev), epoch=best[1], mix=mix, fusion=comparison,
                  semantic_only=summarize(extra,dm,df), inputs=vars(args))
    (out/'metrics.json').write_text(json.dumps(report, default=str, indent=2))
    print(report)


if __name__ == '__main__':
    main()
