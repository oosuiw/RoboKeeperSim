"""Fine-tune a point segmentation residual on saved, labelled simulation shots."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from rl.roi_semantic import SemanticPoints, CLASSES, temporal_input
from rl.zone_control import load_perception, file_digest
from rk_sim.result_paths import new_run


def pack(paths):
    data, targets = [], []
    for path in paths:
        rows = torch.load(path, weights_only=True, map_location='cpu')
        history, last = (), None
        for row in rows:
            x = row['points']
            dt = .05 if last is None else (row['ms']-last)*.001
            last = row['ms']
            features, history = temporal_input(x, history, dt)
            valid = x[:, 5] != 0
            ids = row['entity'][valid]
            if (ids < 1).any() or (ids > 8).any() or not torch.equal(row['labels'][valid].bool(), ids == 6):
                raise ValueError(f'Invalid entity labels in {path}')
            data.append(features[valid])
            targets.append(torch.where(ids == 6, 0, torch.where(ids == 8, 1, 2)))
    return torch.cat(data), torch.cat(targets).long()


def scores(cm):
    hit = cm.diag()
    p = hit / cm.sum(0).clamp_min(1)
    r = hit / cm.sum(1).clamp_min(1)
    return dict(counts=cm.tolist(), precision=p.tolist(), recall=r.tolist(),
                f1=(2*hit/(cm.sum(0)+cm.sum(1)).clamp_min(1)).tolist())


def files(folders):
    result = []
    for folder in folders:
        shots = sorted(folder.glob('*.pt'))
        if not shots:
            raise ValueError(f'No shots in {folder}')
        result.extend(shots)
    return result


def seeds(paths):
    return {json.loads(p.with_suffix('.json').read_text())['seed'] for p in paths}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('gate', type=Path)
    ap.add_argument('--train', type=Path, nargs='+', required=True)
    ap.add_argument('--dev', type=Path, nargs='+', required=True)
    ap.add_argument('--epochs', type=int, default=18)
    ap.add_argument('--seed', type=int, default=62103)
    ap.add_argument('--robust', action='store_true',
                    help='Train on absent history and perturbed local sampling')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    train, dev = files(args.train), files(args.dev)
    if seeds(train) & seeds(dev):
        raise ValueError('Shared training and validation seed')
    out = new_run('experiments/학습', 'semantic_points')
    print(out, flush=True)
    gate = load_perception(args.gate)
    model = SemanticPoints(gate)
    opt = torch.optim.AdamW(model.refine.parameters(), lr=.003)
    x, y = pack(train)
    vx, vy = pack(dev)
    counts = y.bincount(minlength=3)
    if not counts.min() or not vy.bincount(minlength=3).min():
        raise ValueError('All three classes must occur on both splits')
    meta = dict(gate_hash=file_digest(args.gate), classes=CLASSES, config=vars(args),
                train_shots=len(train), dev_shots=len(dev), train_counts=counts.tolist(),
                dev_counts=vy.bincount(minlength=3).tolist(), train_seeds=sorted(seeds(train)),
                dev_seeds=sorted(seeds(dev)))
    (out/'manifest.json').write_text(json.dumps(meta, default=str, indent=2))
    print('points', counts.tolist(), 'dev', meta['dev_counts'], flush=True)
    weights = (counts.max()/counts).sqrt().clamp(max=3)
    best, log = -1, []
    for epoch in range(args.epochs):
        model.train()
        for idx in torch.randperm(len(y)).split(4096):
            inputs = x[idx]
            if args.robust:
                # Training only. A missing sweep can erase either or both
                # past matches. Do not teach that a cold start means clutter.
                reset = torch.rand(len(idx))
                inputs[reset < .35, 13:] = 0
                inputs[reset < .50, 18:] = 0
                inputs[:, 6:11] *= torch.empty_like(inputs[:, 6:11]).uniform_(.8, 1.2)
                inputs[:, 3] += .04*torch.randn(len(idx))
                inputs[:, 1] += .04*torch.randn(len(idx))
                inputs[:, 12] = inputs[:, 1].abs()
                # Adjacent-channel variation is only a training feature
                # augmentation. Sensor pose, real returns and GT stay untouched.
                offset = torch.randint(-1, 2, (len(idx),))
                z = inputs[:, 2] + offset * inputs[:, 0] * .15
                offset = torch.where((z >= .10) & (z <= 2.), offset, 0)
                inputs[:, 2] += offset * inputs[:, 0] * .15
                inputs[:, 4] = (inputs[:, 4] + offset/95.).clamp(0, 1)
            logits = model(inputs)
            loss = F.cross_entropy(logits, y[idx], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            model.eval()
            pred = torch.cat([model(p).argmax(1) for p in vx.split(8192)])
            metrics = scores((vy*3+pred).bincount(minlength=9).view(3,3))
        f = metrics['f1']
        value = .6*f[0]+.2*(f[1]+f[2])
        print(epoch+1, f, flush=True)
        log.append(metrics)
        if value > best:
            best = value
            winner = dict(model=copy.deepcopy(model.state_dict()), gate_hash=meta['gate_hash'],
                          classes=CLASSES, epoch=epoch+1)
    torch.save(winner, out/'points.pt')
    (out/'metrics.json').write_text(json.dumps(dict(best_epoch=winner['epoch'], epochs=log), indent=2))


if __name__ == '__main__':
    main()
