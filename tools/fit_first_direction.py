"""Supervise three shared-input direction readouts, preserving the motion detector.

Use --source with a single trained DirectionHead. Keep development and final
evaluation shots out of --train. The physical crossing zone and onset count
are labels only, never inference features. Each .pt file contains one shot.
"""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rl.direction import DirectionHead
from rl.p2 import Trainer, VERSION
from tools.fit_direction import encode
from tools.fit_early_zones import mirror, zone_costs


def side_loss(scores, targets):
    # Preserve the opposite-side penalty across the adjacent zones 6 and 7.
    halves = scores.reshape(-1, 2, 6).logsumexp(-1)
    return F.cross_entropy(halves, targets // 6, reduction='none')


def examples(net, head, paths):
    episodes, sparse, direct, original = [], [], [], []
    for path in paths:
        rows = torch.load(path, map_location='cpu', weights_only=True)
        first = next((i for i, row in enumerate(rows) if row['moving_count']), None)
        if first is None:
            raise ValueError(f'Missing first moving point in {path}')
        meta = path.with_suffix('.json')
        normal = not meta.exists() or json.loads(meta.read_text()).get('case') == 'direct'
        size = len(rows) - first
        for real, sample in ((True, rows), (False, mirror(rows))):
            episodes.append(sample)
            sparse.extend([rows[first]['moving_count'] <= 2] * size)
            direct.extend([normal] * size)
            original.extend([real] * size)
    return (*encode(net, head, episodes), torch.tensor(sparse), torch.tensor(direct),
            torch.tensor(original))


def fit(head, data, epochs, warm):
    x, base, y, step, sparse, direct, original = data
    first = step == 0
    head.requires_grad_(True)
    if warm:
        # Preserve later predictions while learning the correct half at onset.
        weight = (1 + 8. * first + 2. * (step == 1)) * (1 + .4 * direct)
        weight *= (1 - .55 * (first & sparse)) * (1 - .42 * ~original)
        prior = head(x, base).detach().softmax(-1)
        opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.015)
    else:
        base = torch.zeros_like(base)
        weight = (1 + 6. * first + 1.5 * (step == 1)) * torch.where(sparse, .35, 1.)
        opt = torch.optim.AdamW(head.parameters(), lr=.006)
    for _ in range(epochs):
        opt.zero_grad()
        scores = head(x, base)
        costs = zone_costs(scores, y, step, partial=not warm)
        costs = costs + (.6 if warm else .25) * first * side_loss(scores, y)
        loss = (costs * weight).mean()
        if warm:
            stable = F.kl_div(scores.log_softmax(1), prior, reduction='none').sum(1)
            loss += .85 * ((step >= 2) * stable).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 3. if warm else 5., error_if_nonfinite=True)
        opt.step()
    return head.model


def run(source, out, train, epochs=240, warm_epochs=5):
    if not train or min(epochs, warm_epochs) < 1:
        raise ValueError('Need training shots and positive epoch counts')
    if out.resolve() in {p.resolve() for p in [source, *train]}:
        raise ValueError('Use a separate output checkpoint')
    hashes = [sha256(p.read_bytes()).hexdigest() for p in train]
    if len(set(hashes)) != len(train):
        raise ValueError('Duplicate training shot')
    state = torch.load(source, weights_only=True, map_location='cpu')
    if state['version'] != VERSION or 'optimizer' in state:
        raise ValueError('Use a current supervised checkpoint')
    with tempfile.TemporaryDirectory() as temp:
        trainer = Trainer(temp, evaluate=True, checkpoint=source, write_log=False)
        net = trainer.net
        trainer.close()
    if not hasattr(net, 'direction') or len(net.direction.extra):
        raise ValueError('Need a single direction readout to start')
    initial = net.direction
    del net.direction
    data = examples(net, initial, train)
    result = DirectionHead(members=3)
    result.model = fit(copy.deepcopy(initial), data, warm_epochs, True)
    seeds = (0, 19)
    for i, seed in enumerate(seeds):
        torch.manual_seed(seed)
        result.extra[i] = fit(DirectionHead(), data, epochs, False)
    net.direction = result
    state['model'] = net.state_dict()
    stats = dict(training_shots=len(train), seeds=list(seeds), epochs=epochs, warm_epochs=warm_epochs,
                 source_sha256=sha256(source.read_bytes()).hexdigest(),
                 captures_sha256=sha256(''.join(hashes).encode()).hexdigest())
    state['supervised_ordinary_ensemble'] = stats
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        tmp = Path(staging) / 'warm.pt'
        torch.save(state, tmp)
        tmp.replace(out)
    return stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--train', type=Path, nargs='+', required=True)
    parser.add_argument('--epochs', type=int, default=240)
    parser.add_argument('--warm-epochs', type=int, default=5)
    torch.set_num_threads(1)
    args = parser.parse_args()
    args.out = output_path(args.out, 'fit_first_direction', 'warm.pt', group='experiments/학습')
    print(json.dumps(run(**vars(args)), indent=2))
