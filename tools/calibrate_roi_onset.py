"""Limit positive onset corrections using paired simulation development data."""
import argparse
import json
import math
from pathlib import Path

import torch

from rk_sim.result_paths import new_run
from rl.roi_semantic import KickEvidence, fuse_motion, load_points
from rl.zone_control import file_digest, load_perception
from tools.train_roi_onset import pack, summarize
from tools.train_roi_semantic import files, seeds


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    root = parser.parse_args().model
    torch.set_num_threads(1)
    meta = json.loads((root/'manifest.json').read_text())
    dev = files(list(map(Path, meta['config']['dev'])))
    if set(meta['train_seeds']) & seeds(dev) or sorted(seeds(dev)) != meta['dev_seeds']:
        raise ValueError('Unexpected calibration split')
    prior = load_perception(root/'gate.pt')
    model = load_points(prior, root/'gate.pt', root/'points.pt')
    state = torch.load(root/'onset.pt', map_location='cpu', weights_only=True)
    if state['points_hash'] != file_digest(root/'points.pt'):
        raise ValueError('Incorrect onset checkpoint')
    out = new_run('experiments/학습', 'semantic_calibration')
    print(out, flush=True)
    net = KickEvidence().eval()
    net.load_state_dict(state['model'])
    x, mask, truth, base = pack(dev, model, prior)
    extra = net(x)[0]
    # Two independent signals are required to advance a command. Limit
    # auxiliary evidence to changing prior odds by at most a factor of 9.
    report = {}
    for odds in (1, 2, 3, 5, 9):
        prediction = fuse_motion(base, extra, state['mix'], math.log(odds))
        report[odds] = summarize(prediction, mask, truth)
    best = min(report, key=lambda k: (report[k]['early'], -report[k]['on_time'], k))
    state['max_advance'] = math.log(best)
    torch.save(state, out/'onset.pt')
    metrics = dict(model=str(root), original=summarize(base,mask,truth),
                   unconstrained=summarize(fuse_motion(base,extra,state['mix']), mask, truth),
                   candidates=report, selected=best)
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == '__main__':
    main()
