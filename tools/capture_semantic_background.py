"""Generate independent, sensor-visible clutter. Never touch production scene defaults."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from rk_sim.scene import PROP, box_mesh, cylinder_mesh, merge
from rl.scan_data import samples
from tools.capture_onset_cases import capture, options


def scenery(seq, seed, shots):
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(4):
        height = rng.uniform(.18, 1.28)
        x = rng.uniform(2.9, 8.6)
        y = rng.uniform(.4, 1.42) * (-1 if i % 2 else 1)
        size = rng.uniform(.045, .24)
        mesh = (box_mesh((size, size, height)) if i < 2
                else cylinder_mesh(size/2, height, axis='z'))
        parts.append(seq.e.scene._place(mesh, (x, y, height/2)))
    seq.e.scene._add('semantic_training_background', PROP, merge(*parts))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('out', type=Path)
    args = arg.parse_args()
    torch.set_num_threads(1)
    os.environ['RKSIM_BALL_RESPONSE'] = 'kick_v2'
    for split, first, count in [('train', 905100, 16), ('dev', 905200, 4), ('test', 905300, 6)]:
        d = args.out/split
        d.mkdir(parents=True, exist_ok=False)
        for j in range(count):
            seed = first+j
            case = ('direct','feint','switch','direct')[j%4]
            foot = 'left' if j%2 else 'right'
            for k, (rec, frames) in enumerate(samples(seed, 2, shot_options=options(case, foot),
                                                    prepare=scenery, window_delivery=True)):
                rows = capture(rec, frames)
                n = sum(int((r['entity'] == PROP).sum()) for r in rows)
                if not n:
                    raise RuntimeError('No background reached the ROI')
                f = d/f'{case}_{foot}_{seed}_{k:03d}.pt'
                torch.save(rows, f)
                f.with_suffix('.json').write_text(json.dumps(dict(seed=seed, index=k, case=case,
                    foot=foot, zone=int(rec.gt_zone), ball_response='kick_v2', props=n)))
                print(split, f.name, n, flush=True)


if __name__ == '__main__':
    main()
