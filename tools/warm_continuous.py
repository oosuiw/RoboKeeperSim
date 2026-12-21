#!/usr/bin/env python3
"""Calibrate motion onset offline, keeping the zone predictor unchanged."""
import argparse
import hashlib
from pathlib import Path
import sys
import shutil
import tempfile

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import model_dir, previous_warm
from rl.p2 import Policy
from rl.p2_input import geometry_id, observe


@torch.no_grad()
def examples(net, rec, frames):
    """Return hidden states and onset targets, varying the length of the waiting period."""
    clouds = []
    onset = None
    for t, key, transform, frame in frames:
        if t >= rec.t_cross:
            break
        points, idx = observe(frame, transform, key)
        # Simulator labels never enter pool() or the recurrent state.
        if onset is None:
            labels = frame.entity.ravel()[idx]
            stamp = frame.timestamp.ravel()[idx]
            if ((labels == 6) & (stamp > rec.t_launch) & (stamp <= t)).any():
                onset = len(clouds)
        clouds.append(points)
    if not clouds:
        return
    index = torch.arange(len(clouds)).repeat_interleave(torch.tensor(list(map(len, clouds))))
    x, _ = net.pool(torch.cat(clouds), index, len(clouds))
    k = len(x) if onset is None else onset
    # Replay shorter and longer pre-motion prefixes. Never duplicate flight scans.
    prefix, tail = x[:k//2], x[k:]
    for ready in (x[:k], torch.cat([prefix, x[:k]]), x[k//2:k],
                  torch.cat([prefix.repeat(4, 1), x[:k]]), x[max(0, k-2):k]):
        states, _ = net.memory(torch.cat([ready, tail])[None])
        yield states[0], torch.arange(states.size(1)) >= len(ready)


def fit(records, source, output, provenance):
    """Create a v4 warm start without carrying the previous optimizer into training."""
    torch.set_num_threads(1)
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError('Choose a different output from the source checkpoint')
    saved = torch.load(source, map_location='cpu', weights_only=True)
    if saved.get('version') != 3 or saved.get('geometry') != geometry_id():
        raise ValueError('Expected a compatible v3 point-policy checkpoint')
    net = Policy()
    net.load_state_dict(saved['model'])
    net.eval().requires_grad_(False)
    data = []
    shots = 0
    for rec, frames in records:
        data.extend(examples(net, rec, frames))
        shots += 1
    if not data:
        raise ValueError('No scans for calibration')
    states, targets = (torch.cat(field).double() for field in zip(*data))
    if targets.min() == targets.max():
        raise ValueError('Calibration needs both stationary and moving observations')

    head = net.commit.double().requires_grad_(True)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    opt = torch.optim.LBFGS(head.parameters(), max_iter=120, line_search_fn='strong_wolfe',
                            tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        # False alarms before first motion cost twice as much as late scans.
        loss = F.binary_cross_entropy_with_logits(head(states).flatten(), targets, weight=2.-targets)
        loss = loss + 1e-4 * head.weight.square().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite onset loss')
        loss.backward()
        return loss

    opt.step(closure)
    head.float()
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.tmp')
    torch.save(dict(version=4, geometry=geometry_id(), model=net.state_dict(),
                    source_shots=int(saved['shots']), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    calibration_shots=shots, provenance=provenance), tmp)
    tmp.replace(output)
    print(f'{shots} shots, {len(targets)} augmented scans, commit head only → {output}')
    return net


def motion_episode(rec, frames):
    """Build a training-only onset target after projecting every point into the ROI."""
    episode = []
    moving = False
    for t, key, transform, frame in frames:
        if t >= rec.t_cross:
            break
        points, idx = observe(frame, transform, key)
        timestamps = frame.timestamp.ravel()[idx]
        hits = (frame.hit.ravel()[idx] & (frame.entity.ravel()[idx] == 6)
                & (timestamps > rec.t_launch) & (timestamps <= t))
        moving = moving or bool(hits.any())
        episode.append(dict(points=points, moving_count=int(hits.sum()), target=0 if moving else -1))
    return episode


def fit_continuous(episodes, source, output, provenance, *, prior=None):
    """Export a v7 warm start without carrying over optimizer or validation state."""
    from rl.p2 import Trainer, VERSION, calibrate_onset

    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ValueError('Choose a different output from the source checkpoint')
    with tempfile.TemporaryDirectory() as d:
        warm = Path(d) / 'warm.pt'
        shutil.copyfile(source, warm)
        trainer = Trainer(d)
        try:
            if prior is not None:
                from rl.motion import MotionMixture
                with tempfile.TemporaryDirectory() as other:
                    previous = Trainer(other, evaluate=True, checkpoint=prior, write_log=False)
                    old = previous.net.onset
                    previous.close()
                # Both heads consume the same frozen encoder and recurrent state.
                for key, value in old.state_dict().items():
                    if not key.startswith('motion.') and not torch.equal(
                            value, trainer.net.onset.state_dict()[key]):
                        raise ValueError('Onset heads need the same point encoder and GRU')
                if hasattr(old.motion, 'mixture'):
                    raise ValueError('Use a single onset head for the reference')
                trainer.net.onset.motion.mixture = MotionMixture(old.motion)
                provenance = dict(provenance, prior_sha256=hashlib.sha256(Path(prior).read_bytes()).hexdigest())
            episodes = list(episodes)
            loss = calibrate_onset(trainer.net, episodes)
            output.parent.mkdir(parents=True, exist_ok=True)
            tmp = output.with_suffix('.tmp')
            torch.save(dict(version=VERSION, geometry=geometry_id(), model=trainer.net.state_dict(),
                            source_shots=trainer.source_shots, calibration_shots=len(episodes),
                            source_sha256=hashlib.sha256(warm.read_bytes()).hexdigest(),
                            calibration_loss=loss, provenance=provenance), tmp)
            tmp.replace(output)
            return loss
        finally:
            trainer.close()


if __name__ == '__main__':
    from rl.scan_data import samples

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=previous_warm())
    parser.add_argument('--prior', type=Path, help='Use an additional compatible frozen point onset head')
    parser.add_argument('--out', type=Path, default=model_dir() / 'warm.pt')
    parser.add_argument('--seed', type=int, default=31001)
    parser.add_argument('--shots', type=int, default=120)
    args = parser.parse_args()
    records = samples(args.seed, args.shots)
    provenance = dict(seed=args.seed, shots=args.shots)
    if torch.load(args.source, weights_only=True, map_location='cpu').get('version') == 3:
        fit(records, args.source, args.out, provenance)
    else:
        loss = fit_continuous((motion_episode(*record) for record in records),
                              args.source, args.out, provenance, prior=args.prior)
        print(f'{args.shots} shots, motion loss {loss:.5f} → {args.out}')
