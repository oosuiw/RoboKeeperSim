"""Freeze ROI perception, sensor-clock motion detection and the private P2 prediction."""
import argparse
import json
from pathlib import Path

import torch

from rl.ball_presence import scan_features, spatial
from rl.observed_zone import ObservedZoneStream
from rl.zone_control import file_digest, observation
from rl.zone_detail import selected_detail


def fingerprints(bundle):
    expected = json.loads((bundle / 'manifest.json').read_text())['models']
    hashes = {name: file_digest(bundle / name) for name in ('observer.pt', 'gate.pt', 'policy.pt')}
    if any(sha != expected[name]['sha256'] for name, sha in hashes.items()):
        raise ValueError('Unexpected supervised model in bundle')
    return hashes


def sensor_frames(rows):
    """Match the normalized beam-time reference of the 100 degree ROI consumer."""
    previous = None
    for row in rows:
        t0 = row['start_ms']
        stamp = round(t0 * 1e6)
        if previous is not None and stamp <= previous:
            raise ValueError('Unordered sensor headers')
        points = row['points'].clone()
        live = points[:, 5] != 0
        points[live, 3] = ((row['stamp_ms'] - t0 - 117.) * .01).float()
        yield stamp, points
        previous = stamp


@torch.no_grad()
def encode(stream, rows):
    # The networks are causal. Evaluate all frames in one pass per scene.
    history, frames, previous = (), [], None
    for stamp, points in sensor_frames(rows):
        dt = .05 if previous is None else (stamp - previous) / 1e9
        x, history = spatial(points, history, dt)
        frames.append(x)
        previous = stamp
    counts = [len(f) for f in frames]
    n = len(frames)
    ids = torch.arange(n).repeat_interleave(torch.tensor(counts))
    x = torch.cat(frames)
    model = stream.observer
    q = model.classify(x, ids, n)
    logits = model.motion(scan_features(x, q, ids, n)[None])[0][0]
    point_cut, seen_cut, start_cut = model.thresholds

    def peak(v):
        return torch.zeros(n).scatter_reduce_(0, ids, v.float(), reduce='amax')

    seen = (peak(q[:, 0] * (x[:, 5] != 0)) >= point_cut) & (
        logits[:, 0] >= torch.where(peak(x[:, 17]) > 0, seen_cut, model.cold_cut))
    start = seen & (logits[:, 1] >= start_cut)
    if model.adaptive:
        start &= torch.nn.functional.pad(seen, (4, 0)).unfold(0, 4, 1)[:-1].any(1)
    p2 = int(start.nonzero()[0, 0]) if start.any() else n
    head = stream.direction
    keep = head.select(x, ids, n)
    moments = head.summarize(x, keep, ids, n)
    features = head.features(moments[None])[0][0]
    detail = selected_detail([f[k, :6] for f, k in zip(frames, keep.split(counts))])
    hidden = -1
    if p2 < n:
        obs = observation(torch.cat((features[p2], detail[p2]))[None], torch.tensor([-1]))
        hidden = int(stream.actor(obs).argmax(-1).item())
    # Ground truth enters only after all inputs and the decision time are fixed.
    first = next((i for i, r in enumerate(rows) if r['moving_count']), n)
    if first + 1 >= n:
        raise ValueError('Expected a kick with a P3 command opportunity')
    return dict(features=features, detail=detail, p2=hidden, start=min(n, p2+1),
                first=first+1, target=int(rows[first]['target']))


def prepare(bundle, root, dest, splits):
    hashes = fingerprints(bundle)
    stream = ObservedZoneStream(bundle/'observer.pt', bundle/'gate.pt', bundle/'policy.pt')
    episodes = []
    for split in splits:
        paths = sorted((root/split/'kick_v2').glob('*.pt'))
        if not paths:
            raise ValueError(f'No captures for {split}')
        for j, path in enumerate(paths):
            meta = json.loads(path.with_suffix('.json').read_text())
            rows = torch.load(path, map_location='cpu', weights_only=True)
            shot = encode(stream, rows)
            if meta['ball_response'] != 'kick_v2' or meta['zone'] != shot['target'] + 1:
                raise ValueError(f'Inconsistent crossing or sensor: {path}')
            shot.update(file=str(path), shot_id=(meta['seed'], meta['index']), sha256=file_digest(path))
            episodes.append(shot)
            if j % 100 == 0:
                print(split, j, '/', len(paths), flush=True)
    tmp = dest.with_suffix('.tmp')
    torch.save(dict(bundle=hashes, episodes=episodes, format='p3-sensor-v1'), tmp)
    tmp.replace(dest)
    print(dest, len(episodes), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle', type=Path)
    p.add_argument('sweeps', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('splits', nargs='+')
    args = p.parse_args()
    torch.set_num_threads(1)
    prepare(args.bundle, args.sweeps, args.dest, args.splits)
