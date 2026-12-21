"""Encode immutable sensor streams for small PPO / QR-SAC comparisons."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl.zone_control import encode_files, file_digest, load_perception
from rk_sim.result_paths import output_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('warm', type=Path)
    p.add_argument('manifest', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--detail', action='store_true', help='Also store causal shape and time offsets')
    args = p.parse_args()
    torch.set_num_threads(1)
    paths = [Path(s.strip()).expanduser().resolve() for s in args.manifest.read_text().splitlines() if s.strip()]
    if not paths or len(set(paths)) != len(paths):
        p.error('Provide distinct capture paths')
    out = output_path(args.out, 'zone_replay', 'encoded.pt', group='experiments/학습')
    if out.exists():
        raise FileExistsError(out)
    net = load_perception(args.warm)
    data = []
    for i in range(0, len(paths), 16):
        data.extend(encode_files(net, paths[i:i+16], detail=args.detail))
        print(len(data), '/', len(paths), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as f:
        torch.save(dict(source=file_digest(args.warm), episodes=data), f)


if __name__ == '__main__':
    main()
