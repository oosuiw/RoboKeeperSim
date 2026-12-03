#!/usr/bin/env python3
"""Build a portable ray asset from SDK-verified raw firing banks; runtime needs no DB."""
from pathlib import Path
import argparse, hashlib, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rk_sim.airy_geometry import BLOCK_S, load_calibration, ray_table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('firing_bank_dir', type=Path)
    args = ap.parse_args()
    arrays = {}
    for key in ('lidar1', 'lidar2'):
        sensor = load_calibration(key)
        bank_path = args.firing_bank_dir / f'source{key[-1]}_scan0.npz'
        with np.load(bank_path) as bank:
            raw_azimuth = bank['interpolated_azimuth_unwrapped'].reshape(900,96)
            np.testing.assert_array_equal(bank['raw_channel'], np.tile(np.arange(96),900))
            np.testing.assert_array_equal(bank['calibrated_vertical_deg'], sensor['vertical_deg'])
            np.testing.assert_array_equal(bank['calibrated_horizontal_deg'], sensor['horizontal_deg'])
            az, origins, directions, rings = ray_table(sensor, 900, raw_azimuth)
        arrays[f'{key}_source_sha256'] = np.array(hashlib.sha256(bank_path.read_bytes()).hexdigest())
        assert np.allclose(np.linalg.norm(directions, axis=-1), 1.)
        for name, value in dict(dir=directions, origins=origins, azimuth_units=az, ring_order=rings,
                                block_dt_s=BLOCK_S, start_az_deg=-sensor['scan_start_azimuth_units']*.01,
                                omega_deg_s=-.4/BLOCK_S).items():
            arrays[f'{key}_{name}'] = value
    arrays['source'] = np.array('Saved 20261112 DIFOP and SDK normal-mode firing geometry; no observed-XYZ fitting')
    path = ROOT/'config/airy_pattern.npz'
    np.savez_compressed(path, **arrays)
    print(path)


if __name__ == '__main__':
    main()
