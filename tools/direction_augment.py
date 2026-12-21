"""Offline perturbations of already recorded ROI returns, without changing the simulator."""
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from rk_sim.airy_geometry import RZ_M
from rk_sim.engine import DEFAULT_MOUNTS
from rl.p2_input import CHANNELS, observe


# Approximate ray origins at the optical centres; recorded XYZ is in base_link.
_ORIGIN = {name: np.asarray(mount['xyz']) +
           Rotation.from_euler('xyz', mount['rpy']).apply([0., 0., RZ_M])
           for name, mount in DEFAULT_MOUNTS.items()}
_IDENTITY = np.eye(4)


def augment_episode(rows, seed, strength=1.0, *, deep=False):
    """Return CPU training rows with seed-reproducible range and dropout variation.

    Labels never drive point generation. moving_count, acquired and target describe
    the original observation and remain supervision even when all returns drop.
    Do not score detection latency against these augmented training labels.
    deep adds experimental asymmetric beam profiles near the distant floor.
    Its spatial window is a stress condition, not a measured sensor correction.
    """
    if not np.isfinite(strength) or strength < 0:
        raise ValueError('strength must be finite and nonnegative')
    if not strength:
        return [dict(row) for row in rows]
    rng = np.random.default_rng(seed)
    # Shared sensor bias and channel error persist through stationary and moving
    # frames. Ranges are additional perturbations, in metres, not calibration.
    bias = rng.uniform(-.006, .006, (2, 1)) + rng.normal(0., .003, (2, 96))
    noise = rng.uniform(.002, .009, 2)
    dropout = rng.uniform(.01, .12, 2)
    bend = rng.uniform(.002, .009, 2)
    if deep:
        # Separate draws make dropout and baseline noise paired with deep=False.
        profile = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        amplitude = profile.uniform(.034, .068, 2)
        slope = profile.uniform(18., 27., 2)
        phase0 = profile.uniform(0., 2*np.pi, 2)
        line_bias = profile.normal(0., .012, (2, 96))
    result = []
    for row in rows:
        raw = row['points'].numpy()
        valid = np.flatnonzero(raw[:, 5] != 0)
        if not len(valid):
            out = dict(row, points=row['points'].new_zeros((1, CHANNELS)))
            for key in ('labels', 'entity', 'stamp_ms'):
                if key in row:
                    out[key] = row[key].new_zeros(0 if key == 'stamp_ms' else 1)
            result.append(out)
            continue
        points = raw[valid]
        sid = int(points[0, 5] < 0)
        name = 'lidar2' if sid else 'lidar1'
        rings = np.rint(points[:, 4] * 95).astype(np.intp)
        xyz = points[:, :3] * [9., 1., 1.]
        ray = xyz - _ORIGIN[name]
        unit = ray / np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1.e-8)
        # A smooth depth variation across a beam stripe. The phase is random
        # per scan and the field never depends on a fitted centre or object ID.
        phase = xyz[:, 1] * rng.uniform(18., 38.) + rng.uniform(0., 2*np.pi)
        shift = bias[sid, rings] + bend[sid] * np.sin(phase)
        shift += rng.normal(0., noise[sid], len(points))
        if deep:
            # Use a continuous field along each beam line, never the detected
            # object's boundaries. Near/far and height tapers prevent jumps.
            x, y, z = xyz.T
            window = np.clip(np.minimum((x-7.8)/.2, (8.7-x)/.15), 0., 1.)
            window *= np.clip((.5-z)/.1, 0., 1.)
            theta = y*slope[sid] + phase0[sid] + .21*rings + profile.normal(0., .15)
            shape = np.sin(theta) + .26*np.sin(2.*theta + .55)
            shift += window * (amplitude[sid]*shape + line_bias[sid, rings])
        xyz += unit * (strength * shift[:, None])
        keep = rng.random(len(points)) >= strength * dropout[sid]
        if rng.random() < strength * .14:
            # A missing return line, sampled independently from the GT.
            keep &= rings != rng.choice(rings)
        ids = valid[keep]
        # Reuse the production ROI and neighbourhood feature encoder. Provide
        # original relative timestamps, never the physical kick time.
        frame = SimpleNamespace(xyz=xyz[keep], timestamp=raw[ids, 3] / 10.,
                                ring=rings[keep], t_emit=0.)
        data, local = observe(frame, _IDENTITY, name)
        ids = torch.from_numpy(ids[local])
        if len(ids):
            data[:, 3:6] = row['points'][ids, 3:6]
        out = dict(row, points=data)
        for key in ('labels', 'entity', 'stamp_ms'):
            if key in row:
                value = row[key]
                out[key] = value[ids] if len(ids) or key == 'stamp_ms' else value.new_zeros(1)
        result.append(out)
    return result
