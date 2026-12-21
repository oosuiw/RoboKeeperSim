"""Deterministic point-only input. No labels, tracking or simulator state."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from .common import ROOT, current_geometry_id

CHANNELS = 13
THRESHOLD = .5


def geometry_id():
    h = hashlib.sha256(b'oneshot-hull12-point13-v3')
    h.update(current_geometry_id().encode())
    h.update((Path(ROOT) / 'config/airy_ball_response.npz').read_bytes())
    return h.hexdigest()


def roi(xyz):
    # 12-vertex convex hull from nebula_node_container_rs.launch.py in base_link.
    # The lower edge rises from z=.10 at x=6 to z=.20 at x=.15.
    x, y, z = xyz.T
    eps = 1e-4
    inside = ((x >= .15-eps) & (x <= 8.7+eps) & (np.abs(y) <= 1.5+eps)
              & (z <= 2+eps) & (z >= .1-eps)
              & (z >= .2 - (x-.15)/58.5 - eps*np.hypot(1., 1/58.5)))
    structure = (x <= .41) & (np.abs(y) <= .04) & (z >= .22) & (z <= .32)
    return inside & ~structure


def observe(frame, transform, sensor):
    """Keep every ROI return. Discard padding and misses before the encoder."""
    raw = frame.xyz.reshape(-1, 3)
    # Conservative projection of the entire box into sensor coordinates.
    # Only points in this AABB need the full rigid transform.
    rotation, offset = transform[:3, :3], transform[:3, 3]
    mid = (np.array([4.425, 0, 1.05]) - offset) @ rotation
    size = np.array([4.2752, 1.5002, .9502]) @ np.abs(rotation)
    lo, hi = mid-size, mid+size
    x, y, z = raw.T
    idx = np.flatnonzero((z >= lo[2]) & (z <= hi[2]) & (x >= lo[0]) & (x <= hi[0])
                         & (y >= lo[1]) & (y <= hi[1]))
    xyz = raw[idx] @ rotation.T + offset
    keep = roi(xyz)
    xyz, idx = xyz[keep], idx[keep]
    # One masked dummy point keeps reductions defined on empty frames.
    data = np.zeros((max(1, len(idx)), CHANNELS), np.float32)
    if len(idx):
        data[:, :3] = xyz / [9, 1, 1]
        reference = getattr(frame, 'feature_reference', frame.t_emit)
        data[:, 3] = (frame.timestamp.ravel()[idx] - reference) * 10
        data[:, 4] = frame.ring.ravel()[idx] / 95
        data[:, 5] = 1 if sensor == 'lidar1' else -1
        # Local geometry from neighbours, never from labels or a fitted ball centre.
        dist, near = cKDTree(xyz).query(xyz, k=5, distance_upper_bound=.32)
        delta = xyz[np.minimum(near, len(idx)-1)] - xyz[:, None]
        delta[~np.isfinite(dist)] = 0
        data[:, 6:9] = np.ptp(delta, axis=1) * 5
        data[:, 9:11] = np.minimum(dist[:, [1, 4]], .32) * 5
        data[:, 11] = np.clip((8.4-xyz[:, 0])*3, -3, 3)
        data[:, 12] = np.abs(xyz[:, 1])
    return torch.from_numpy(data), idx
