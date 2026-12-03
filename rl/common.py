"""Shared crop geometry for range-image generation and perception; old assets stay readable."""
import hashlib
import os
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERN = os.path.join(ROOT, 'config', 'airy_pattern.npz')
N_COLS, N_ROWS = 448, 48
SENSORS = ('lidar1', 'lidar2')
LEGACY_GEOMETRY = 'legacy_xyz_v1'
LEGACY_CROP_NPZ = os.path.join(ROOT, 'rl', 'crop_index.npz')
CROP_NPZ = os.path.join(ROOT, 'rl', 'crop_index_sdk.npz')


def current_geometry_id():
    digest = hashlib.sha256(b'sdk_xyz_5mm_v1:crop48x448:uint32_mm')
    for name in ('config/airy_pattern.npz', 'config/airy_calibration.json', 'config/sim_dual_lidar_calibration.yaml'):
        digest.update((Path(ROOT)/name).read_bytes())
    return 'sdk_' + digest.hexdigest()


def crop_index(pattern_npz=PATTERN):
    """Return each sensor's selected raw columns, directions and optical origins."""
    from rk_sim import airy
    out = {}
    for key in SENSORS:
        p = airy.AiryPattern(pattern_npz, key)
        az = np.degrees(np.arctan2(p.dir[..., 1], p.dir[..., 0]))
        baz = np.nanmedian(az, 1)
        cand = np.where(np.abs(baz) < 90)[0]
        cand = cand[np.argsort(np.abs(baz[cand]))][:N_COLS]
        blocks = cand[np.argsort(-baz[cand])]
        rel = np.nanmedian(np.degrees(p.elev), 0)
        rings = np.argsort(rel)[:N_ROWS][::-1]
        select = np.ix_(blocks, rings)
        out[key] = dict(blocks=blocks.astype(np.int32), rings=rings.astype(np.int32),
                        dirs=p.dir[select].transpose(1, 0, 2).astype(np.float32),
                        origins=p.origins[select].transpose(1, 0, 2).astype(np.float32),
                        azimuth_units=p.azimuth_units[select].T,
                        az=baz[blocks].astype(np.float32), elev=rel[rings].astype(np.float32))
    return out


def save_crop_index(fn=CROP_NPZ):
    """Export SDK crop geometry without overwriting the historical crop asset."""
    if Path(fn).resolve() == Path(LEGACY_CROP_NPZ).resolve():
        raise ValueError('Keep the historical crop_index.npz; write the SDK geometry to a separate file')
    from rk_sim import airy
    from rk_sim.engine import DEFAULT_MOUNTS
    d = dict(geometry_id=current_geometry_id())
    for key, ci in crop_index().items():
        p = airy.AiryPattern(PATTERN, key)
        m = DEFAULT_MOUNTS[key]
        d.update({f'{key}_{name}': value for name, value in ci.items()})
        d[f'{key}_block_t'] = p.block_times()[ci['blocks']]
        d[f'{key}_T'] = airy.pose_xyz_rpy(m['xyz'], m['rpy'])
    np.savez_compressed(fn, **d)
    return fn


def load_crop_index(fn=None, geometry_id=None):
    from rk_sim.airy_geometry import load_calibration
    geometry_id = current_geometry_id() if geometry_id is None else geometry_id
    if geometry_id not in (LEGACY_GEOMETRY, current_geometry_id()):
        raise ValueError('Unknown or stale beam geometry; use the matching simulator version and crop asset')
    fn = fn or (LEGACY_CROP_NPZ if geometry_id == LEGACY_GEOMETRY else CROP_NPZ)
    out = {}
    with np.load(fn) as z:
        stored = str(z['geometry_id']) if 'geometry_id' in z else LEGACY_GEOMETRY
        if stored != geometry_id:
            raise ValueError('Crop geometry mismatch; regenerate rl/crop_index_sdk.npz with save_crop_index()')
        for key in SENSORS:
            ci = {name: z[f'{key}_{name}'] for name in ('blocks', 'rings', 'dirs', 'block_t', 'T')}
            ci['geometry_id'] = geometry_id
            if geometry_id == LEGACY_GEOMETRY:
                ci['origins'] = np.zeros_like(ci['dirs'])
            else:
                ci.update(origins=z[f'{key}_origins'], azimuth_units=z[f'{key}_azimuth_units'],
                          calibration=load_calibration(key))
            out[key] = ci
    return out


def frame_points(dist, sensor, ci):
    """Stored millimetres → SDK surface XYZ in base_link; retain legacy reconstruction."""
    if dist.shape != (N_ROWS, N_COLS) or not np.isfinite(dist).all() or (dist < 0).any():
        raise ValueError('Expected finite nonnegative range image (48,448) in millimetres')
    if sensor not in (0, 1):
        raise ValueError('Sensor must be 0 or 1')
    c = ci[SENSORS[sensor]]
    r = dist.astype(np.float32) / 1000.
    mask = dist > 0
    if c['geometry_id'] == LEGACY_GEOMETRY:
        points = c['dirs'] * r[..., None]
    else:
        from rk_sim.airy_geometry import sdk_points
        points, _, valid = sdk_points(r, c['azimuth_units'], c['calibration'], channels=c['rings'][:, None])
        mask &= valid
    points = points @ c['T'][:3, :3].astype(np.float32).T + c['T'][:3, 3].astype(np.float32)
    points[~mask] = 0.
    return points, mask
