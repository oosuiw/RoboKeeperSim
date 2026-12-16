"""Airy SDK channel geometry and wire values, shared by rays and DIFOP output."""
import json
from pathlib import Path

import numpy as np

CALIBRATION = Path(__file__).resolve().parents[1] / 'config/airy_calibration.json'
RXY_M = float(np.hypot(np.float32(.0075), np.float32(.00664)))
RZ_M = float(np.float32(.04532))
BLOCK_S = float(np.float32(np.float32(111.080) / np.float32(1_000_000)))
CHANNEL_US = np.repeat(np.asarray([0., 5.712, 12.376, 19.040, 25.704, 33.320,
                                  41.888, 50.456, 59.024, 70.448, 81.872, 93.296], np.float32), 8)


def load_calibration(key):
    config = json.loads(CALIBRATION.read_text())
    sensor = dict(config['sensors'][str(int(key.removeprefix('lidar')))],
                  scan_start_azimuth_units=config['scan_start_azimuth_units'],
                  block_step_units=config['block_step_units'])
    for name in ('vertical_deg', 'horizontal_deg'):
        values = np.asarray(sensor[name], float)
        if (values.shape != (96,) or not np.isfinite(values).all()
                or not np.allclose(values * 100, np.rint(values * 100), rtol=0., atol=1e-7)):
            raise ValueError('Airy calibration requires 96 finite 0.01-degree channel angles')
    if len(bytes.fromhex(sensor['serial_hex'])) != 6 or sensor['return_mode'] not in (0, 1, 2):
        raise ValueError('Invalid Airy serial or return mode')
    return sensor


def ray_table(sensor, n_blocks, azimuth_units=None):
    # The SDK interpolates each 8-channel group, then truncates to angle ticks.
    interpolation = (np.float32(40) * (CHANNEL_US / np.float32(111.080))).astype(np.int64)
    if azimuth_units is None:
        azimuth = ((sensor['scan_start_azimuth_units'] + sensor['block_step_units'] * np.arange(n_blocks)[:, None]) % 36000
                   + interpolation[None, :]).astype(np.int64)
    else:
        azimuth = np.asarray(azimuth_units)
        if (azimuth.shape != (n_blocks, 96) or azimuth.dtype.kind not in 'iu'
                or (azimuth < 0).any() or (azimuth >= 36040).any()):
            raise ValueError('Expected aligned SDK raw azimuth ticks, shape (blocks,96)')
    vertical, horizontal = np.deg2rad([sensor['vertical_deg'], sensor['horizontal_deg']])
    raw = np.deg2rad(azimuth * .01)
    angle = raw + horizontal[None, :]
    origins = np.stack((RXY_M * np.cos(raw), -RXY_M * np.sin(raw), np.full_like(raw, RZ_M)), -1)
    directions = np.stack((np.cos(vertical) * np.cos(angle), -np.cos(vertical) * np.sin(angle),
                           np.broadcast_to(np.sin(vertical), angle.shape)), -1)
    ticks = np.rint(np.asarray(sensor['vertical_deg']) * 100).astype(int)
    rings = (ticks[:, None] > ticks[None, :]).sum(axis=1).astype(np.uint16)
    return azimuth, origins, directions, rings


def sdk_angles(azimuth_units, sensor, channels=None):
    """Float32 SDK angles are invariant across full sweeps of the same sensor."""
    raw_ticks = np.asarray(azimuth_units, dtype=np.int64)
    vertical_ticks = np.rint(np.asarray(sensor['vertical_deg']) * 100).astype(np.int64)
    horizontal_ticks = np.rint(np.asarray(sensor['horizontal_deg']) * 100).astype(np.int64)
    if channels is not None:
        channels = np.asarray(channels)
        if channels.dtype.kind not in 'iu' or (channels < 0).any() or (channels >= 96).any():
            raise ValueError('Invalid raw Airy channel index')
        vertical_ticks, horizontal_ticks = vertical_ticks[channels], horizontal_ticks[channels]
    raw = raw_ticks * .01 * np.pi / 180
    vertical = vertical_ticks * .01 * np.pi / 180
    final_angle = (raw_ticks + horizontal_ticks) * .01 * np.pi / 180
    cs = lambda value: np.cos(value).astype(np.float32)
    sn = lambda value: np.sin(value).astype(np.float32)
    return cs(vertical), sn(vertical), cs(final_angle), sn(final_angle), cs(raw), sn(raw)


def sdk_points(distance, azimuth_units, sensor, channels=None, *, angles=None):
    """Report quantized SDK XYZ; ray distance is measured from the optical origin."""
    distance = np.asarray(distance, dtype=np.float64)
    valid = np.isfinite(distance) & (distance >= .2) & (distance <= float(np.float32(81.915)))
    codes = np.rint(np.where(valid, distance, 0.) / .005)
    distance = codes.astype(np.float32) * np.float32(.005)
    cv, sv, ca, sa, cr, sr = angles if angles is not None else sdk_angles(azimuth_units, sensor, channels)
    xyz = np.stack((distance * cv * ca + np.float32(RXY_M) * cr,
                    -distance * cv * sa - np.float32(RXY_M) * sr,
                    distance * sv + np.float32(RZ_M)), -1)
    valid &= (distance >= np.float32(.2)) & (codes <= 16383)
    return np.where(valid[..., None], xyz, np.nan).astype(np.float32), distance, valid


def difop_packet(sensor, seconds):
    if not np.isfinite(seconds) or seconds < 0:
        raise ValueError('DIFOP time must be finite and nonnegative')
    sec = int(seconds)
    packet = bytearray(1248)
    packet[:8] = bytes.fromhex('a5ff005a11115555')
    packet[8:10] = (600).to_bytes(2, 'big')
    packet[34:36] = (36000).to_bytes(2, 'big')
    packet[292:298] = bytes.fromhex(sensor['serial_hex'])
    packet[300] = sensor['return_mode']
    packet[301:303] = b'\x01\x01'
    packet[303:309] = sec.to_bytes(6, 'big')
    packet[309:313] = int((seconds - sec) * 1e6).to_bytes(4, 'big')
    for offset, name in ((468, 'vertical_deg'), (756, 'horizontal_deg')):
        for channel, value in enumerate(sensor[name]):
            ticks = int(round(value * 100))
            start = offset + channel * 3
            packet[start:start + 3] = bytes([int(ticks < 0)]) + abs(ticks).to_bytes(2, 'big')
    packet[1246:1248] = b'\x0f\xf0'
    return packet
