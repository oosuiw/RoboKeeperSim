#!/usr/bin/env python3
"""Fit a paired timing profile from exported LidarFrameInfo CSV, offline only.

Required columns: session,sensor,sensor_stamp,receipt_stamp,publish_stamp.
Times are seconds. Session boundaries are never treated as sensor periods.
Raw-cloud dimensions/dropouts, ring firing, and driver-only latency cannot be
inferred from these rows. The generated profile labels those limits explicitly.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path


def summary(values):
    a = np.asarray(values, dtype=float)
    return dict(n=int(a.size), mean=float(a.mean()), sd=float(a.std()),
                min=float(a.min()), max=float(a.max()))


def fit_profile(rows, profile_name='recent_20261201', source=None):
    groups = {}
    for row in rows:
        key = (str(row['session']), f"lidar{int(row['sensor'])}")
        point = tuple(float(row[name]) for name in ('sensor_stamp', 'receipt_stamp', 'publish_stamp'))
        if not np.isfinite(point).all():
            raise ValueError(f'Non-finite timestamp in {key}')
        groups.setdefault(key, []).append(point)
    if not groups:
        raise ValueError('No frame-info rows')
    samples, sessions, periods, slopes, phases = {}, {}, [], [], []
    for (session, sensor), points in sorted(groups.items()):
        a = np.asarray(points)
        hdr, receipt, publish = a.T
        if len(hdr) < 3 or np.any(np.diff(hdr) <= 0):
            raise ValueError(f'Need >=3 strictly increasing sensor headers in {(session, sensor)}')
        if np.any(receipt < hdr) or np.any(publish < receipt):
            raise ValueError(f'Negative receipt/publish delay in {(session, sensor)}')
        idx = np.arange(len(hdr), dtype=float)
        relative = hdr - hdr[0]  # fit small values, not Unix epoch, to retain precision
        slope, intercept = np.polyfit(idx, relative, 1)
        residual = relative - (slope * idx + intercept)
        residual -= residual.mean()
        delta = np.diff(hdr)
        delay = receipt - hdr
        start = len(samples.setdefault(sensor, []))
        samples[sensor].extend(np.column_stack((residual, delay)).tolist())
        entry = dict(n=len(hdr), fitted_period_s=float(slope), period_s=summary(delta),
                     header_residual_s=summary(residual), receipt_minus_header_s=summary(delay),
                     publish_minus_receipt_s=summary(publish-receipt),
                     sample_span=[start, len(samples[sensor])])
        sessions.setdefault(session, {})[sensor] = entry
        slopes.append((float(slope), len(hdr)-1))
        periods.extend(delta)
    period = float(np.average([s for s, _ in slopes], weights=[n for _, n in slopes]))
    for session in sorted(sessions):
        h = {sensor: np.asarray(points)[:, 0] for (sess, sensor), points in groups.items() if sess == session}
        if 'lidar1' in h and 'lidar2' in h:
            local = np.array([(t-h['lidar1'][np.argmin(abs(h['lidar1']-t))]) % period for t in h['lidar2']])
            phases.extend(local)
            sessions[session]['phase_lidar2_minus_lidar1_s'] = summary(local)
    if not phases:
        raise ValueError('Need paired sensors within at least one session to fit phase')
    delays = {key: summary(np.asarray(value)[:, 1]) for key, value in samples.items()}
    jitter = np.concatenate([np.asarray(value)[:, 0] for value in samples.values()])
    return dict(
        profile_name=profile_name,
        schema_version=2,
        period_s=period,
        period_jitter_sd_s=float(jitter.std()),
        phase_s=float(np.mean(phases)),
        block_dt_s=111.1031e-6,
        publish_delay_reference='sensor_header_to_interleaver_receipt',
        publish_delay_s=delays,
        frame_sample_columns=['header_residual_s', 'receipt_minus_header_s'],
        frame_samples_s=samples,
        drop_head=dict(every_n_frames=0, blocks=41, blocks_jitter=[-2, 0], header_shift_prob=0.0),
        drop_tail_prob=0.0,
        ring_group_size=8,
        ring_group_offset_us=[0.0, 5.72, 12.4, 19.07, 25.75, 33.38, 41.96, 50.54, 59.13, 70.33, 81.78, 93.22],
        evidence=dict(
            source=source or {}, rows=sum(len(x) for x in samples.values()),
            sessions=sessions, pooled_within_session_period_s=summary(periods),
            pooled_phase_s=summary(phases),
            time_domain='sensor_stamp/receipt_stamp/publish_stamp seconds from LidarFrameInfo; no cross-session deltas',
            raw_cloud_dropout=dict(status='unknown', model_policy='omitted',
                explanation='No raw cloud in this source. Zero configured dropout is an unmeasured modeling assumption, not evidence of no packet loss.'),
            ring_and_block_timing=dict(status='borrowed_historical_assumption', source_profile='historical_20261110',
                explanation='FrameInfo cannot measure per-point ring offsets or block duration.'),
            sampling='Independent frame bootstrap of paired header residual and header-to-receipt delay per sensor; temporal serial correlation and per-session drift not reproduced.',
            latency='Simulator emits after measured header-to-interleaver-receipt interval; actual driver/DDS/recorder costs were not separated. Simulator-to-interleaver delivery adds host-dependent overhead.',
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--name', default='recent_20261201')
    args = parser.parse_args()
    raw = args.csv.read_bytes()
    with args.csv.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    profile = fit_profile(rows, args.name, source=dict(filename=args.csv.name, sha256=hashlib.sha256(raw).hexdigest(),
        note='Export of saved shot bags; source sessions and per-session sample spans below.'))
    args.out = output_path(args.out, 'timing_profile', 'profile.json', group='sim2real')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(profile=profile['profile_name'], rows=profile['evidence']['rows'],
                         period_s=profile['period_s'], phase_s=profile['phase_s'], out=str(args.out)), ensure_ascii=False))


if __name__ == '__main__':
    main()
