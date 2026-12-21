"""Capture paired, model-free Airy GPU sweeps. No training, motor commands or ROS."""
import argparse
import json
import time

import numpy as np

from rk_sim.ball import DEFAULT_BALL_RADIUS
from rk_sim.result_paths import new_run
from rk_sim.runner import DEFAULT_COND, merge_cond, make_engine
from rk_sim.scene import BALL

MODES = ('raycast', 'empirical', 'kick_v2', 'kick_v3')


def launch_parameters(rng, shot):
    """Same launch schedule for the GPU and the sensor-only replay."""
    p = np.array([rng.uniform(8.45, 8.55), rng.uniform(-.10, .10), DEFAULT_BALL_RADIUS])
    v = np.array([-rng.uniform(15., 30.), rng.uniform(-3., 3.), rng.uniform(2., 6.)])
    delay = rng.uniform(.0002, .010) if shot % 4 < 2 else rng.uniform(.010, .049)
    return p, v, delay


def capture(mode, shots, seed, window, chunk=15):
    c = merge_cond(DEFAULT_COND, dict(
        sensor=dict(ball_response=mode, chunk=chunk, timing=False, window_delivery=window),
        shot=dict(kicker=False), scene=dict(ball_radius=DEFAULT_BALL_RADIUS),
        keeper=dict(source='none'), ros=dict(enabled=False)))
    rng = np.random.default_rng(seed)
    engine = make_engine(c, seed=seed)
    frames = []
    try:
        assert engine.response_mode == mode and all(s.core is not None for s in engine.sensors.values())
        for _ in range(6):
            engine.step_to_next_frame()
        for shot in range(shots):
            p, v, delay = launch_parameters(rng, shot)
            engine.place_ball(p)
            # Balance the two sensors. Half the trials oversample the first 10 ms.
            key = 'lidar1' if shot % 2 == 0 else 'lidar2'
            sensor = engine.sensors[key]
            local = (p-sensor.T_bs[:3, 3]) @ sensor.T_bs[:3, :3]
            block = np.argmax(sensor.p.dir[:, 2] @ local)
            launch = engine.next_frame[key] + 2 * engine.period + sensor.block_times[block] - delay
            engine.launch_ball(p, v, t0=launch)
            for index in range(10):
                start = time.perf_counter()
                name, f = engine.step_to_next_frame()
                wall = time.perf_counter() - start
                s = engine.sensors[name]
                ids = np.flatnonzero(f.entity == BALL)
                times = f.timestamp.ravel()[ids] - launch
                xyz = f.xyz.reshape(-1, 3)[ids] @ s.T_bs[:3, :3].T + s.T_bs[:3, 3]
                # Use a common, mode-independent acquisition clock even for zero returns.
                b = np.argmax(s.p.dir[:, 2] @ ((p - s.T_bs[:3, 3]) @ s.T_bs[:3, :3]))
                t = float(f.timestamp[b, 2] - launch)
                frames.append(dict(shot=shot, index=index, sensor=s.sensor_id, ms=1000*t,
                                   launch=launch, stamp=float(f.t_start), emit=float(f.t_emit),
                                   wall_ms=wall*1000, x_ref=float(p[0] + v[0]*max(t, 0)),
                                   xyz=xyz.tolist(), slots=ids.tolist(), times_ms=(times*1000).tolist(),
                                   distances=f.distance.ravel()[ids].tolist()))
    finally:
        engine.destroy()
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--shots', type=int, default=48)
    ap.add_argument('--seed', type=int, default=91513)
    ap.add_argument('--mode', choices=MODES, action='append')
    ap.add_argument('--chunk', type=int, choices=(15, 30, 60), default=15)
    ap.add_argument('--window', action='store_true')
    args = ap.parse_args()
    if args.shots < 1:
        ap.error('Expected positive shot count')
    out = new_run('sim2real', 'kick_sweeps')
    print(out, flush=True)
    (out/'args.json').write_text(json.dumps(vars(args)))
    for mode in args.mode or MODES:
        frames = capture(mode, args.shots, args.seed, args.window, args.chunk)
        (out/f'{mode}.json').write_text(json.dumps(frames, allow_nan=False))
        dt = np.array([x['wall_ms'] for x in frames])
        print(mode, len(dt), 1000/dt.mean(), np.percentile(dt, [50, 90, 99]), flush=True)


if __name__ == '__main__':
    main()
