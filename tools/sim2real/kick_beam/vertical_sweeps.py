"""Paired CPU Airy return audit. No rendered occluders or training stack.

Use the real calibration, full sensor time arrays and indoor physics. Uniform
delay strata expose missed scans even when neither mode reports a ball.
"""
import argparse
import json
import time
from types import SimpleNamespace

import numpy as np

from rk_sim.airy import AiryPattern, AiryFrame, IntensityModel, pose_xyz_rpy, CHANNEL_US
from rk_sim.ball_response import RADIUS
from rk_sim.engine import DEFAULT_MOUNTS
from rk_sim.indoor400 import indoor_params
from rk_sim.keeper import KeeperModel
from rk_sim.kick_response import KickResponse
from rk_sim.result_paths import new_run
from rk_sim.runner import PATTERN
from rk_sim.scene import BALL
from rk_sim.vertical_response import VerticalResponse
from rk_sim.world import WorldTimeline


def sensor(sid, window=True):
    key = 'lidar'+str(sid)
    pattern = AiryPattern(PATTERN, key)
    if window:
        pattern.trim_inactive_tail()
    mount = DEFAULT_MOUNTS[key]
    return SimpleNamespace(sensor_id=sid, p=pattern, valid=pattern.valid_mask(),
                           T_bs=pose_xyz_rpy(mount['xyz'], mount['rpy']),
                           range_noise_sd=.01, intensity_model=IntensityModel())


def blank(s, start):
    f = AiryFrame(s.sensor_id, 'test', start, s.p.n_blocks)
    f.timestamp[:] = start + s.p.block_times()[:, None] + CHANNEL_US.astype(float)[None, :]/1e6
    return f


def world_at_launch(pos, vel, launch, end):
    world = WorldTimeline(KeeperModel(), indoor_params(radius=RADIUS), None)
    world.place_ball(pos)
    world.schedule(launch, lambda: world.launch_ball(pos, vel))
    world.advance_to(end)
    return world


def record(m, s, w, start, launch, shot, k, pos, vel, phase):
    f = blank(s, start)
    before = time.process_time_ns()
    if hasattr(m, 'apply_sweep'):
        m.apply_sweep(s, f, w.ball_samples)
    else:
        m.apply(s, f, *w.ball_samples(f.timestamp.ravel()))
    cpu = (time.process_time_ns()-before)*1e-6
    ids = np.flatnonzero(f.entity == BALL)
    t = f.timestamp.ravel()[ids]-launch
    xyz = f.xyz.reshape(-1, 3)[ids] @ s.T_bs[:3, :3].T + s.T_bs[:3, 3]
    ref = w.ball_samples(np.array([launch+phase]))[0][0]
    return dict(shot=shot, index=k, sensor=s.sensor_id, ms=1000*phase, stamp=start,
                launch=launch, x_ref=float(ref[0]), z_ref=float(ref[2]), cpu_ms=cpu,
                xyz=xyz.tolist(), slots=ids.tolist(), times_ms=(t*1000).tolist(),
                distances=f.distance.ravel()[ids].tolist(), pos=pos.tolist(), vel=vel.tolist())


def paired(count, seed, modes=None, *, window=True, history=False, after=2, reset=False,
           before=2, uniform_time=False):
    models = modes or {'kick_v2': KickResponse(seed), 'kick_v3': VerticalResponse(seed)}
    sensors = {i: sensor(i, window) for i in (1, 2)}
    rng = np.random.default_rng(seed)
    # Interleave sensor, delay band, speed range and method order.
    for i in range(count):
        s = sensors[1+i%2]
        pos = np.array([rng.uniform(8.45, 8.55), rng.uniform(-.10, .10), RADIUS])
        speed = rng.uniform(8., 18.) if i%8 < 4 else rng.uniform(15., 30.)
        vel = np.array([-speed, rng.uniform(-3., 3.), rng.uniform(.6, 6.)])
        if uniform_time:
            offset = rng.uniform(0., .050)
        else:
            offset = (rng.uniform(.0002, .010) if i%4 < 2 else rng.uniform(.010, .049))
        local = (pos-s.T_bs[:3, 3]) @ s.T_bs[:3, :3]
        block = np.argmax(s.p.dir[:, 2] @ local)
        scan = .25
        kick = scan+s.p.block_times()[block]+CHANNEL_US[2]*1e-6-offset
        w = world_at_launch(pos, vel, kick, scan+max(.23, .05*after+.11))
        for m in models.values():
            if reset:
                # Reset each launch independently so a change in the number
                # of intensity samples cannot affect the next shot's noise.
                for sid in (1,2):
                    m.rng[sid] = np.random.default_rng([seed+i, sid, 0xA17])
                    m.shape_rng[sid] = np.random.default_rng([seed+i, sid, 7613])
            m.set_launch(pos, vel, kick, True)
        for k in (range(-before, after+1) if history else [0]):
            obs = s if k%2 == 0 else sensors[3-s.sensor_id]
            loc = (pos-obs.T_bs[:3, 3]) @ obs.T_bs[:3, :3]
            b = np.argmax(obs.p.dir[:, 2] @ loc)
            start = scan+k*.05
            phase = start+obs.p.block_times()[b]+CHANNEL_US[2]*1e-6-kick
            order = list(models) if i%16 < 8 else list(reversed(models))
            yield {name: record(models[name], obs, w, start, kick, i, k, pos, vel, phase)
                   for name in order}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shots', type=int, default=512)
    parser.add_argument('--seed', type=int, default=86731)
    parser.add_argument('--history', action='store_true')
    parser.add_argument('--before', type=int, choices=(2, 4, 5), default=2,
                        help='Pre-kick sweeps. Use 4 or 5 for same-sensor motion screening')
    parser.add_argument('--uniform-time', action='store_true',
                        help='Uniform 0–50 ms phase instead of oversampling the first 10 ms')
    parser.add_argument('--after', type=int, choices=range(2,9), default=2,
                        help='Additional 50 ms acquisition intervals when using --history')
    parser.add_argument('--reset', action='store_true', help='Restart both noise streams per shot')
    parser.add_argument('--full', action='store_true')
    args = parser.parse_args()
    if args.shots < 1:
        parser.error('Expected positive shot count')
    out = new_run('sim2real', 'vertical_cpu')
    print(out, flush=True)
    (out/'args.json').write_text(json.dumps(vars(args)))
    with (out/'paired.jsonl').open('x') as stream:
        for pair in paired(args.shots, args.seed, window=not args.full, history=args.history,
                           after=args.after, reset=args.reset, before=args.before,
                           uniform_time=args.uniform_time):
            stream.write(json.dumps(pair, allow_nan=False)+'\n')
            a = pair['kick_v2']
            if a['index'] == 0 and (a['shot']+1)%100 == 0:
                print(a['shot']+1, flush=True)
                stream.flush()


if __name__ == '__main__':
    main()
