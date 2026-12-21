"""Closed-loop simulation only. Re-render LiDAR after every motor command."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rk_sim.result_paths import output_path
from rk_sim.runner import ShotSequencer, make_engine
from rl.p2 import condition
from rl.p2_input import observe
from rl.zone_control import ZoneStream, file_digest
from rl.zone_metrics import episode_rows, summarize
from tools.eval_early import prepare_validation


class LiveTrial:
    def __init__(self, policy, *, first_command='p2'):
        if first_command not in ('p2', 'p3'):
            raise ValueError('Expected p2 or p3')
        self.first_command = first_command
        self.policy = policy
        self.rows = []
        self.runtime = []
        self.reset()

    def reset(self):
        self.policy.reset()
        self.times, self.actions, self.dispatch = [], [], []
        self.first = None
        self.detected = None

    def decide(self, cloud, frame, t):
        interval = t - self.times[-1] if self.times else .05
        action = self.policy.step(cloud, interval)
        # P2 remains an internal prediction. No GT, timer or fabricated
        # output is needed to release the next prediction at P3.
        if action and self.detected is None:
            self.detected = len(self.times)
            if self.first_command == 'p3':
                action = 0
        return action

    def frame(self, seq, key, frame):
        if seq.phase not in ('hold', 'runup', 'flight'):
            return
        # Same scheduling as the production point policy. Pending deliveries
        # cannot cross a reset, and never change an already rendered sweep.
        now = seq.e.t
        t = max(now, float(frame.t_emit))
        pending = self.times

        def deliver():
            if pending is not self.times:
                return
            rec = seq.rec if seq.phase == 'flight' else None
            if rec is not None and t >= rec.t_cross:
                return
            start = time.perf_counter()
            cloud, ids = observe(frame, seq.e.sensors[key].T_bs, key)
            action = self.decide(cloud, frame, t)
            if action:
                seq.on_prediction(t, action)
            self.runtime.append(1000. * (time.perf_counter() - start))
            # Simulator labels and timing are read only after issuing the command.
            if self.first is None and rec is not None:
                stamp = frame.timestamp.ravel()[ids]
                moving = ((frame.entity.ravel()[ids] == 6) & frame.hit.ravel()[ids]
                          & (stamp > rec.t_launch) & (stamp <= t))
                if moving.any():
                    self.first = len(self.times)
            self.times.append(t)
            self.actions.append(action)
            self.dispatch.append((seq.e.t - t) * 1000.)

        if now < t:
            seq.e.schedule_observation(t, deliver)
        else:
            deliver()

    def finish(self, seq):
        rec = seq.rec
        n = len(self.times)
        motion = n if self.first is None else self.first
        first = min(n, motion + int(self.first_command == 'p3'))
        start = next((i for i, a in enumerate(self.actions) if a), n)
        times = [(t - rec.t_launch) * 1000. for t in self.times]
        shot = dict(features=range(n), start=start, first=first, times_ms=times,
                    allow_silence=getattr(self, "allow_silence", False),
                    target=int(rec.gt_zone)-1 if first < n else -1)
        commands = [a-1 for a in self.actions[start:]]
        row = episode_rows([shot], [commands])[0]
        row.update(index=len(self.rows), commands=self.actions, times_ms=times,
                   motion_scan=motion, detector_scan=self.detected, first_command=self.first_command,
                   dispatch_ms=self.dispatch, cross=list(map(float, rec.plan['cross'])),
                   truth=int(rec.gt_zone), speed=float(rec.plan['speed']),
                   keeper_deg=float(seq.e.ground_truth(rec.t_cross)['keeper_angle_deg']))
        self.rows.append(row)
        self.reset()


def run(policy, seed, shots, mode, *, protocol='balanced', window=False, first_command='p2'):
    if shots <= 0:
        raise ValueError('Positive shot count required')
    c = condition(seed)
    c['sensor'].update(ball_response=mode, window_delivery=window)
    engine = make_engine(c, seed=seed)
    trial = LiveTrial(policy, first_command=first_command)
    try:
        if engine.response_mode != mode:
            raise RuntimeError(f'Expected {mode}, engine uses {engine.response_mode}')
        seq = ShotSequencer(engine, c, np.random.default_rng(seed), log=lambda _: None,
                            prediction_only=True)
        prepare_validation(seq, seed, shots, protocol)
        seq.record_visuals = False
        seq.start_series(shots)
        while len(trial.rows) < shots:
            key, frame = engine.step_to_next_frame()
            seq.on_frame(key, frame)
            if seq.phase == 'flight' and engine.t >= seq.rec.t_cross:
                if len(trial.rows) == seq.n_done:
                    trial.finish(seq)
            else:
                trial.frame(seq, key, frame)
            seq.tick()
    finally:
        engine.destroy()
    latency = np.percentile(trial.runtime, [50, 95, 99]).tolist()
    return dict(seed=seed, mode=mode, window_delivery=window, protocol=protocol,
                shots=shots, first_command=first_command,
                no_moving_returns=sum(r['motion_scan'] == r['size'] for r in trial.rows),
                no_command_opportunity=sum(r['target'] < 0 for r in trial.rows),
                metrics=summarize(trial.rows), roi_to_command_ms_p50_p95_p99=latency,
                records=trial.rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('warm', type=Path)
    p.add_argument('--controller', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--shots', type=int, default=24)
    p.add_argument('--ball-response', choices=['empirical', 'kick_v2'], required=True)
    p.add_argument('--protocol', choices=['random', 'balanced', 'stationary'], default='balanced')
    p.add_argument('--first-command', choices=['p2', 'p3'], default='p3',
                   help='p3 keeps the first prediction internal and sends the next scan (default).')
    p.add_argument('--window-delivery', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    dest = output_path(args.out, 'zone_live', 'scores.json', group='experiments/학습')
    if dest.exists():
        raise FileExistsError(dest)
    policy = ZoneStream(args.warm, args.controller)
    result = run(policy, args.seed, args.shots, args.ball_response,
                 protocol=args.protocol, window=args.window_delivery, first_command=args.first_command)
    result.update(warm_sha256=file_digest(args.warm),
                  controller_sha256=file_digest(args.controller) if args.controller else None)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x') as f:
        json.dump(result, f, allow_nan=False)
    print(json.dumps(result['metrics']))
