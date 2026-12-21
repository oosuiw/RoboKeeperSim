"""Fresh simulator trajectories. Only the executed P3+ commands enter QR-SAC."""
import numpy as np
import torch

from rk_sim.runner import ShotSequencer, make_engine
from rl.observed_zone import ObservedZoneStream
from rl.p2 import condition
from rl.zone_reward import p3_reward
from tools.eval_early import prepare_validation
from tools.eval_zone_live import LiveTrial


class LivePolicy(ObservedZoneStream):
    generator = None

    def reset(self):
        super().reset()
        self.inputs = []
        self.onset_trace = []

    def step(self, points, interval=.05):
        # One observation feeds both policies. No trace from after a motor command.
        collecting = self.generator is not None and not self.inputs
        if collecting:
            supported = not self.observer.adaptive or any(self.observer.recent)
        action = super().step(points, interval)
        if collecting:
            hidden = self.observer.memory[1][0, 0].clone()
            self.onset_trace.append((hidden, supported and self.observer.recent[-1]))
        return action

    def decide(self, obs, prev, private):
        if not private:
            self.inputs.append(obs[0].clone())
            if self.generator is not None:
                scores = self.actor(obs)
                return torch.multinomial(scores.softmax(-1), 1, generator=self.generator).flatten()
        return super().decide(obs, prev, private)


class Trial(LiveTrial):
    allow_silence = True

    def decide(self, cloud, frame, t):
        # The composed stream itself withholds P2. Never suppress P3 a second time.
        command = self.policy.step_stamped(cloud, round(frame.t_header * 1e9))
        if getattr(self.policy.observer, 'confirm_margin', None) is not None:
            if command and self.detected is None:
                self.detected = len(self.times) - 1
        elif self.detected is None and self.policy.observer.fired:
            self.detected = len(self.times)
        return command


def shot_options(rng, index, validation):
    """Vary the missed kick independently of the destination and contact time."""
    if validation:
        # One full left/right x same/opposite x clearance grid per 60 shots.
        # Rotate the pattern across zones without changing the balanced solver.
        k = index // 3
        fake = index % 3 == 0
        foot = ('left', 'right')[k % 2]
        switch = (k // 2) % 2
        distance = (0., .075, .15, .225, .30)[(k // 4) % 5]
        attempts = 1 + ((k // 20 + k % 3) % 3)
        solo = not fake and index % 7 == 1
    else:
        fake = rng.random() < .24
        foot = ('left', 'right')[int(rng.integers(2))]
        switch = rng.random() < .5
        distance = 0. if rng.random() < .25 else float(rng.uniform(0., .30))
        attempts = int(rng.choice([1, 2, 3], p=[.65, .25, .10]))
        solo = not fake and rng.random() < .18
    other = 'left' if foot == 'right' else 'right'
    return dict(kicker_foot=foot, kicker_feint_foot=other if switch else foot,
                feint_clearance=distance, feint_count=attempts if fake else 1,
                solo_rate=float(solo), feint_rate=float(fake))


def install_cases(seq, seed, validation):
    planner = seq.plan_shot
    rng = np.random.default_rng([seed, 0xF31])
    def plan():
        seq.c['shot'].update(shot_options(rng, seq.n_done, validation))
        if validation:
            # One long person-present wait before an ordinary kick.
            seq.c['shot']['hold'] = 30. if seq.n_done == 2 else .20
        return planner()
    seq.plan_shot = plan


def simulate(policy, seed, count, *, validation=False, stopping=lambda: False):
    """One engine per series. Never substitute a new action on an old scan."""
    cfg = condition(seed)
    cfg['sensor'].update(window_delivery=True, ball_response='kick_v2')
    cfg['ros'].update(enabled=False, stack=False)
    engine = make_engine(cfg, seed=seed)
    try:
        if engine.response_mode != 'kick_v2':
            raise RuntimeError('Unexpected sensor response')
        seq = ShotSequencer(engine, cfg, np.random.default_rng(seed),
                            log=lambda _: None, prediction_only=True)
        seq.record_visuals = False
        if validation:
            prepare_validation(seq, seed, count, 'balanced')
        install_cases(seq, seed, validation)
        seq.start_series(count)
        trial = Trial(policy, first_command='p3')
        while (count is None or len(trial.rows) < count) and not stopping():
            key, frame = engine.step_to_next_frame()
            seq.on_frame(key, frame)
            if seq.phase == 'flight' and engine.t >= seq.rec.t_cross:
                if len(trial.rows) == seq.n_done:
                    inputs, trace = policy.inputs, policy.onset_trace
                    rejected, revoked = policy.observer.rejected, policy.observer.revoked
                    trial.finish(seq)
                    row = trial.rows[-1]
                    kicker = seq.rec.plan.get('kicker', {})
                    row.update(seed=seed, joint_v2=True, rejected=rejected, revoked=revoked,
                               feint_foot=kicker.get('feint_foot'), clearance=kicker.get('feint_clearance', 0.),
                               attempts=kicker.get('feint_count', 0), foot=kicker.get('foot'),
                               feint=seq.rec.plan.get('kicker', {}).get('feint', False))
                    if trace:
                        if len(trace) != min(row['start']+1, row['size']):
                            raise ValueError('Sensor trace and command clock disagree')
                        hidden, mask = zip(*trace)
                        first = row['motion_scan'] if row['motion_scan'] < len(trace) else None
                        # Do not retain tensors in the long-lived trial history.
                        row = dict(row, onset_trace=(torch.stack(hidden), torch.tensor(mask),
                                                    first, len(trace) < row['size']))
                    # Withdrawn commands leave a gap. Never stitch across it in replay.
                    yield row, None if revoked else transitions(row, inputs)
            else:
                trial.frame(seq, key, frame)
            seq.tick()
    finally:
        engine.destroy()


def live_reward(action, target, previous, age, older):
    """Prefer an accurate P3 and give more credit for immediate recovery."""
    value = p3_reward(action, target, previous, age, older)
    error = (action - target).abs()
    old = (previous - target).abs()
    # Keep partial credit for one-zone misses. Maintain a distance gradient
    # even beyond three zones. Only the first emitted command gets P3 credit.
    value = value + (age == 0) * (4. * (error == 0) - .6 * (error - 2).clamp_min(0))
    correcting = (age > 0) & (previous >= 0) & (old > 0)
    value = value + correcting * torch.where(error == 0, torch.where(age == 1, 3., 1.),
                                             torch.where(error < old, .5, -1.))
    return value


def transitions(row, inputs):
    """Compute rewards only after the physical crossing. No action re-sampling."""
    actions = torch.tensor(row['commands'][row['start']:], dtype=torch.long) - 1
    if len(inputs) != len(actions) or (actions < 0).any():
        raise ValueError('Motor and policy traces disagree')
    if not inputs:
        return None
    obs = torch.stack(inputs)
    if len(actions) > 1 and not torch.equal(obs[1:, -12:].argmax(-1), actions[:-1]):
        raise ValueError('The next state did not observe the issued command')
    prev = torch.nn.functional.pad(actions, (2, 0), value=-1)
    age = torch.arange(len(actions)) + row['start'] - row['first']
    target = torch.full_like(actions, row['target']).masked_fill(age < 0, -1)
    scorer = live_reward if row.get('joint_v2') else p3_reward
    utility = scorer(torch.arange(12)[None], target[:, None], prev[1:-1, None],
                        age[:, None], prev[:-2, None])
    reward = utility.gather(1, actions[:, None]).flatten()
    after = obs.roll(-1, 0)
    after[-1].zero_()
    done = torch.zeros_like(actions, dtype=torch.bool)
    done[-1] = True
    return dict(obs=obs, next_obs=after, action=actions, reward=reward,
                done=done, age=age, target=target, utilities=utility)

def quiet_checks(policy, seed):
    """Six feint-only prefixes and a 30s stationary scene, isolated from training.

    Only pre-contact frames enter the policy. End each check at its first
    command, so later observations never depend on an unmodelled motor action.
    """
    from rl.scan_data import samples
    from rl.p2_input import observe
    def prepare(seq, check_seed, count):
        if seq.e.response_mode != 'kick_v2':
            raise RuntimeError('Unexpected safety sensor response')
        original = seq.plan_shot
        def plan():
            i = seq.n_done
            foot = 'left' if i % 2 == 0 else 'right'
            other = 'right' if foot == 'left' else 'left'
            seq.c['shot'].update(hold=30. if i == 6 else .2, long_hold_rate=0.,
                                 solo_rate=float(i == 6), feint_rate=float(i != 6),
                                 kicker_foot=foot, kicker_feint_foot=other if i in (2, 3) else foot,
                                 feint_count=1 + i // 2 if i < 6 else 1,
                                 feint_clearance=.15 * (i // 2) if i < 6 else 0.)
            return original()
        seq.plan_shot = plan
    for i, (rec, frames) in enumerate(samples(seed, 7, window_delivery=True, prepare=prepare,
                                               ball_response='kick_v2')):
        policy.reset()
        pre = [f for f in frames if f[0] < rec.t_launch]
        if not pre or (i == 6 and len(pre) < 580):
            raise RuntimeError('Incomplete quiet check')
        for n, (_, key, transform, frame) in enumerate(pre, 1):
            cloud, _ = observe(frame, transform, key)
            if policy.step_stamped(cloud, round(frame.t_header * 1e9)):
                yield dict(case=i, scans=n, false=True)
                break
        else:
            yield dict(case=i, scans=len(pre), false=False)
