"""Causal point policy. Emit every LiDAR scan once motion is detected."""
from collections import deque
import copy
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical

from .motion import MotionMixture
from .direction import DirectionHead
from .ball_direction import BallDirection
from .early_direction import EarlyDirection
from .common import ROOT, training_condition
from .p2_input import CHANNELS, THRESHOLD, geometry_id, observe

BATCH = 8
VERSION = 7


def condition(seed):
    c = training_condition()
    c['shot'].update(auto=True, seed=seed, warmup=.2, hold=.20, runup=.55, interval=.3,
                     vary_onset=True, long_hold_rate=.004, feint_rate=.15, solo_rate=.15)
    return c


def choose(logits, started=False):
    """Compare motion to silence. Silence is impossible after onset."""
    if started or logits[1:].logsumexp(0) >= logits[0]:
        return int(logits[1:].argmax()) + 1
    return 0


def _step(net, points, hidden, started, interval=.05):
    # The onset detector has its own recurrent state and optimizer. Only the
    # point stream is available here, even during training.
    prev, detector_prev, history = hidden if hidden is not None else (None, None, ())
    logits, _, ball_logits, state = net.step(points, prev, interval)
    if not started and hasattr(net, 'onset'):
        mix = getattr(net.onset.motion, 'mixture', None)
        if mix is not None:
            current = mix.frame(points, ball_logits)
            support = mix.support(current, history[-2], history[-4]) if len(history) >= 4 else None
            history = (*history[-3:], current)
            gate, _, _, detector_prev = net.onset.step(points, detector_prev, support=support)
        else:
            gate, _, _, detector_prev = net.onset.step(points, detector_prev)
    else:
        gate = logits
    active = started or bool(choose(gate))
    if active and not started and getattr(net, 'require_observation', False):
        # Observe uses a masked dummy for an empty cloud. Never start on padding.
        active = bool((points[:, 5] != 0).any())
    return active, logits[1:], ball_logits, (state, None if active else detector_prev,
                                             () if active else history)


@torch.no_grad()
def predict_command(net, points, hidden, started, interval=.05):
    active, zones, _, state = _step(net, points, hidden, started, interval)
    return (int(zones.argmax()) + 1 if active else 0), state


def change_cost(previous, zone, truth):
    jump = abs(zone - previous)
    cost = .1 * jump**2 + .2 * jump
    return cost * (.2 if abs(zone-truth) < abs(previous-truth) else 1.)


def weight(index):
    return (20., 10., 5., 3., 2.)[index] if 0 <= index < 5 else 1.


def _zone_reward(zone, truth, index):
    """A silent moving scan must cost more than any miss plus the next switch."""
    scale = weight(index) / weight(0)
    if not zone:
        # Even the full 1 ↔ 12 jump costs only 14.3. Waiting cannot avoid a
        # larger penalty by skipping a hard prediction before the next scan.
        return -12. * scale - 15.
    distance = min(abs(zone - truth), 4)
    return (20., -2., -5., -8., -12.)[distance] * scale


def score_commands(actions, first, truth):
    """GT defines the evaluation window after all commands have been issued."""
    issued = next((i for i, z in enumerate(actions) if z), None)
    if issued is None:
        outcome = 'missing'
    elif first is None or issued < first:
        outcome = 'early'
    elif issued > first:
        outcome = 'late'
    else:
        outcome = 'correct' if actions[first] == truth else 'wrong'
    moving = [] if first is None else actions[first:]
    rewards = [0.] * len(actions)
    if outcome == 'early':
        # Even a lucky pre-kick guess followed by perfect play scores ≤ −20.
        rewards[issued] -= weight(0) + sum(weight(i) for i in range(len(moving)))
    for i, z in enumerate(moving):
        rewards[first+i] = _zone_reward(z, truth, i)
    changes, departures, reversals = 0, 0, 0
    penalty, previous, before = 0., None, None
    for i, z in enumerate(actions):
        if not z:
            continue
        if previous and previous != z:
            changes += 1
            cost = change_cost(previous, z, truth)
            # Charge a wrong turn at the moment it happens. Returning to
            # the truth remains cheap, even if it reverses the previous move.
            if previous == truth:
                departures += 1
                cost += 2.
            if z == before and abs(z-truth) >= abs(previous-truth):
                reversals += 1
                cost += 1.
            penalty += cost
            rewards[i] -= cost
        before, previous = previous, z
    if outcome == 'correct' and all(z == truth for z in moving):
        rewards[-1] += 10.
    # With no observable onset, silence is neutral and still reported as missing.
    return dict(zone=previous, first_zone=actions[issued] if issued is not None else None,
                outcome=outcome, first_correct=outcome == 'correct', changes=changes,
                scan_correct=moving.count(truth), scan_count=len(moving), emitted=sum(map(bool, moving)),
                departures=departures, bad_reversals=reversals,
                change_penalty=round(penalty, 4), rewards=rewards,
                reward=round(sum(rewards), 4))


class MotionGate(nn.Module):
    """Refine the calibrated gate with causal changes in the ROI point distribution."""

    def __init__(self):
        super().__init__()
        # Each scan contributes mean, confidence-weighted mean and two
        # weighted extrema of the 13 inputs and 32 learned point features.
        width = 4 * (CHANNELS + 32) * 4
        self.register_buffer('mean', torch.zeros(width))
        self.register_buffer('scale', torch.ones(width))
        self.register_buffer('batches', torch.tensor(0))
        self.head = nn.Linear(width + 1, 1)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.weight[0, -1] = 1.
            self.head.bias.zero_()

    @staticmethod
    def summarize(points, embeddings, index, count, mask, confidence):
        # Preserve a rare return's signal even if mean pooling dilutes it.
        raw = points.clone()
        raw[:, 0] = (raw[:, 0] - 8.4/9.) * 9.
        raw[:, 1] *= 10.
        raw[:, 2] *= 3.
        raw[:, 3] = (raw[:, 3] + .65) * 10.
        x = torch.cat((raw, embeddings), 1) * mask[:, None]
        weighted = x * confidence[:, None]
        def average(w):
            sums = x.new_zeros(count, x.size(1)).index_add_(0, index, x * w[:, None])
            return sums / x.new_zeros(count).index_add_(0, index, w).clamp_min(.01)[:, None]
        def extreme(reduce):
            result = x.new_zeros(count, x.size(1))
            return result.scatter_reduce_(0, index[:, None].expand_as(x), weighted, reduce,
                                          include_self=False)
        return torch.cat((average(confidence.square()), average(mask),
                          extreme('amax'), extreme('amin')), 1)

    @staticmethod
    def temporal(x, history):
        """The same operation runs on a full causal batch or one live scan."""
        if history is None:
            history = x[:, :0]
        stream = torch.cat((history, x), 1)
        z = F.pad(stream, (0, 0, 4-history.size(1), 0))
        changes = [x - z[:, 4-lag:4-lag+x.size(1)] for lag in (1, 2, 4)]
        ready = torch.arange(x.size(1), device=x.device) + history.size(1) >= 4
        return torch.cat([x, *changes], 2), ready, stream[:, -4:].clone()

    def forward(self, x, reference, support=None):
        normalized = ((x - self.mean) / self.scale).clamp(-4., 4.)
        features = torch.cat((normalized, reference), -1)
        logits = self.head(features)
        if hasattr(self, 'alternate_delta'):
            # max(a, b) = a + relu(b - a). Both detectors share all point
            # features, recurrent history and the same mixture correction.
            delta = self.alternate_delta
            logits = logits + F.relu(F.linear(features, delta[:, :-1], delta[:, -1]))
        if support is not None:
            return self.mixture(logits, self.mixture.prior(x, reference), support)
        return logits

    @torch.no_grad()
    def normalize(self, x, reset=False, weights=None):
        if reset:
            self.batches.zero_()
        self.batches.add_(1)
        alpha = max(.02, 1. / int(self.batches))
        if weights is None:
            mean, std = x.mean(0), x.std(0, unbiased=False)
        else:
            # Keep hundreds of nearly identical idle scans from displacing
            # motion features in the running statistics.
            w = weights[:, None] / weights.sum()
            mean = (w * x).sum(0)
            std = (w * (x - mean).square()).sum(0).sqrt()
        self.mean.lerp_(mean, alpha)
        self.scale.lerp_(std.clamp_min(.1), alpha)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(CHANNELS, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.ball = nn.Linear(32, 1)
        self.embed = nn.Sequential(nn.Linear(32, 32), nn.SiLU())
        self.memory = nn.GRU(64, 64, batch_first=True)
        self.zone = nn.Linear(64, 12)
        self.commit = nn.Linear(64, 1)
        self.critic = nn.Linear(64, 1)

    def pool(self, points, index, count):
        h = self.encoder(points)
        ball_logits = self.ball(h).flatten()
        if isinstance(getattr(self, 'direction', None), BallDirection):
            # Keep the original point logits for onset support. The recurrent
            # state and critic only receive ball summaries in this policy.
            summary = self.direction.pool(points, ball_logits, index, count)
            return torch.cat((F.pad(summary, (0, 64 - summary.size(1))), summary), 1), ball_logits
        x = self.embed(h)
        mask = (points[:, 5] != 0).to(x.dtype)
        w = torch.stack((mask, mask * ball_logits.sigmoid().square()), 1)
        total = x.new_zeros(count, 2).index_add_(0, index, w)
        sums = x.new_zeros(count, 2, 32).index_add_(0, index, w[:, :, None] * x[:, None])
        features = (sums / total[:, :, None].clamp_min(1.e-4)).flatten(1)
        if hasattr(self, 'direction'):
            summary = self.direction.pool(points, ball_logits, index, count)
            if hasattr(self.direction, "early"):
                context = self.direction.early.pool(points, index, count)
                summary = torch.cat((summary, context), 1)
            features = torch.cat((features, summary), 1)
        if hasattr(self, 'motion'):
            extra = self.motion.summarize(points, x, index, count, mask, mask * ball_logits.sigmoid())
            features = torch.cat((features, extra), 1)
        return features, ball_logits

    def add_startup(self):
        # Include current return strength before the four-scan history exists.
        width = self.memory.hidden_size + self.motion.mean.numel() // 4
        self.startup = nn.Linear(width, 1)

    def add_dynamics(self):
        # Preserve the warm policy exactly until the first gradient update.
        self.dynamics = nn.Linear(2 * 64 + 1, 64, bias=False)
        nn.init.zeros_(self.dynamics.weight)

    def forward(self, features, hidden=None, interval=None, support=None):
        history = direction_history = None
        if hasattr(self, 'direction') and hidden is not None:
            hidden, direction_history = hidden
        if hasattr(self, 'motion') and hidden is not None:
            hidden, history = hidden
        pooled = features[..., :64]
        if hasattr(self, 'dynamics'):
            # Adjacent and two-scan differences in learned point embeddings.
            # No absolute clock, launch marker or number of waiting scans.
            if hidden is None:
                history = pooled[:, :1].expand(-1, 2, -1)
            else:
                hidden, history = hidden
            stream = torch.cat((history, pooled), 1)
            dt = pooled.new_full(pooled.shape[:2], .05) if interval is None else interval
            delta = torch.cat((pooled - stream[:, 1:-1], pooled - stream[:, :-2],
                               (dt * 20 - 1).clamp(-1, 3).unsqueeze(-1)), -1)
            pooled = pooled + self.dynamics(delta)
            history = stream[:, -2:].clone()
        h, hidden = self.memory(pooled, hidden)
        if hasattr(self, 'dynamics'):
            hidden = (hidden, history)
        gate = self.commit(h)
        if hasattr(self, 'motion'):
            temporal, ready, history = self.motion.temporal(features[..., 64:], history)
            # Before four past scans are available, use the separately
            # supervised cold-start head. Keep the full-history reference intact.
            startup = gate
            if hasattr(self, 'startup'):
                startup = self.startup(torch.cat((h, features[..., 64:]), -1))
            gate = torch.where(ready[None, :, None], self.motion(temporal, gate, support), startup)
            hidden = (hidden, history)
        if hasattr(self, 'direction'):
            inputs, direction_history = self.direction.features(features[..., 64:], direction_history)
            if isinstance(self.direction, BallDirection):
                zones = self.direction(inputs)
            else:
                zones = self.direction(inputs, self.zone(h))
            hidden = (hidden, direction_history)
        else:
            zones = self.zone(h)
        zones = zones.log_softmax(-1)
        logits = torch.cat((F.logsigmoid(-gate), F.logsigmoid(gate) + zones), -1)
        return logits, self.critic(h).squeeze(-1), hidden

    def step(self, points, hidden=None, interval=.05, *, support=None):
        index = points.new_zeros(len(points), dtype=torch.long)
        features, ball_logits = self.pool(points, index, 1)
        logits, value, hidden = self(features[None], hidden, points.new_full((1, 1), interval), support)
        return logits[0, 0], value[0, 0], ball_logits, hidden

    def sequences(self, episodes, intervals=None):
        """Pack variable-size clouds without subsampling or truncating scans."""
        clouds = [p for episode in episodes for p in episode]
        counts = torch.tensor([len(p) for p in clouds])
        index = torch.arange(len(clouds)).repeat_interleave(counts)
        features, ball_logits = self.pool(torch.cat(clouds), index, len(clouds))
        lengths = list(map(len, episodes))
        padded = nn.utils.rnn.pad_sequence(features.split(lengths), batch_first=True)
        dt = (None if intervals is None else
              nn.utils.rnn.pad_sequence(intervals, batch_first=True, padding_value=.05))
        logits, values, _ = self(padded, interval=dt)
        active = torch.arange(padded.size(1))[None] < torch.tensor(lengths)[:, None]
        return logits[active], values[active], ball_logits


@torch.no_grad()
def _onset_examples(net, episodes):
    """Label the stationary prefix and first two moving scans, even if silent."""
    clouds, targets, weights = [], [], []
    for episode in episodes:
        first = next((i for i, r in enumerate(episode) if r['target'] >= 0), len(episode))
        rows = episode[:first+2]
        if len(rows) <= 4:
            continue
        clouds.append([r['points'] for r in rows])
        for i, row in enumerate(rows[4:], 4):
            targets.append(float(i >= first))
            if i < first:
                # One 30 s hold must not drown out a whole batch of kicks.
                weights.append(min(1., 24. / first) * (4. if row.get('action', 0) else 1.))
            else:
                weights.append(2. if i == first and row.get('moving_count') == 1 else 1.)
    if not clouds:
        return None
    detector = net.onset
    points = [p for episode in clouds for p in episode]
    index = torch.arange(len(points)).repeat_interleave(torch.tensor(list(map(len, points))))
    features, _ = detector.pool(torch.cat(points), index, len(points))
    lengths = list(map(len, clouds))
    x = nn.utils.rnn.pad_sequence(features.split(lengths), batch_first=True)
    base = detector.commit(detector.memory(x[..., :64])[0])
    temporal, ready, _ = detector.motion.temporal(x[..., 64:], None)
    valid = ready[None] & (torch.arange(x.size(1))[None] < torch.tensor(lengths)[:, None])
    support = None
    if hasattr(detector.motion, 'mixture'):
        mix = detector.motion.mixture
        logits = net.ball(net.encoder(torch.cat(points))).flatten()
        split = iter(logits.split(list(map(len, points))))
        strengths = []
        for episode in clouds:
            frames = [mix.frame(p, next(split)) for p in episode]
            strengths.extend(mix.support(frames[i], frames[i-2], frames[i-4])
                             for i in range(4, len(frames)))
        support = torch.stack(strengths)
    return temporal[valid], base[valid], torch.tensor(targets), torch.tensor(weights), support


def _with_idle_examples(episodes):
    """Teach silence on repeated stationary input without padding real flights."""
    for episode in episodes:
        yield episode
        prefix = episode[:4]
        if len(prefix) == 4 and all(r['target'] < 0 for r in prefix):
            # An extra negative-only example for the gate. Do not put synthetic
            # scans in the PPO trajectory, zone memory or validation stream.
            yield prefix * 3


def optimize_onset(net, optimizer, episodes):
    """Update the independently supervised motion gate from every PPO batch."""
    examples = _onset_examples(net, _with_idle_examples(episodes))
    if examples is None:
        return None
    x, base, target, weight, support = examples
    gate = net.onset.motion
    gate.normalize(x, weights=weight.clamp_max(1.))
    for _ in range(3):
        loss = F.binary_cross_entropy_with_logits(gate(x, base, support).flatten(), target, weight=weight)
        if not torch.isfinite(loss):
            raise FloatingPointError('움직임 감지 손실이 유한하지 않습니다')
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return round(loss.item(), 5)


def calibrate_onset(net, episodes):
    """Optional one-time CPU fit on training captures only, before online updates."""
    episodes = list(episodes)
    gate = net.onset.motion
    mixed = hasattr(gate, 'mixture')
    examples = _onset_examples(net, episodes if mixed else _with_idle_examples(episodes))
    if examples is None or examples[2].unique().numel() < 2:
        raise ValueError('움직임 감지 보정에는 정지 및 비행 스캔이 모두 필요합니다')
    x, base, target, weight, support = examples
    if mixed:
        with torch.no_grad():
            current = gate(x, base)
            prior = gate.mixture.prior(x, base)
        return gate.mixture.fit(current, prior, support, target)
    gate.normalize(x, reset=True)
    # A large initial calibration must not be half replaced by the first
    # eight online shots.
    gate.batches.fill_(max(1, len(episodes) // BATCH))
    optimizer = torch.optim.LBFGS(gate.parameters(), max_iter=100, line_search_fn='strong_wolfe')
    def closure():
        loss = F.binary_cross_entropy_with_logits(gate(x, base, support).flatten(), target, weight=weight)
        loss = loss + .0001 * gate.head.weight.square().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('움직임 감지 보정 손실이 유한하지 않습니다')
        optimizer.zero_grad()
        loss.backward()
        return loss
    optimizer.step(closure)
    result = float(closure().detach())
    optimizer.zero_grad(set_to_none=True)
    return result


def optimize(net, optimizer, episodes):
    """Per-scan PPO on 12 zones, with returns to go within each individual shot."""
    clouds = [[r['points'] for r in rows] for rows in episodes]
    records = [r for rows in episodes for r in rows]
    actions = torch.tensor([r['action'] for r in records])
    # The detector learns silence separately. A false alarm must never
    # teach the zone policy to prefer a particular pre-kick direction.
    target = torch.tensor([r['target'] for r in records])
    active = (actions > 0) & (target >= 0)
    old_logp = torch.stack([r['logp'] for r in records])[active]
    returns = torch.tensor([r['return'] for r in records], dtype=torch.float32)[active]
    weights = torch.tensor([r['weight'] for r in records])
    labels = torch.cat([r['labels'] for r in records])
    intervals = [torch.tensor([r.get('interval', .05) for r in rows]) for rows in episodes]
    for epoch in range(3):
        logits, value, ball_logits = net.sequences(clouds, intervals)
        # A supervised point loss and early-weighted zone targets complement PPO.
        loss = .2 * F.binary_cross_entropy_with_logits(ball_logits, labels)
        valid = target >= 0
        if valid.any():
            ce = F.cross_entropy(logits[valid, 1:], target[valid], reduction='none')
            # Physics supervision also trains missed/delayed first commands.
            loss = loss + (ce * weights[valid]).sum() / weights[valid].sum()
        if active.any():
            v = value[active]
            if epoch == 0:
                adv = returns - v.detach()
            dist = Categorical(logits=logits[active, 1:])
            ratio = (dist.log_prob(actions[active]-1) - old_logp).exp()
            surrogate = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
            loss = loss - surrogate.mean() + .5 * (returns-v).square().mean() - .005 * dist.entropy().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('학습 손실이 유한하지 않습니다')
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    return round(loss.item(), 5)


def perception_stats(frame, idx, confidence, launch):
    """Score after inference. Keep raw misses, ROI misses and classifier errors distinct."""
    valid_ball = (frame.entity.ravel() == 6) & frame.hit.ravel()
    raw = valid_ball & (frame.timestamp.ravel() > launch)
    moving = raw[idx]
    detected = confidence[:len(idx)].numpy() >= THRESHOLD
    peak = int(confidence.argmax())
    top = bool(len(idx) and detected[peak] and valid_ball[idx[peak]])
    stamps = frame.timestamp.ravel()[idx][moving]
    return dict(raw=int(raw.sum()), kept=int(moving.sum()), tp=int((moving & detected).sum()),
                acquired_ms=round(float(stamps.min()-launch)*1000, 4) if len(stamps) else None,
                detected=bool((moving & detected).any()),
                fp=int((~valid_ball[idx] & detected).sum()), top=top,
                moving_top=bool(top and moving[peak]), points=len(idx))


class Trainer:
    def __init__(self, directory, evaluate=False, *, net=None, write_log=True, collect_only=False,
                 checkpoint=None):
        if checkpoint is not None and (not evaluate or net is not None):
            raise ValueError('checkpoint는 평가할 모델 파일을 직접 지정할 때만 사용합니다')
        torch.set_num_threads(1)
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.evaluate = evaluate
        self.collect_only = collect_only
        self.rollouts = []
        self.write_log = write_log and not collect_only
        self.path = self.root / 'latest.pt'
        self.lock = None
        if not evaluate and not collect_only:
            self.lock = (self.root / 'training.lock').open('a')
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.lock.close()
                raise RuntimeError('다른 창에서 연속 지령 학습 중입니다') from None
        try:
            self._initialize(net, checkpoint)
        except Exception:
            if self.lock:
                self.lock.close()
            raise

    def _initialize(self, net, checkpoint):
        self.net = net if net is not None else Policy()
        self.total = self.updates = self.count = 0
        self.loss = self.onset_loss = None
        self.recent = deque(maxlen=100)
        self.batch = []
        self.finished_id = None
        self.latency = deque(maxlen=500)
        self.last_update_ms = None
        self.reset()
        # Existing AppImages still need their original warm.pt. A new source
        # installation can select the isolated direction policy alongside it.
        self.initial_path = self.root / 'ball_direction.pt'
        if not self.initial_path.is_file():
            self.initial_path = self.root / 'warm.pt'
        if not self.initial_path.exists():
            self.initial_path = Path(ROOT) / 'config/continuous_warm.pt'
        self.source_shots = 0
        path = self.path if checkpoint is None else Path(checkpoint)
        if checkpoint is not None and not path.is_file():
            raise FileNotFoundError(path)
        if not path.exists() and net is None:
            path = self.initial_path
            if not path.exists():
                raise FileNotFoundError('연속 지령 초기 모델이 없습니다. tools/warm_continuous.py를 실행하세요')
        state = None
        if path.exists():
            state = torch.load(path, map_location='cpu', weights_only=True)
            if state.get('version') not in (4, 5, 6, VERSION) or state['geometry'] != geometry_id():
                raise ValueError('연속 지령 모델과 센서 또는 모델 구조가 다릅니다')
            self.source_shots = state.get('source_shots', 0)
            if any(k.startswith('onset.') for k in state['model']) and not hasattr(self.net, 'onset'):
                self.net.onset = copy.deepcopy(self.net)
            if state['version'] >= 6:
                self.net.add_dynamics()
            if state['version'] >= 5:
                self.net.onset.motion = MotionGate()
            if 'direction.model.0.weight' in state['model']:
                extra = sum(key.startswith('direction.extra.') and key.endswith('.0.weight')
                            for key in state['model'])
                ball_only = 'direction.selector.0.weight' in state['model']
                head = BallDirection if ball_only else DirectionHead
                self.net.direction = head(members=1 + extra)
                members = sum(k.startswith("direction.early.models.") and k.endswith(".0.weight")
                              for k in state["model"])
                if members and ball_only:
                    raise ValueError("A ball-only direction head cannot use posture features")
                if members:
                    self.net.direction.early = EarlyDirection(members)
            if 'onset.startup.weight' in state['model']:
                self.net.onset.add_startup()
            if 'onset.motion.alternate_delta' in state['model']:
                gate = self.net.onset.motion
                gate.register_buffer('alternate_delta', gate.head.weight.new_zeros(1, gate.head.in_features + 1))
            if 'onset.motion.mixture.log_weights' in state['model']:
                self.net.onset.motion.mixture = MotionMixture(MotionGate())
            self.net.load_state_dict(state['model'])
            if (state['version'] >= 5 and state.get('calibration_shots')
                    and not hasattr(self.net.onset.motion, 'mixture')):
                # A mixture fit leaves the underlying head's statistics unchanged.
                # Offline calibration may be serialized as one full batch.
                # Preserve its effective sample count on the first online update.
                self.net.onset.motion.batches.clamp_min_(state['calibration_shots'] // BATCH)
            if path == self.path or checkpoint is not None:
                self.total, self.updates = state.get('shots', 0), state.get('updates', 0)
                self.loss, self.onset_loss = state.get('loss'), state.get('onset_loss')
            else:
                # A full best.pt supplied as warm.pt starts a fresh run.
                self.source_shots = state.get('shots', self.source_shots)
        if not hasattr(self.net, 'onset'):
            self.net.onset = copy.deepcopy(self.net)
        if not hasattr(self.net, 'dynamics') and checkpoint is None:
            self.net.add_dynamics()
        self.net.commit.requires_grad_(False)
        self.net.require_observation = not (checkpoint is not None and state['version'] == 4)
        onset = self.net.onset
        onset.requires_grad_(False)
        if not hasattr(onset, 'motion'):
            onset.motion = MotionGate()
        onset.motion.requires_grad_(not self.evaluate and not self.collect_only)
        if hasattr(onset.motion, 'mixture'):
            onset.motion.mixture.prior.requires_grad_(False)
        # Use a separate group so legacy optimizer slots still match.
        self.opt = torch.optim.AdamW([p for n, p in self.net.named_parameters()
                                      if not n.startswith(('onset.', 'dynamics.'))], lr=.00015)
        legacy_resume = state is not None and path == self.path and state['version'] < 6
        if hasattr(self.net, 'dynamics') and not legacy_resume:
            self.opt.add_param_group(dict(params=self.net.dynamics.parameters()))
        self.onset_opt = None
        if not self.evaluate and not self.collect_only:
            self.onset_opt = torch.optim.AdamW(onset.motion.parameters(), lr=.0008)
            if state is not None and path == self.path:
                self.opt.load_state_dict(state['optimizer'])
                if legacy_resume:
                    self.opt.add_param_group(dict(params=self.net.dynamics.parameters()))
                if state['version'] >= 5:
                    self.onset_opt.load_state_dict(state['onset_optimizer'])
        self.net.train(not self.evaluate)
        self.seed = 2147483646 if self.evaluate else int(np.random.default_rng().integers(1, 2**30))

    def reset(self):
        self.episode, self.scans = [], []
        self.hidden = self.first = None
        self.commands, self.actions, self.times = [], [], []

    def frame(self, seq, key, frame):
        if seq.phase not in ('hold', 'runup', 'flight'):
            return
        rec = seq.rec if seq.phase == 'flight' else None
        if rec is not None and rec.id == self.finished_id:
            return
        t = max(float(frame.t_emit), seq.e.t)
        if rec is not None and seq.e.t >= rec.t_cross:
            self.finish(rec)
            return
        if t <= seq.e.t:
            self._deliver(seq, key, frame, t)
        else:
            # Do not wait for another LiDAR sweep or substep the ball physics.
            episode = self.episode
            def deliver():
                if episode is self.episode:
                    self._deliver(seq, key, frame, t)
            seq.e.schedule_observation(t, deliver)

    def _deliver(self, seq, sensor, fr, t):
        rec = seq.rec if seq.phase == 'flight' else None
        if rec is not None and (rec.id == self.finished_id or t >= rec.t_cross):
            return
        start = time.perf_counter()
        points, idx = observe(fr, seq.e.sensors[sensor].T_bs, sensor)
        prepared = time.perf_counter()
        with torch.no_grad():
            interval = t - self.times[-1] if self.times else .05
            active, zones, ball_logits, self.hidden = _step(
                self.net, points, self.hidden, bool(self.commands), interval)
            action, logp = 0, zones.new_zeros(())
            if active:
                action = int(zones.argmax()) + 1 if self.evaluate else int(Categorical(logits=zones).sample()) + 1
                logp = zones.log_softmax(0)[action-1].clone()
                self.commands.append(action)
                seq.on_prediction(t, action)
            confidence = ball_logits.sigmoid() * (points[:, 5] != 0)
        self.latency.append(((prepared-start)*1000, (time.perf_counter()-start)*1000))
        # Supervision only. Never use the simulator phase or GT to open the motion gate.
        if rec is not None and t >= rec.t_launch:
            scan = perception_stats(fr, idx, confidence, rec.t_launch)
            scan.update(sensor=sensor, ms=round((t-rec.t_launch)*1000), zone=action or None,
                        dispatch_ms=round((seq.e.t-t)*1000, 3))
            if hasattr(seq.e, 'keeper'):
                scan.update(keeper_deg=round(float(seq.e.keeper.angle), 3),
                            motor_target_deg=round(float(seq.e.keeper.target), 3))
            self.scans.append(scan)
            if self.first is None and t > rec.t_launch and scan['kept']:
                self.first = len(self.actions)
        if not self.evaluate:
            labels = torch.zeros(len(points))
            labels[:len(idx)] = torch.from_numpy(fr.entity.ravel()[idx] == 6)
            self.episode.append(dict(points=points, action=action, logp=logp, labels=labels, interval=interval,
                                     moving_count=scan['kept'] if rec is not None and t >= rec.t_launch else 0,
                                     target=-1,
                                     weight=weight(len(self.actions)-self.first) if self.first is not None else 0.))
        self.actions.append(action)
        self.times.append(t)

    def finish(self, rec):
        self.count += 1
        self.finished_id = rec.id
        row = score_commands(self.actions, self.first, int(rec.gt_zone))
        times = [round((t-rec.t_launch)*1000, 3) for t in self.times]
        command_times = [t for t, z in zip(times, self.actions) if z]
        onset = self.scans[-row['scan_count']] if row['scan_count'] else {}
        row.update(shot=self.count, seed=int(self.seed), truth=int(rec.gt_zone),
                   ms=command_times[0] if command_times else None, command_ms=command_times,
                   onset_ms=times[self.first] if self.first is not None else None,
                   onset_acquired_ms=onset.get('acquired_ms'), onset_points=onset.get('kept', 0),
                   onset_sensor=onset.get('sensor'),
                   commands=self.commands, scans=self.scans)
        if self.evaluate:
            self.last_sequence = (self.actions, self.times, self.first)
            self._record(row)
        else:
            # Label only after the final prediction. ShotRecord.gt_zone
            # comes from the physics solver's actual crossing, including spin.
            if self.first is not None:
                for r in self.episode[self.first:]:
                    r['target'] = int(rec.gt_zone) - 1
            future = 0.
            for r, reward in zip(reversed(self.episode), reversed(row['rewards'])):
                future = reward / 10. + .97 * future
                r['return'] = future
            if self.collect_only:
                self.rollouts.append((row, self.episode))
            else:
                self.accept(row, self.episode)
        self.reset()

    def accept(self, row, episode, *, auto_save=True):
        """Only the single learner writes training records and updates weights."""
        if self.collect_only or self.evaluate:
            raise RuntimeError('Only the learner may update the policy')
        self.total += 1
        row.update(total=self.total, shot=self.count)
        if episode:
            self.batch.append(episode)
        if auto_save and self.total % BATCH == 0:
            self.save()
        self._record(row)

    def _record(self, row):
        self.recent.append(row)
        if self.write_log:
            name = 'evaluation' if self.evaluate else 'training'
            with (self.root / (name + '.jsonl')).open('a') as f:
                f.write(json.dumps(dict(row, updates=self.updates, loss=self.loss)) + '\n')

    def save(self):
        if self.evaluate or self.collect_only or not self.batch:
            return
        start = time.perf_counter()
        self.loss = optimize(self.net, self.opt, self.batch)
        self.onset_loss = optimize_onset(self.net, self.onset_opt, self.batch)
        self.updates += 1
        tmp = self.path.with_suffix('.tmp')
        torch.save(dict(version=VERSION, geometry=geometry_id(), model=self.net.state_dict(),
                        source_shots=self.source_shots,
                        onset_optimizer=self.onset_opt.state_dict(), onset_loss=self.onset_loss,
                        optimizer=self.opt.state_dict(), shots=self.total, updates=self.updates, loss=self.loss), tmp)
        os.replace(tmp, self.path)
        self.batch.clear()
        self.last_update_ms = round(1000*(time.perf_counter()-start), 2)

    def close(self):
        try:
            self.save()
        finally:
            if self.lock:
                self.lock.close()

    def diagnostics(self):
        received = [s for r in self.recent for s in r['scans']]
        scans = [s for s in received if s['raw']]
        latency = np.percentile(self.latency, 95, axis=0) if self.latency else (0., 0.)
        return dict(scans=len(scans), received=len(received), detected=sum(s['detected'] for s in scans),
                    top=sum(s['moving_top'] for s in scans), raw=sum(s['raw'] for s in scans),
                    tp=sum(s['tp'] for s in scans), fp=sum(s['fp'] for s in received),
                    roi_misses=sum(not s['kept'] for s in scans), roi_ms=latency[0], predict_ms=latency[1])

    def status(self):
        n = len(self.recent)
        def ratio(key, denominator):
            return f'{sum(r[key] for r in self.recent)/denominator:.1%}' if denominator else '—'
        def count(outcome):
            return sum(r['outcome'] == outcome for r in self.recent)
        scans = sum(r['scan_count'] for r in self.recent)
        last = ({k: v for k, v in self.recent[-1].items() if k not in ('scans', 'rewards')} if n else None)
        return dict(training=not self.evaluate, shots=self.total, updates=self.updates, count=self.count,
                    onset_loss=self.onset_loss,
                    mean_reward=sum(r['reward'] for r in self.recent)/n if n else None,
                    n=n, accuracy=ratio('first_correct', n), scan_accuracy=ratio('scan_correct', scans),
                    emit_rate=ratio('emitted', scans), changes=sum(r['changes'] for r in self.recent)/max(1, n),
                    early=count('early'), missing=count('missing'), late=count('late'), last=last,
                    current=self.commands[-1] if self.commands else None, commands=list(self.commands))
