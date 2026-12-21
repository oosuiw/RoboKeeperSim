"""Frozen ROI perception and a trainable discrete controller for simulation replay."""
import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from .ball_direction import BallDirection
from .p2 import Trainer, _step


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_perception(checkpoint):
    with tempfile.TemporaryDirectory() as tmp:
        trainer = Trainer(tmp, checkpoint=checkpoint, evaluate=True, write_log=False)
        try:
            if not isinstance(getattr(trainer.net, 'direction', None), BallDirection):
                raise ValueError('Expected supervised ball-only weights')
            return trainer.net.eval().requires_grad_(False)
        finally:
            trainer.close()


class ZoneActor(nn.Module):
    """Start exactly at the supervised policy. No kick age, GT, or body features."""
    def __init__(self, direction, detail_dim=0, *, policy="standard"):
        super().__init__()
        self.detail_dim = detail_dim
        self.obs_dim = 33 + detail_dim
        self.prior = copy.deepcopy(direction).requires_grad_(False)
        self.policy = policy
        if policy == 'evidence':
            from .zone_residual import EvidenceResidual
            self.residual = EvidenceResidual(self.obs_dim)
        elif policy == 'standard':
            self.residual = nn.Sequential(nn.Linear(self.obs_dim + 12, 64), nn.SiLU(), nn.Linear(64, 12))
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
        else:
            raise ValueError(f'Unknown command policy {policy}')

    def train(self, mode=True):
        super().train(mode)
        self.prior.eval()
        if hasattr(self, 'ordinal'):
            self.ordinal.eval()
        return self

    def attach_ordinal(self, expert, blend):
        """Optionally combine the existing predictor and a frozen ordinal calibration."""
        from .zone_detail import DETAIL_DIM
        if self.detail_dim != DETAIL_DIM or not 0. < blend <= 1.:
            raise ValueError('Ordinal calibration needs surface features and a blend in (0,1]')
        self.ordinal = expert.eval().requires_grad_(False)
        self.blend = blend

    def forward(self, obs):
        logits = self.prior(obs[..., :21])
        if hasattr(self, 'ordinal'):
            calibrated = self.ordinal(obs[..., :-12])
            logits = logits.lerp(calibrated, self.blend)
        correction = self.residual(torch.cat((obs, logits.softmax(-1)), -1))
        return logits + correction


def observation(features, previous):
    one_hot = F.one_hot(previous.clamp_min(0), 12) * (previous >= 0).unsqueeze(-1)
    return torch.cat((features, one_hot.to(features)), -1)


def _roi_frame(points):
    # Match observe(): an empty scan advances the clock, with a masked row
    # so the onset detector can still compare both earlier scans.
    return points if len(points) else points.new_zeros((1, points.shape[1]))


def _align_gap(direction, features, previous_state, state, intervals):
    """Recompute the ball reference for one lost scan in an alternating 20 Hz stream.

    Only the direction head's historical median changes. Never synthesize a
    detection, a point, or a command for a missing frame. Use the standard
    features during warm-up or when more than one scan may be missing.
    """
    if previous_state is None or len(intervals) != 8:
        return features
    ticks = [round(dt * 20) for dt in reversed(intervals)]
    if ticks.count(1) != 7 or ticks.count(2) != 1:
        return features
    missing = ticks.index(2) + 1
    # DirectionHead.features reads slots 0,2,4 of the oldest-first history.
    # A lost frame shifts older slots by one. Drop an unavailable reference
    # instead of substituting a return from the opposite sensor.
    slots = [8 - age + int(age > missing) for age in (8, 6, 4) if age != missing]
    history = previous_state[0][1].clone()
    anchor = history[:, slots, :3].quantile(.5, dim=1)
    history[:, :5:2, :3] = anchor[:, None]
    current = state[0][1][:, -1:]
    aligned, _ = direction.features(current, history)
    return aligned.reshape_as(features)


def _align_onset(net, state, interval, recent):
    """Experimental 20 Hz alternating sensors only. No output for a gap.

    Advance only detector memory with the last ROI from the missing side.
    Ignore that step's decision and leave all direction history untouched.
    """
    if len(recent) != 2 or not .075 < interval < .125:
        return state
    _, _, _, shadow = _step(net, recent[0], state, False, .05)
    return state[0], shadow[1], shadow[2]


@torch.no_grad()
def encode(net, rows, *, detail=False, align_gaps=False, align_onset=False):
    """Replay all scans through the production gate before reading motion labels."""
    if not rows:
        raise ValueError('Empty shot')
    features = []
    def remember(module, inputs):
        features.append(inputs[0].reshape(21).clone())
    handle = net.direction.register_forward_pre_hook(remember)
    intervals, recent = [], []
    state, started, start, last = None, False, len(rows), None
    try:
        for i, row in enumerate(rows):
            now = float(row['ms'])
            dt = .05 if last is None else (now - last) / 1000.
            if dt < 0:
                raise ValueError('Out-of-order scans')
            if align_onset and not started:
                state = _align_onset(net, state, dt, recent)
                del features[i:]  # Ignore the pre-hook output of the detector-only step.
                recent = [*recent[-1:], _roi_frame(row['points'])]
            previous_state = state
            started, _, _, state = _step(net, _roi_frame(row['points']), state, started, dt)
            if align_gaps and previous_state is not None:
                intervals = [*intervals[-7:], dt]
                features[-1] = _align_gap(net.direction, features[-1], previous_state, state, intervals)
            if started:
                start = min(start, i)
            last = now
    finally:
        handle.remove()
    first = next((i for i, row in enumerate(rows) if row['moving_count']), len(rows))
    target = int(rows[first]['target']) if first < len(rows) else -1
    if first < len(rows) and (not 0 <= target < 12 or
                              any(int(row['target']) != target for row in rows[first:])):
        raise ValueError('Inconsistent physical crossing zone')
    acquired = rows[first].get('acquired') if first < len(rows) else None
    item = dict(features=torch.stack(features), start=start, first=first, target=target,
                acquire_ms=min(acquired) if acquired else None,
                emit_ms=float(rows[start]['ms']) if start < len(rows) else None,
                count=int(rows[first]['moving_count']) if first < len(rows) else 0)
    if detail:
        from .zone_detail import detail_features
        item['detail'] = detail_features(net.direction, [r['points'] for r in rows])
    item['times_ms'] = [float(r['ms']) for r in rows]
    return item


def encode_files(net, paths, *, detail=False):
    result = []
    for path in paths:
        rows = torch.load(path, map_location='cpu', weights_only=True)
        item = dict(encode(net, rows, detail=detail), file=str(path), sha256=file_digest(path))
        sidecar = Path(path).with_suffix('.json')
        if sidecar.exists():
            meta = json.loads(sidecar.read_text())
            # Metadata for grouping and split checks, never part of the actor input.
            item['sensor_mode'] = meta.get('ball_response', 'unspecified')
            if 'seed' in meta and 'index' in meta:
                item['shot_id'] = (int(meta['seed']), int(meta['index']))
            if 'zone' in meta and item['target'] >= 0 and int(meta['zone']) != item['target'] + 1:
                raise ValueError(f'Inconsistent physical crossing zone: {path}')
        result.append(item)
    return result


def greedy_command(scores, previous, before_previous, reversal_margin=0.):
    """Optionally suppress a weak one-zone A-B-A reversal after two outputs.

    No minimum hold time. First commands, immediate corrections, substantial
    changes, and strong contrary evidence always use the current argmax.
    """
    best = scores.argmax(-1)
    if not reversal_margin:
        return best
    returning = (best == before_previous) & ((best - previous).abs() == 1) & (previous >= 0)
    prior = scores.gather(-1, previous.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return torch.where(returning & (scores.amax(-1) - prior < reversal_margin), previous, best)


@torch.no_grad()
def rollout(actor, shots, *, generator=None, reward_mode="classic", auxiliary=False):
    """Resample commands per policy. Only the underlying sensor stream is fixed.

    Return contiguous trajectories, with no bootstrapping across shot boundaries.
    No generator means deterministic argmax evaluation.
    """
    from .zone_reward import correction_reward, p3_reward, responsive_reward, zone_reward
    scorer = {"classic": zone_reward, "correction": correction_reward,
              "responsive": responsive_reward, "p3": p3_reward}[reward_mode]
    from torch.nn.utils.rnn import pad_sequence

    def frames(s):
        x = s['features']
        if getattr(actor, 'detail_dim', 0):
            if 'detail' not in s or s['detail'].shape != (len(x), actor.detail_dim):
                raise ValueError('Expected matching ball detail features in replay')
            x = torch.cat((x, s['detail']), -1)
        return x[s['start']:]
    sequences = [frames(s) for s in shots]
    lengths = torch.tensor([len(x) for x in sequences])
    if not len(sequences) or not lengths.any():
        return None, [[] for _ in shots], [0.] * len(shots)
    padded = pad_sequence(sequences, batch_first=True)
    # In P3 replay P2 is private context, never an action or a reward.
    p3 = reward_mode == "p3"
    prev = torch.tensor([s['p2'] for s in shots]) if p3 else torch.full_like(lengths, -1)
    initial = prev
    older = torch.full_like(lengths, -1)
    commands = []
    for t in range(padded.shape[1]):
        live = lengths > t
        logits = actor(observation(padded[live, t], prev[live]))
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Non-finite command logits')
        action = torch.full_like(lengths, -1)
        margin = getattr(actor, 'reversal_margin', 0.)
        if generator is None:
            action[live] = greedy_command(logits, prev[live], older[live], margin)
        else:
            if margin and not p3:
                raise ValueError('Reversal suppression is for deterministic evaluation only')
            action[live] = torch.multinomial(logits.softmax(-1), 1, generator=generator).flatten()
        commands.append(action)
        older, prev = prev, action
    actions = torch.stack(commands, 1)
    previous = F.pad(actions[:, :-1], (1, 0), value=-1)
    clock = torch.arange(actions.shape[1])[None, :]
    live = clock < lengths[:, None]
    age = clock + torch.tensor([s['start'] - s['first'] for s in shots])[:, None]
    target = torch.tensor([s['target'] for s in shots])[:, None]
    # Reversal suppression is a deterministic inference rule. During sampling
    # score the actual sampled commands, including any reversals.
    history = F.pad(previous[:, :-1], (1, 0), value=-1) if p3 else None
    extra = (history,) if p3 else ()
    reward = scorer(actions, target, previous, age, *extra).masked_fill(~live, 0.)
    context = previous.clone()
    context[:, 0] = initial
    obs = observation(padded, context)[live]
    done = (clock == lengths[:, None]-1)[live]
    after = obs.roll(-1, 0)
    after[done] = 0.
    batch = dict(obs=obs, next_obs=after, action=actions[live], reward=reward[live], done=done)
    if auxiliary:
        # This is a training label, never appended to an observation. Only the
        # immediate score is known for all actions; future states are not reused.
        tick = age[live]
        gt = target.expand_as(actions)[live].masked_fill(tick < 0, -1)
        utilities = scorer(torch.arange(12)[None, :], gt[:, None], previous[live][:, None],
                           tick[:, None], *((history[live][:, None],) if p3 else ()))
        batch.update(utilities=utilities, target=gt, age=tick)
    return batch, [a[:n].tolist() for a, n in zip(actions, lengths)], reward.sum(1).tolist()


def evaluate(actor, shots):
    """Include early, delayed and silent shots as first-command failures."""
    _, commands, returns = rollout(actor, shots)
    records = []
    for s, cmds, score in zip(shots, commands, returns):
        first, start, target = s['first'], s['start'], s['target']
        quiet = target < 0
        on = not quiet and start == first
        error = abs(cmds[0] - target) if on else None
        changes = [abs(a - b) for a, b in zip(cmds, cmds[1:])]
        at = [cmds[i-start] if start <= i < len(s['features']) else -1
              for i in range(first, first+3)]
        status = ('false' if cmds else 'quiet') if quiet else (
            'miss' if not cmds else 'early' if start < first else 'on' if on else 'late')
        records.append(dict(file=s.get('file'), status=status, truth=target+1,
                            actions=[a+1 for a in cmds], reward=score, first_error=error,
                            fast=s.get('acquire_ms') is not None and 0 <= s['acquire_ms'] <= 10,
                            first_exact=error == 0, near=on and error <= 1,
                            second=not quiet and at[1] == target,
                            third=not quiet and at[2] == target,
                            changes=sum(c > 0 for c in changes), travel=sum(changes),
                            big=sum(c >= 3 for c in changes),
                            correct=sum(a == target for a in cmds[max(0, first-start):]),
                            scans=len(s['features'])-first))
    return summarize(records), records


def summarize(records):
    flying = [r for r in records if r['truth']]
    n = len(flying)
    def total(k):
        return sum(r[k] for r in flying)
    errors = [r['first_error'] for r in flying if r['first_error'] is not None]
    return dict(n=n, quiet_cases=len(records)-n,
                **{k: sum(r['status'] == k for r in records)
                   for k in ('early', 'late', 'miss', 'on', 'false')},
                **{k: total(k) for k in ('first_exact','near','second','third','correct','scans')},
                **{k: total(k)/max(n,1) for k in ('reward','changes','travel','big')},
                first_mae=sum(errors)/len(errors) if errors else None,
                scan_rate=total('correct')/max(total('scans'), 1))


class ZoneEnsemble(nn.Module):
    """Average scores from seeds that share perception and command history."""
    def __init__(self, members, first_count=0, reversal_margin=0.):
        super().__init__()
        if first_count and not 0 < first_count < len(members):
            raise ValueError('Expected separate first and follow-up members')
        if not math.isfinite(reversal_margin) or reversal_margin < 0:
            raise ValueError('Expected a finite nonnegative reversal margin')
        self.reversal_margin = reversal_margin
        self.first_count = first_count
        if not members or len({m.detail_dim for m in members}) != 1:
            raise ValueError('Ensemble requires matching input dimensions')
        self.members = nn.ModuleList(members)
        self.detail_dim = members[0].detail_dim
        self.obs_dim = members[0].obs_dim

    def forward(self, obs):
        def average(team, rows):
            return torch.stack([actor(rows) for actor in team]).mean(0)

        if not self.first_count:
            return average(self.members, obs)
        # An empty previous command is the only signal for the first decision.
        # A misfire or delay must never reset the policy using the true kick time.
        first = ~obs[..., -12:].bool().any(-1)
        result = obs.new_empty((*obs.shape[:-1], 12))
        for use, team in ((first, self.members[:self.first_count]),
                          (~first, self.members[self.first_count:])):
            if use.any():
                result[use] = average(team, obs[use])
        return result


def _load_member(net, source, state):
    if state.get('version') != 1 or state.get('warm_sha256') != source:
        raise ValueError('Controller was trained with a different warm start')
    actor = ZoneActor(net.direction, state.get('detail_dim', 0),
                      policy=state.get('policy', 'standard'))
    if 'ordinal' in state:
        from .zone_ordinal import OrdinalExpert
        expert = OrdinalExpert()
        expert.load_state_dict(state['ordinal'])
        actor.attach_ordinal(expert, state['blend'])
    actor.residual.load_state_dict(state['residual'])
    return actor


def load_actor(net, warm_sha256, checkpoint=None):
    if checkpoint is None:
        actor = ZoneActor(net.direction)
    else:
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        if state.get('version') == 2:
            if state.get('warm_sha256') != warm_sha256:
                raise ValueError('Bundle requires a different warm start')
            source = state['training_sha256']
            actor = ZoneEnsemble([_load_member(net, source, m) for m in state['members']],
                                 state.get('first_count', 0), state.get('reversal_margin', 0.))
        else:
            actor = _load_member(net, warm_sha256, state)
    return actor.eval().requires_grad_(False)


def bundle_controllers(warm, checkpoints, destination, *, gate=None, followup=(),
                       reversal_margin=0.):
    """Bind frozen controllers to their training perception or a gate-only update.

    Retain the original training fingerprints. A new gate requires freshly
    encoded episodes. This function never re-labels old replay caches.
    """
    source = file_digest(warm)
    net = load_perception(warm)
    if gate is not None:
        updated = load_perception(gate)
        def outside_gate(model):
            return {k: v for k, v in model.state_dict().items() if not k.startswith('onset.')}
        old, new = outside_gate(net), outside_gate(updated)
        if old.keys() != new.keys() or any(not torch.equal(v, new[k]) for k, v in old.items()):
            raise ValueError('Only onset weights may differ from training perception')
        if getattr(net, 'require_observation', False) != getattr(updated, 'require_observation', False):
            raise ValueError('Observation validity rules must match')
    checkpoints, followup = list(checkpoints), list(followup)
    if not checkpoints:
        raise ValueError('Missing first command policy')
    first_count = len(checkpoints) if followup else 0
    checkpoints.extend(followup)
    members = [torch.load(p, weights_only=True, map_location='cpu') for p in checkpoints]
    ZoneEnsemble([_load_member(net, source, m) for m in members], first_count, reversal_margin)
    payload = dict(version=2, training_sha256=source, warm_sha256=file_digest(gate or warm),
                   first_count=first_count, members=members, reversal_margin=reversal_margin,
                   member_sha256=[file_digest(p) for p in checkpoints])
    with Path(destination).open('xb') as f:
        torch.save(payload, f)


class ZoneStream:
    """One camera-independent, ROI-only policy per stream. Reset at shot boundaries."""
    def __init__(self, warm, checkpoint=None, *, align_gaps=False, align_onset=False):
        self.align_onset = align_onset
        self.align_gaps = align_gaps
        self.net = load_perception(warm)
        self.actor = load_actor(self.net, file_digest(warm), checkpoint)
        self.reset()

    def reset(self):
        self.state, self.previous, self.older = None, -1, -1
        self.clouds = []
        self.intervals, self.recent = [], []

    @torch.no_grad()
    def step(self, points, interval=.05):
        """Use actual scan intervals. Return 0 until motion, then a zone 1..12."""
        points = _roi_frame(points)
        if self.align_onset and self.previous < 0:
            self.state = _align_onset(self.net, self.state, interval, self.recent)
            self.recent = [*self.recent[-1:], points.clone()]
        previous_state = self.state
        features = []
        hook = self.net.direction.register_forward_pre_hook(
            lambda module, args: features.append(args[0].reshape(1, 21)))
        try:
            active, _, _, self.state = _step(self.net, points, self.state, self.previous >= 0, interval)
        finally:
            hook.remove()
        if self.actor.detail_dim:
            # Advanced indexing owns the selected rows, so the caller can reuse its buffer.
            keep = self.net.direction.select(points)
            self.clouds = [*self.clouds[-8:], points[keep, :6]]
        if self.align_gaps and previous_state is not None:
            self.intervals = [*self.intervals[-7:], interval]
        if not active:
            return 0
        current = features[0]
        if self.align_gaps:
            current = _align_gap(self.net.direction, current, previous_state, self.state, self.intervals)
        if self.actor.detail_dim:
            from .zone_detail import selected_detail
            detail = selected_detail(self.clouds)[-1:]
            current = torch.cat((current, detail), -1)
        obs = observation(current, torch.tensor([self.previous]))
        action = greedy_command(self.actor(obs), torch.tensor([self.previous]),
                                torch.tensor([self.older]), getattr(self.actor, 'reversal_margin', 0.))
        self.older, self.previous = self.previous, int(action.item())
        return self.previous + 1
