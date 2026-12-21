"""Discrete quantile-regression SAC for the 12-zone command policy.

The gate is external. Each replay transition starts at an actual command and
contains only causal ball features and the previous command in its observation.
The supervised actor is a fixed prior, never a source of reward labels.
"""
import copy

import torch
from torch import nn


class _Critic(nn.Module):
    """Share the value of similar corrections across all 12 ordered zones."""
    def __init__(self, atoms, obs_dim=33):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(obs_dim, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(32 + 5, 48), nn.SiLU(), nn.Linear(48, atoms))
        self.register_buffer('zones', torch.arange(12, dtype=torch.float))

    def forward(self, obs, prior):
        # The last 12 columns are all zero for the first issued command.
        previous = obs[:, -12:]
        jump = self.zones * previous.sum(-1, keepdim=True) - previous @ self.zones[:, None]
        delta = self.zones - prior @ self.zones[:, None]
        action = torch.stack((prior, delta / 6., delta.abs() / 6.,
                              jump.abs() / 6., previous), -1)
        state = self.state(obs)[:, None].expand(-1, 12, -1)
        return self.head(torch.cat((state, action), -1))


def _quantile_loss(prediction, returns, probability):
    """Huber quantile regression against the full action/atom mixture.

    prediction [B,N], returns [B,12,N], probability [B,12]. Averaging the
    action values before computing the loss would collapse between-action risk.
    """
    tau = (torch.arange(prediction.shape[1], device=prediction.device) + .5) / prediction.shape[1]
    error = returns[:, :, None, :] - prediction[:, None, :, None]
    absolute = error.abs()
    huber = torch.where(absolute <= 1., .5 * error.square(), absolute - .5)
    weights = (tau[:, None] - (error.detach() < 0).float()).abs()
    return ((huber * weights).mean((-2, -1)) * probability).sum(-1).mean()


class QRSAC:
    """Warm-started discrete SAC. Both soft targets and actor use the same KL cost."""
    def __init__(self, actor, *, gamma=.98, alpha=.10, anchor=1., atoms=16,
                 capacity=32768, batch_size=128, updates=6, expand_actions=False):
        if min(capacity, atoms, batch_size, updates) < 1 or not 0 <= gamma <= 1:
            raise ValueError('Invalid replay or discount configuration')
        if alpha < 0 or anchor < 0:
            raise ValueError('Negative entropy or KL coefficient')
        self.actor = actor
        self.prior = copy.deepcopy(actor).eval().requires_grad_(False)
        self.obs_dim = getattr(actor, 'obs_dim', 33)
        self.critics = nn.ModuleList([_Critic(atoms, self.obs_dim) for _ in range(2)])
        self.targets = copy.deepcopy(self.critics).eval().requires_grad_(False)
        self.policy_opt = torch.optim.Adam(actor.parameters(), lr=2.e-4)
        self.value_opt = torch.optim.Adam(self.critics.parameters(), lr=.002)
        self.gamma, self.alpha, self.anchor = gamma, alpha, anchor
        self.capacity, self.batch_size, self.updates = capacity, batch_size, updates
        self.expand_actions = expand_actions
        self.replay = {}
        self.position = self.size = self.steps = 0

    @torch.no_grad()
    def _remember(self, batch):
        n = len(batch['obs'])
        if not n:
            raise ValueError('Empty replay batch')
        for key, shape in [('obs', (n, self.obs_dim)), ('next_obs', (n, self.obs_dim)),
                           ('action', (n,)), ('reward', (n,)), ('done', (n,))]:
            x = batch[key]
            if x.shape != shape or not torch.isfinite(x).all():
                raise ValueError(f'Invalid transition field {key}')
        if batch['done'].dtype != torch.bool or batch['action'].dtype != torch.long:
            raise ValueError('Expected bool done and int64 action')
        if not ((batch['action'] >= 0) & (batch['action'] < 12)).all():
            raise ValueError('Expected zero-based zone actions')
        count = min(n, self.capacity)
        ids = (torch.arange(count) + self.position) % self.capacity
        for key in ('obs', 'next_obs', 'action', 'reward', 'done'):
            x = batch[key]
            if key not in self.replay:
                self.replay[key] = x.new_empty((self.capacity, *x.shape[1:]))
            self.replay[key][ids] = x[-count:]
        self.position = (self.position + count) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def _distribution(self, obs):
        logp = self.actor(obs).log_softmax(-1)
        prior = self.prior(obs).log_softmax(-1)
        cost = self.alpha * logp + self.anchor * (logp - prior)
        return logp.exp(), prior.exp(), cost

    @torch.no_grad()
    def _backup(self, batch):
        obs = batch['next_obs']
        probability, prior, cost = self._distribution(obs)
        a, b = (target(obs, prior) for target in self.targets)
        # Keep all atoms of the lower-mean distribution per candidate action.
        lower = torch.where(a.mean(-1, True) <= b.mean(-1, True), a, b)
        soft = lower - cost[:, :, None]
        continuation = torch.where(batch['done'][:, None, None], 0., self.gamma * soft)
        return batch['reward'][:, None, None] + continuation, probability

    def update(self, batch):
        if self.expand_actions:
            from .zone_replay import expand_early
            batch = expand_early(batch)
        self._remember(batch)
        total_q = total_pi = 0.
        for _ in range(self.updates):
            ids = torch.randint(self.size, (self.batch_size,))
            sample = {key: value[ids] for key, value in self.replay.items()}
            obs = sample['obs']
            target, weight = self._backup(sample)
            probability, prior, cost = self._distribution(obs)
            q1, q2 = (critic(obs, prior) for critic in self.critics)
            index = (torch.arange(len(ids)), sample['action'])
            q_loss = sum(_quantile_loss(q[index], target, weight) for q in (q1, q2))
            self.value_opt.zero_grad(set_to_none=True)
            q_loss.backward()
            nn.utils.clip_grad_norm_(self.critics.parameters(), 5., error_if_nonfinite=True)
            self.value_opt.step()

            value = torch.minimum(q1.detach().mean(-1), q2.detach().mean(-1))
            policy_loss = (probability * (cost - value)).sum(-1).mean()
            self.policy_opt.zero_grad(set_to_none=True)
            policy_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1., error_if_nonfinite=True)
            self.policy_opt.step()
            with torch.no_grad():
                for slow, current in zip(self.targets.parameters(), self.critics.parameters()):
                    slow.lerp_(current, .02)
            self.steps += 1
            total_q += float(q_loss.detach())
            total_pi += float(policy_loss.detach())
        return dict(critic_loss=total_q / self.updates, actor_loss=total_pi / self.updates,
                    replay_size=self.size, updates=self.steps)
