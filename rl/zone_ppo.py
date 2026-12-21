"""On-policy PPO for 12-zone commands, with the perception stack held fixed."""
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F


@torch.no_grad()
def _gae(reward, done, value, next_value, gamma=.98, lam=.95):
    """Reset both bootstrap and backwards credit at each shot boundary."""
    keep = (~done).to(reward.dtype) * gamma
    delta = reward + keep * next_value - value
    advantage = torch.empty_like(delta)
    carry = 0.
    for t in reversed(range(len(delta))):
        carry = delta[t] + keep[t] * lam * carry
        advantage[t] = carry
    return advantage, value + advantage


def _policy_loss(ratio, advantage, clip):
    clipped = ratio.clamp(1. - clip, 1. + clip)
    return -torch.minimum(ratio * advantage, clipped * advantage).mean()


class PPO:
    """One update consumes complete shots sampled from this actor, in time order.

    The collector must not change the policy between sampling and update. The
    actor returns deterministic logits, so old log probabilities can be computed
    once before the first gradient step. The critic only sees the same features.
    """
    def __init__(self, actor, *, lr=3e-4, epochs=6, clip=.2, target_kl=.015):
        if epochs < 1 or target_kl <= 0 or not 0. < clip < 1.:
            raise ValueError('Expected positive epochs, target KL and clip in (0, 1)')
        self.actor = actor
        self.critic = nn.Sequential(nn.Linear(33, 64), nn.Tanh(), nn.Linear(64, 64),
                                    nn.Tanh(), nn.Linear(64, 1))
        self.actor_opt = torch.optim.Adam([p for p in actor.parameters() if p.requires_grad], lr=lr)
        self.value_opt = torch.optim.Adam(self.critic.parameters(), lr=3e-3)
        self.epochs, self.clip, self.target_kl = epochs, clip, target_kl

    def update(self, batch):
        obs, action = batch['obs'], batch['action']
        reward, done = batch['reward'], batch['done']
        if not len(obs) or not done[-1]:
            raise ValueError('PPO requires complete, nonempty shots')
        if not torch.isfinite(reward).all():
            raise ValueError('Expected finite rewards')
        with torch.no_grad():
            old = Categorical(logits=self.actor(obs))
            old_logp = old.log_prob(action)
            # Use units of 10 reward points for the value regression only.
            advantage, target = _gae(reward * .1, done, self.critic(obs).squeeze(-1),
                                     self.critic(batch['next_obs']).squeeze(-1))
            std = advantage.std(unbiased=False)
            if std > 1.e-6:
                advantage = (advantage - advantage.mean()) / std

        # Full batches are small. Train the value function for all epochs, even
        # if the exact categorical KL stops actor updates early.
        steps, kl = 0, 0.
        for _ in range(self.epochs):
            value_loss = F.mse_loss(self.critic(obs).squeeze(-1), target)
            self.value_opt.zero_grad(set_to_none=True)
            value_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 1., error_if_nonfinite=True)
            self.value_opt.step()
            if kl >= self.target_kl:
                continue
            dist = Categorical(logits=self.actor(obs))
            ratio = (dist.log_prob(action) - old_logp).exp()
            policy_loss = _policy_loss(ratio, advantage, self.clip)
            entropy = dist.entropy().mean()
            self.actor_opt.zero_grad(set_to_none=True)
            (policy_loss - .005 * entropy).backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), .5, error_if_nonfinite=True)
            self.actor_opt.step()
            steps += 1
            with torch.no_grad():
                new = Categorical(logits=self.actor(obs))
                kl = float(torch.distributions.kl_divergence(old, new).mean().clamp_min(0.))
        return dict(policy_loss=policy_loss.item(), value_loss=value_loss.item(),
                    entropy=entropy.item(), kl=kl, steps=steps)
