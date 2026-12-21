"""QR-SAC with a training-only, full-action immediate reward objective."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .zone_qrsac import QRSAC


class AssistedQRSAC(QRSAC):
    """Retain sampled-action Bellman updates and add actor-only supervision.

    The simulator can score all 12 immediate commands on each recorded scan.
    Their future returns can differ, since the next observation includes the
    chosen command. Only the actual transition goes into the critics' replay.
    """
    def __init__(self, actor, *, aux_steps=3, utility_weight=1., nll_weight=.35,
                 kl_weight=.15, first_weight=5., second_weight=3., **kwargs):
        weights = (utility_weight, nll_weight, kl_weight, first_weight, second_weight)
        if type(aux_steps) is not int or aux_steps < 0:
            raise ValueError('Expected a nonnegative auxiliary step count')
        if not all(math.isfinite(w) and w >= 0 for w in weights):
            raise ValueError('Auxiliary weights must be finite and nonnegative')
        super().__init__(actor, **kwargs)
        self.aux_steps = aux_steps
        self.utility_weight = utility_weight
        self.nll_weight = nll_weight
        self.kl_weight = kl_weight
        self.first_weight = first_weight
        self.second_weight = second_weight

    @torch.no_grad()
    def _supervision(self, batch):
        n = len(batch['obs'])
        age, utilities, target = batch['age'], batch['utilities'], batch.get('target')
        if age.shape != (n,) or age.dtype != torch.long:
            raise ValueError('Expected one integer scan age per transition')
        if utilities.shape != (n, 12) or not torch.isfinite(utilities).all():
            raise ValueError('Expected finite immediate utilities for all 12 actions')
        live = age >= 0
        if target is not None:
            if (target.shape != (n,) or target.dtype != torch.long or
                    not ((target[live] >= 0) & (target[live] < 12)).all()):
                raise ValueError('Expected a physical target in 0..11 for each moving scan')
        # A premature command must never teach the future crossing zone.
        weight = torch.where(age == 0, float(self.first_weight),
                             torch.where(age == 1, float(self.second_weight), 1.))
        use = live & (weight > 0)
        if not use.any():
            return None
        if not (self.utility_weight or self.kl_weight or (self.nll_weight and target is not None)):
            return None
        obs = batch['obs'][use]
        weight = weight[use]
        if target is not None:
            target = target[use]
        prior = self.prior(obs).log_softmax(-1)
        utility = utilities[use].to(prior)
        # Subtract a policy-independent baseline, then use one standard
        # late exact-hit reward as the unit. Keep differences between scans.
        utility = (utility - utility.mean(-1, keepdim=True)) / 6.
        return obs, prior, utility, target, weight / weight.sum()

    def _aux_loss(self, obs, prior, utility, target, weight):
        logp = self.actor(obs).log_softmax(-1)
        p = logp.exp()
        loss = (p * (self.kl_weight * (logp - prior) - self.utility_weight * utility)).sum(-1)
        if self.nll_weight and target is not None:
            loss = loss + self.nll_weight * F.nll_loss(logp, target, reduction='none')
        return (loss * weight).sum()

    def update(self, batch):
        if not self.aux_steps:
            return super().update(batch)
        labels = self._supervision(batch)
        stats = super().update(batch)
        if labels is None:
            return dict(stats, aux_steps=0, aux_loss=0.)
        total = 0.
        for _ in range(self.aux_steps):
            self.policy_opt.zero_grad(set_to_none=True)
            loss = self._aux_loss(*labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1., error_if_nonfinite=True)
            self.policy_opt.step()
            total += loss.item()
        return dict(stats, aux_steps=self.aux_steps, aux_loss=total / self.aux_steps)
