"""Optional ordinal calibration from frozen, causal ball-surface features.

The expert is stateless. Its 53 inputs are the 21 direction features followed
by 32 zone_detail features for the same scan. Both already include only past
and current selected ball returns. Neither previous commands nor onset timing
are needed. The caller decides how to combine these scores with a policy.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .ball_direction import BallDirection


class OrdinalExpert(nn.Module):
    """Predict an angular centre and a positive width over 12 ordered zones."""
    def __init__(self):
        super().__init__()
        # Embed the frozen 21-input warm readout, not its point selector or gate.
        self.warm = BallDirection().model.requires_grad_(False)
        mirror = torch.ones(21)
        mirror[[2, 4, 6, 12, 14, 18]] = -1
        self.register_buffer('mirror', mirror)
        self.register_buffer('sign', torch.tensor([-1.] * 11 + [1.] * 15 + [-1., 1.]))
        self.register_buffer('center', torch.zeros(28))
        self.register_buffer('spread', torch.ones(28))
        self.register_buffer('zones', torch.arange(12, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(28, 64), nn.SiLU(), nn.Dropout(.12),
                                 nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _project(self, ball):
        if ball.ndim != 2 or ball.size(-1) != 53:
            raise ValueError('Expected [N, 53] ball features')
        x, d = ball[:, :21], ball[:, 21:]
        # Preserve centimetre shifts between observations of the same sensor.
        # Bound extrapolation for small or negative longitudinal displacement.
        reference_y = x[:, 4] / 10.
        baseline = (d[:, 13] * .5).clamp_min(.15)
        odd = (x[:, 2], x[:, 4] * .8, d[:, 0].sign(), x[:, 12] * 2., x[:, 14] * 2.,
               d[:, 14], d[:, 25], reference_y + (8.4 / 24.) * d[:, 14] / baseline,
               reference_y + (8.4 / 24.) * d[:, 25] / baseline, (d[:, 18] + d[:, 19]) * .5,
               x[:, 2] / (x[:, 3].clamp_min(.5) + .2))
        even = (x[:, 3], x[:, 5], x[:, 10], x[:, 13], x[:, 15], 4. * x[:, 0],
                x[:, 1].clamp_min(.04), d[:, 13], d[:, 15], d[:, 17], d[:, 24],
                x[:, 16], x[:, 7], x[:, 8], x[:, 9])
        surface = torch.stack(odd + even, -1).clamp(-3., 3.)

        # Remove any left/right bias in the frozen prior's two summary inputs.
        both = torch.stack((x, x * self.mirror), 1)
        lateral, vertical, uncertainty = self.warm(both).unbind(-1)
        theta = torch.atan2(both[..., 2] + .2 * lateral,
                            (both[..., 3] + .25 * vertical).clamp_min(.035))
        signed = (theta[:, 1] - theta[:, 0]) * (2. / math.pi)
        width = (F.softplus(uncertainty) + .08).log().mean(1)
        return torch.cat((surface, signed[:, None], width[:, None]), 1)

    def _distribution(self, features):
        both = torch.stack((features, features * self.sign), 1)
        x = ((both - self.center) / self.spread).clamp(-3., 3.)
        left, up, noise = self.net(x).unbind(-1)
        lateral = features[:, 0] + .45 * (left[:, 0] - left[:, 1])
        height = features[:, 11] + .4 * (up[:, 0] + up[:, 1])
        mean = 5.5 - torch.atan2(lateral, height.clamp_min(.06)) * (12. / math.pi)
        scale = F.softplus(noise.mean(1)) + .1
        distance = (self.zones - mean[:, None]) / scale[:, None]
        scores = -(distance.square() + .04).sqrt()
        return scores, mean, torch.stack((lateral, height), -1)

    def _scores(self, features):
        return self._distribution(features)[0]

    def forward(self, ball):
        return self._scores(self._project(ball))


def _examples(shots):
    values, targets, ages = [], [], []
    for shot in shots:
        first, start, zone = shot['first'], shot['start'], shot['target']
        x, d = shot['features'], shot['detail']
        if x.shape != (len(x), 21) or d.shape != (len(x), 32):
            raise ValueError('Expected aligned direction and detail frames')
        if not (0 <= first <= len(x) and 0 <= start <= len(x)):
            raise ValueError('Invalid onset or gate index')
        begin = max(first, start)
        if begin == len(x):
            continue
        if not 0 <= zone < 12:
            raise ValueError('Missing physical crossing zone after movement')
        values.append(torch.cat((x[begin:], d[begin:]), 1))
        targets.append(torch.full((len(x) - begin,), zone, dtype=torch.long))
        ages.append(torch.arange(begin, len(x)) - first)
    if not values:
        raise ValueError('Need at least one issued command after movement')
    return torch.cat(values), torch.cat(targets), torch.cat(ages)


def _endpoint_labels(shots):
    # The simulator plane is available only for supervised training. Captures
    # without sidecars retain their discrete target and no endpoint penalty.
    expected = []
    for shot in shots:
        n = len(shot['features']) - max(shot['start'], shot['first'])
        endpoint = shot.get('crossing_y_dz')
        row = (*endpoint, 1.) if endpoint is not None else (0., 0., 0.)
        expected.extend([row] * n)
    gt = torch.tensor(expected, dtype=torch.float32)
    if gt.ndim != 2 or gt.shape[1] != 3 or not torch.isfinite(gt).all() or not gt[:, 2].any():
        raise ValueError('Missing or invalid simulator crossing labels')
    angle = 5.5 - torch.atan2(gt[:, 0], gt[:, 1]) * (12. / math.pi)
    return gt, angle.clamp(0., 11.)


def fit_ordinal(direction, shots, seed, *, epochs=28, crossing=False):
    """Fit on CPU using physical zone labels. Preserve the warm model and RNG."""
    if not isinstance(direction, BallDirection):
        raise ValueError('Expected a ball-only direction model')
    if type(epochs) is not int or epochs < 1:
        raise ValueError('Expected a positive number of epochs')
    ball, y, age = _examples(shots)
    if crossing:
        gt, angle = _endpoint_labels(shots)
    if not torch.isfinite(ball).all():
        raise ValueError('Non-finite ball features')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        expert = OrdinalExpert()
        expert.warm.load_state_dict(direction.model.state_dict())
        with torch.no_grad():
            x = expert._project(ball)
            expert.center.copy_(x.mean(0) * (expert.sign > 0))
            expert.spread.copy_(((x - expert.center).square().mean(0) + .09).sqrt())
            prior = direction(ball[:, :21]).softmax(-1)
            truth = (expert.zones >= y[:, None]).float()
            weight = torch.where(age == 0, 4., torch.where(age == 1, 2., 1.))
        optimizer = torch.optim.AdamW(expert.net.parameters(), lr=.0035, weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0003)
        for _ in range(epochs):
            for idx in torch.randperm(len(x)).split(256):
                logits, mean, point = expert._distribution(x[idx])
                logp = logits.log_softmax(-1)
                nll = F.nll_loss(logp, y[idx], reduction='none')
                # Ranked probability score penalizes crossing many zone boundaries.
                ranked = (logp.exp().cumsum(1) - truth[idx]).square().sum(1)
                anchor = F.kl_div(logp, prior[idx], reduction='none').sum(1)
                objective = nll + ranked + .1 * anchor
                if crossing:
                    pos = F.smooth_l1_loss(point, gt[idx, :2], beta=.09, reduction='none').sum(-1)
                    angular = F.smooth_l1_loss(mean, angle[idx], beta=.25, reduction='none')
                    objective = objective + gt[idx, 2] * (.5 * pos + .7 * angular)
                loss = (objective * weight[idx]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(expert.net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            schedule.step()
    return expert.eval()
