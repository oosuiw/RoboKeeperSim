"""Optional ordinal zone head on causal, probability-weighted ROI moments."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


class DirectionHead(nn.Module):
    """Predict a distribution across the 12 ordered zones, never a motion flag.

    Inputs are pooled returns, not fitted tracks. No scan counter relative to
    a kick, ball label, scene pose, or known launch location enters this head.
    """
    history = 8

    def __init__(self, *, members=1):
        super().__init__()
        if members < 1:
            raise ValueError('Need at least one direction readout')
        self.model = nn.Sequential(nn.Linear(21, 32), nn.SiLU(), nn.Linear(32, 32),
                                   nn.SiLU(), nn.Linear(32, 3))

        # All members share the causal frame history and point encoder.
        self.extra = nn.ModuleList(copy.deepcopy(self.model) for _ in range(members - 1))

    @staticmethod
    def pool(points, ball_logits, index, count):
        """Two soft views of the same returns, emphasizing confidence or proximity."""
        def total(values):
            return values.new_zeros(count, values.size(1)).index_add_(0, index, values)

        xyz = points[:, :3] * points.new_tensor([9., 1., 1.])
        prob = ball_logits.sigmoid()[:, None] * (points[:, 5:6] != 0)
        # The common offset in the exponent keeps distant weights in range.
        # Both views use every real point, without masking by range/score.
        depth = 8. - xyz[:, :1]
        weight = prob.pow(4) * (2. * depth).exp()
        mass = total(weight).clamp_min(1.e-6)
        data = torch.cat((xyz, points[:, 3:4], points[:, 5:6]), 1)
        avg = total(data * weight) / mass
        variance = total(weight * (xyz - avg[index, :3]).square()) / mass
        near = prob * (6. * depth).exp()
        alternate = total(near * xyz) / total(near).clamp_min(1.e-6)
        return torch.cat((avg, variance.clamp_min(1.e-12).sqrt(), alternate,
                          total(prob.pow(3))), 1)

    def features(self, moments, history=None):
        """Use the same left padding for streaming inference and padded batches."""
        if history is None:
            history = moments[:, :1].expand(-1, self.history, -1)
        stream = torch.cat((history, moments), 1)
        frames = stream.unfold(1, self.history + 1, 1).transpose(-1, -2)
        # Alternating sensors usually give the same view at lags 4, 6 and 8.
        # Use a median to dampen isolated clutter while retaining all scans.
        past = frames[..., :5:2, :3].median(-2).values
        prev, older = frames[..., -2, :3], frames[..., -3, :3]
        x, y, z, t, side, sx, sy, sz, nx, ny, nz, mass = moments[..., :12].unbind(-1)
        ax, ay, az = past.unbind(-1)
        dx = ax - x
        # Normalize by observed longitudinal change. Floors bound division at
        # rest. The 16 cm reference centers low returns in base_link metres.
        fraction = (dx / ax.clamp_min(.2)).clamp(.04, 1.)
        lateral = (y - ay * (1. - fraction)) / fraction
        height = (z - .16) / fraction
        features = torch.stack((
            dx / 4., fraction, lateral, height, ay * 10., az * 5., side,
            sx * 10., sy * 10., sz * 10., prev[..., 0] - x, mass.clamp_max(15.) / 8.,
            (y - prev[..., 1]) * 6., (z - prev[..., 2]) * 5.,
            (y - older[..., 1]) * 4., (z - older[..., 2]) * 3.,
            older[..., 0] - prev[..., 0], (x - nx) * 10., (y - ny) * 10.,
            (z - nz) * 10., t * 10. + 6.5), -1)
        features = features.clamp(-3., 3.)
        if hasattr(self, 'early'):
            features = torch.cat((features, self.early.features(frames)), -1)
        return features, stream[:, -self.history:].clone()

    def forward(self, features, base_logits):
        context = features[..., 21:]
        features = features[..., :21]
        scores = self._scores(self.model(features), features)
        for readout in self.extra:
            scores = scores + self._scores(readout(features), features)
        scores = scores / (1 + len(self.extra)) + .3 * base_logits
        if hasattr(self, 'early'):
            scores = self.early(context, scores)
        return scores

    @staticmethod
    def _scores(output, features):
        lateral, vertical, uncertainty = output.unbind(-1)
        # A learned angular mean and width produce smooth scores, not a
        # rounded zone or an angle veto. Blend with the existing recurrent head.
        angle = torch.atan2(features[..., 2] + .2 * lateral,
                            (features[..., 3] + .25 * vertical).clamp_min(.035))
        mean = 5.5 - angle * (12. / math.pi)
        scale = F.softplus(uncertainty) + .08
        zones = torch.arange(12, device=features.device)
        diff = (zones - mean[..., None]) / scale[..., None]
        return -(diff.square() + .04).sqrt()
