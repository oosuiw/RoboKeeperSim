"""Causal mixture of two learned onset heads. No distance-based veto."""
import torch
from torch import nn
from torch.nn import functional as F


class MotionMixture(nn.Module):
    """Learn how strongly similar returns support each detector.

    Distances contribute continuously at several resolutions. Neither a point
    distance nor a point-classification score can directly reject a command.
    """
    def __init__(self, prior):
        super().__init__()
        self.prior = prior.requires_grad_(False)
        self.register_buffer('scales', torch.tensor([.01, .04, .16, .32]))
        self.log_weights = nn.Parameter(torch.zeros(len(self.scales)))
        self.correction = nn.Parameter(torch.zeros(3))

    @staticmethod
    def frame(points, logits):
        xyz = points[:, :3] * points.new_tensor([9., 1., 1.])
        # Softly downweight upper-body returns; keep every non-padding point.
        weight = logits.sigmoid().sqrt() * torch.exp(-(xyz[:, 2] / .4).pow(4))
        return xyz, weight * (points[:, 5] != 0)

    def support(self, current, recent, older):
        xyz, weight = current
        def similarity(part, previous):
            old, confidence = previous
            distance = torch.cdist(part, old, compute_mode='donot_use_mm_for_euclid_dist')
            kernels = torch.exp(-(distance[..., None] / self.scales).square())
            return (kernels * confidence[None, :, None]).amax(1)

        # Bound temporary storage even when a person occupies much of the ROI.
        maxima = []
        for part, w in zip(xyz.split(64), weight.split(64)):
            both = similarity(part, recent) * similarity(part, older)
            maxima.append((both.sqrt() * w[:, None]).amax(0))
        return torch.stack(maxima).amax(0)

    def forward(self, current, prior, support):
        log_complement = torch.log1p(-support.clamp(0., 1. - 1.e-6))
        mix = -torch.expm1((log_complement * self.log_weights.exp()).sum(-1, keepdim=True))
        # Correct the current logit using the learned evidence for persistent
        # returns. No individual return determines whether the gate opens.
        gain, offset, bias = self.correction.unbind()
        return current + mix * (gain * prior + offset) + bias

    def fit(self, current, prior, support, target):
        """Fit the mixing layer alone, with the two onset heads held fixed."""
        parameters = [self.log_weights, self.correction]
        opt = torch.optim.LBFGS(parameters, max_iter=100, tolerance_change=1.e-11,
                                line_search_fn='strong_wolfe')
        # One false start latches the rest of the episode. Weight the
        # stationary class more heavily during initial calibration.
        weights = torch.where(target > 0, 1., 25.)

        def closure():
            opt.zero_grad()
            logits = self(current, prior, support).flatten()
            loss = F.binary_cross_entropy_with_logits(logits, target, weight=weights)
            loss = loss + 1.e-5 * sum(p.square().sum() for p in parameters)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite onset calibration loss')
            loss.backward()
            return loss
        opt.step(closure)
        loss = float(closure().detach())
        opt.zero_grad(set_to_none=True)
        return loss
