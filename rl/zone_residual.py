"""An ordered action correction with bounded access to the previous command."""
import torch
from torch import nn


class EvidenceResidual(nn.Module):
    """Use previous confidence and agreement, without a direct copy path.

    The actor can always change its mind. It sees whether this is the first
    command and how well the previous choice fits the current evidence.
    It never receives an action-position skip connection. The critic still
    receives the full previous command to estimate the cost of each move.
    """
    def __init__(self, obs_dim):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim+2, 96), nn.SiLU(),
                                  nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 14))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        ball, previous, prob = x[..., :-24], x[..., -24:-12], x[..., -12:]
        active = previous.sum(-1, keepdim=True)
        confidence = (previous * prob).sum(-1, keepdim=True)
        h = self.body(torch.cat((ball, active, confidence, prob), -1))
        # Share a local tilt and spread around the supervised estimate across
        # all 12 actions. No wrap-around between opposite sides of the goal.
        zones = torch.arange(12, device=x.device, dtype=x.dtype)
        offset = zones - (prob * zones).sum(-1, keepdim=True)
        residual = h[..., :12] + h[..., 12:13]*offset.clamp(-3., 3.)
        return residual + h[..., 13:14] * offset.abs().clamp_max(3.)
