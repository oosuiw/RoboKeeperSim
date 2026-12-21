"""Optional, causal short-flight estimate. Only used for zone prediction."""
import torch
from torch import nn


class EarlyDirection(nn.Module):
    """Use earlier scans as context when the lateral displacement is tiny.

    No label, kick time, simulated foot identity or future scan is available
    here. The same pooled stream is used for online and batch inference.
    """
    bands = 4
    width = 9 * bands
    inputs = 5 * width + 16

    def __init__(self, members=1):
        super().__init__()
        self.models = nn.ModuleList(nn.Sequential(nn.Linear(self.inputs, 32), nn.SiLU(),
                                                  nn.Linear(32, 1)) for _ in range(members))
        self.register_buffer('center', torch.zeros(self.inputs))
        self.register_buffer('scale', torch.ones(self.inputs))
        self.register_buffer('strength', torch.tensor(1.))
        self.register_buffer('extent', torch.tensor(.24))
        self.register_buffer('gain', torch.tensor(2.5))

    @staticmethod
    def pool(points, index, count):
        # Context at several heights. Use coordinates relative to the ROI edge
        # for numerical stability in the covariance of nearly coplanar points.
        x, y, z = (points[:, :3] * points.new_tensor([9., 1., 1.])).unbind(1)
        x = x - 8.7
        valid = (points[:, 5] != 0) & (x > -.9)
        bands = torch.stack((z >= .4, (z >= .4) & (z < .8), (z >= .8) & (z < 1.2),
                             z >= 1.2), 1) & valid[:, None]
        values = torch.stack((torch.ones_like(x), x, y, z, x*x, y*y, z*z, x*y, y*z), 1)
        blocks = values.new_zeros(count, 4, 9).index_add_(0, index, bands[..., None] * values[:, None])
        n = blocks[..., 0]
        _, x, y, z, xx, yy, zz, xy, yz = (blocks / n.clamp_min(1)[..., None]).unbind(-1)
        return torch.stack((n.log1p(), x, y, z, xx-x*x, yy-y*y, zz-z*z, xy-x*y, yz-y*z), -1).flatten(1)

    @staticmethod
    def features(frames):
        # The first twelve channels are the existing point-confidence moments.
        cur = frames[..., -1, :12]
        past = frames[..., :5:2, :3].median(-2).values
        x, y, z, _, side, sx, sy, sz, nx, ny, _, _ = cur.unbind(-1)
        ax, ay, az = past.unbind(-1)
        other = frames[..., 1:6:2, 1].median(-1).values
        motion = torch.stack((ax-x, y-ay, z-az, side, sx, sy, sz, x-nx, y-ny,
                              ay, y-frames[..., -3, 1], y-frames[..., -2, 1],
                              y-other, (ay-other)*side, (y-ay)*side, (y-other)*side), -1)
        return torch.cat((frames[..., -5:, 12:].flatten(-2), motion), -1)

    @staticmethod
    def reflect(features):
        signs = features.new_tensor([1, 1, -1, 1, 1, 1, 1, -1, -1] * 20
                                    + [1, -1, 1, -1, 1, 1, 1, 1, -1, -1, -1, -1, -1, 1, 1, 1])
        return features * signs

    def estimate(self, features):
        x = torch.stack((features, self.reflect(features)), -2)
        x = ((x - self.center) / self.scale).clamp(-4., 4.)
        out = torch.stack([model(x).squeeze(-1) for model in self.models]).mean(0)
        return .5 * (out[..., 0] - out[..., 1])

    def forward(self, features, scores):
        estimate = self.estimate(features).tanh()
        # Blend continuously with the ordinary head. No decision on whether
        # movement has started is taken here.
        ratio = (features[..., -16] / self.extent).clamp(-5, 5)
        mix = self.strength * torch.exp(-ratio.pow(4))
        zones = torch.arange(12, device=scores.device)
        distances = (zones - 5.5 - self.gain * estimate[..., None]).abs()
        normalized = scores - scores.amax(-1, keepdim=True)
        return torch.lerp(normalized, -distances, mix[..., None])
