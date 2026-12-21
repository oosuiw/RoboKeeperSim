"""Direction from predicted ball returns, independent of the kick detector."""
import torch
from torch import nn

from .direction import DirectionHead


class BallDirection(DirectionHead):
    """The selector sees each return separately. No pose or neighbourhood features.

    Object IDs are available only to the offline trainer. At inference the
    direction readout receives neither classifier confidence nor rejected
    points. In particular there is no whole-scene fallback on an empty scan.
    """

    def __init__(self, *, members=1):
        super().__init__(members=members)
        self.selector = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 16),
                                      nn.SiLU(), nn.Linear(16, 1))

        self.depth_filter = nn.Sequential(nn.Linear(2, 12), nn.SiLU(), nn.Linear(12, 1))

    def classify(self, points):
        x, y, z, _, ring, sensor = points[:, :6].unbind(1)
        depth = 9. * x - 8.4
        features = torch.stack((depth, (depth * 8).clamp(-4, 4), y.abs() * 5.,
                                z * 5., ring * 10., sensor), 1)
        return self.selector(features).flatten()

    def depth_features(self, points, index, count):
        # Reject returns behind the visible surface, e.g. the kicking boot.
        # Reference each scan independently to avoid a future-frame dependency.
        confidence = self.classify(points)
        x = points[:, 0] * 9.
        valid = (points[:, 5] != 0) & (confidence >= 0.)
        front = x.new_full((count,), 10.)
        front.scatter_reduce_(0, index, torch.where(valid, x, 10.), reduce='amin')
        return torch.stack((confidence.clamp(-10., 10.),
                            ((x - front[index]) * 20.).clamp(0., 10.)), 1)

    def select(self, points, index=None, count=1):
        if index is None:
            index = points.new_zeros(len(points), dtype=torch.long)
        x = self.depth_features(points, index, count)
        return (points[:, 5] != 0) & (self.depth_filter(x).flatten() >= 1.)

    @staticmethod
    def summarize(points, selected, index, count):
        # Use only the XYZ, beam time and sensor of binary ball returns.
        logits = points.new_full((len(points),), -torch.inf)
        logits[selected] = torch.inf
        return DirectionHead.pool(points[:, :6], logits, index, count)

    def pool(self, points, ball_logits, index, count):
        # The detector's logits depend on neighbouring points. Never reuse them.
        return self.summarize(points, self.select(points, index, count), index, count)

    def forward(self, features):
        scores = self._scores(self.model(features), features)
        for readout in self.extra:
            scores = scores + self._scores(readout(features), features)
        return scores / (1 + len(self.extra))
