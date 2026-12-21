"""Offline composition of the semantic shot detector and the ball-only P3 policy."""
from operator import index as integer_index

import torch

from .ball_presence import BallObserver
from .zone_control import file_digest, greedy_command, load_actor, load_perception, observation
from .zone_detail import selected_detail


class ObservedZoneStream:
    """Consume one chronological ROI scan. Return zero while waiting, then 1..12.

    The observer replaces the previous trigger only. The independently trained
    direction policy keeps its own ball-only selector and never sees person scores.
    Reset at the start of a new scene, without using the true kick time.
    """

    def __init__(self, observer, warm, policy):
        self.observer = BallObserver(observer)
        model = load_perception(warm)
        self.direction = model.direction
        self.actor = load_actor(model, file_digest(warm), policy)
        self.reset()

    def reset(self):
        self.observer.reset()
        self.last_stamp_ns = None
        self.history = None
        self.clouds = []
        self.previous = self.older = -1

    def step_stamped(self, points, stamp_ns):
        """Use synchronized sensor headers, in ns, for every scan of a scene.

        Delivery jitter can reset the point history of a stationary ball. Skip
        stale or repeated scans without advancing P2 or the command history.
        """
        stamp_ns = integer_index(stamp_ns)
        previous = self.last_stamp_ns
        if previous is not None and stamp_ns <= previous:
            return 0
        interval = .05 if previous is None else (stamp_ns - previous) / 1_000_000_000
        command = self.step(points, interval)
        self.last_stamp_ns = stamp_ns
        return command

    @torch.inference_mode()
    def step(self, points, interval=.05):
        result = self.observer.step(points, interval)
        direction = self.direction
        keep = direction.select(points)
        index = torch.zeros(len(points), dtype=torch.long, device=points.device)
        moments = direction.summarize(points, keep, index, 1)
        features, self.history = direction.features(moments[None], self.history)
        if self.actor.detail_dim:
            self.clouds = [*self.clouds[-8:], points[keep, :6]]
        if not result.in_flight or result.shot_started:
            # Keep the sensor history across a feint, discard its command history.
            self.previous = self.older = -1
        if not result.in_flight:
            return 0
        current = features[:, 0]
        if self.actor.detail_dim:
            current = torch.cat((current, selected_detail(self.clouds)[-1:]), 1)
        prev = torch.tensor([self.previous])
        action = self.decide(observation(current, prev), prev, result.shot_started)
        self.older, self.previous = self.previous, int(action.item())
        # P2 contributes history and an internal prediction. Emit from P3 onward.
        return 0 if result.shot_started else self.previous + 1

    def decide(self, obs, prev, private):
        scores = self.actor(obs)
        return greedy_command(scores, prev, torch.tensor([self.older]),
                              getattr(self.actor, 'reversal_margin', 0.))
