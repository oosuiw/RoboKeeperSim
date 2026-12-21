"""Exhaustive checks of the discrete command reward and correction incentives."""

import pytest

torch = pytest.importorskip('torch')
from rl.zone_reward import correction_reward, zone_reward


def test_credit_by_error_and_scan_age():
    action = torch.tensor([[0, 1, 2, 3, 11]]).expand(4, -1)
    age = torch.tensor([0, 1, 2, 100])[:, None].expand_as(action)
    rewards = zone_reward(action, torch.zeros_like(action), -torch.ones_like(action), age)
    assert rewards.dtype == torch.float32
    assert rewards.tolist() == [[10, 7, 3, -5, -5], [8, 4, 1, -5, -5],
                                [6, 0, -3, -5, -5], [6, 0, -3, -5, -5]]


def test_no_credit_for_early_or_no_kick_guesses():
    a = torch.arange(12)
    for target in [a, -torch.ones_like(a)]:
        assert (zone_reward(a, target, a, -a-1) == -10).all()
    assert (zone_reward(a, a, a, torch.zeros_like(a)) == 10).all()


def test_stability_progress_and_change_penalty():
    def score(a, prev):
        return zone_reward(*map(torch.tensor, [a, 0, prev, 2])).item()

    assert score(0, 0) > score(0, 11) > score(0, -1)
    assert score(4, 5) > score(4, 4) > score(5, 4)
    assert score(4, 0) < score(3, 0) < score(3, 2)
    assert score(4, 5) + score(5, 4) < score(4, 4) + score(5, 5)
    assert score(1, 0) + score(0, 1) < 2 * score(0, 0)


def test_immediate_correction_beats_every_detour():
    goals, prev, actions, age = torch.meshgrid(
        torch.arange(12), torch.arange(-1, 12), torch.arange(12), torch.arange(4),
        indexing='ij')
    now = zone_reward(goals, goals, prev, age)
    other = zone_reward(actions, goals, prev, age)
    assert other.min() >= -10 and other.max() <= 12
    assert (now[actions != goals] > other[actions != goals]).all()
    immediate = now + zone_reward(goals, goals, goals, age + 1)
    delayed = other + zone_reward(goals, goals, actions, age + 1)
    assert (immediate[actions != goals] > delayed[actions != goals]).all()


def test_correction_reward_first_scan_and_silence():
    zones = torch.arange(12)
    no_history = -torch.ones_like(zones)
    zeros = torch.zeros_like(zones)
    first = correction_reward(zones, zeros, no_history, zeros)
    assert first.dtype == torch.float32
    assert first[:4].tolist() == [12., 8., 4., 0.]
    assert (first[1:] < first[:-1]).all()
    torch.testing.assert_close(first, correction_reward(11-zones, zeros+11, zones, zeros))
    for target in (zones, no_history):
        assert (correction_reward(zones, target, zones, no_history) == -12.).all()


def test_correction_reward_preserves_order_and_never_pays_for_delay():
    goal, prev, a, t = torch.meshgrid(
        torch.arange(12), torch.arange(-1, 12), torch.arange(12), torch.arange(4),
        indexing='ij')
    r = correction_reward(a, goal, prev, t)
    assert r.min() >= -12 and r.max() <= 12
    # For any fixed goal, prior command and age, prefer every closer zone.
    d = (a - goal).abs()
    closer = d.unsqueeze(3) < d.unsqueeze(2)
    assert (r.unsqueeze(3) > r.unsqueeze(2))[closer].all()
    # Correct at once and hold, or take an arbitrary detour and correct later.
    for discount in (1., .98):
        now = correction_reward(goal, goal, prev, t)
        now += discount * correction_reward(goal, goal, goal, t+1)
        delayed = r + discount * correction_reward(goal, goal, a, t+1)
        assert (now > delayed)[d > 0].all()


def test_correction_reward_progress_wrong_holds_and_round_trips():
    goal, prev, a, t = torch.meshgrid(
        torch.arange(12), torch.arange(12), torch.arange(12), torch.arange(1, 4),
        indexing='ij')
    r = correction_reward(a, goal, prev, t)
    plain = correction_reward(a, goal, -torch.ones_like(prev), t)
    progress = (a - goal).abs() < (prev - goal).abs()
    assert (r > plain)[progress].all()
    assert (r < plain)[(prev == a) & (a != goal)].all()
    assert (correction_reward(goal, goal, goal, t) > r)[(a == goal) & (prev != goal)].all()
    # A -> B -> A earns less than holding B and A for the same two ages.
    cycle = r + correction_reward(prev, goal, a, t+1)
    fixed = correction_reward(a, goal, a, t) + correction_reward(prev, goal, prev, t+1)
    assert (cycle < fixed)[a != prev].all()
