import numpy as np
import pytest

from rk_sim.evaluate import Geometry, ZONE_ANGLE
from rk_sim.keeper import KeeperModel
from rl.keeper_vec import KeeperVec


def test_zone_targets_keep_their_zone_order():
    angles = (82.0, 67.5, 52.5, 37.5, 22.5, 7.5, -7.5, -22.5, -37.5, -52.5, -67.5, -82.0)
    assert ZONE_ANGLE == dict(enumerate(angles, start=1))
    assert [Geometry.zone_of(angle) for angle in angles] == list(range(1, 13))


@pytest.mark.parametrize('angle', [82.0, -82.0])
def test_keeper_reaches_outer_target_within_hard_stop(angle):
    keeper = KeeperModel()
    vector = KeeperVec(1)
    assert keeper.command(angle, 0.0) == 'ok'
    assert keeper.state == 'DEFEND'
    vector.command([True], angle, 0.0)

    for t in np.arange(0.02, 0.91, 0.02):
        assert keeper.advance_to(t) == pytest.approx(vector.advance_to(t)[0])
    assert keeper.angle == pytest.approx(angle)
    keeper.advance_to(5.0)
    assert max(abs(actual) for _, actual, _ in keeper.log) == 82.0
    assert keeper.state == 'IDLE'


@pytest.mark.parametrize('angle', [83.0, -83.0])
def test_over_limit_policy_and_configured_target_limit(angle):
    keeper = KeeperModel()
    assert keeper.command(angle, 0.0) == 'fault'
    assert keeper.state == 'FAULT'

    wider = KeeperModel(angle_limit_deg=90.0, over_limit='clamp')
    assert wider.command(angle, 0.0) == 'clamped'
    wider.advance_to(0.5)
    assert abs(wider.angle) == abs(wider.target) == 82.0

    narrower = KeeperModel(angle_limit_deg=75.0)
    assert narrower.command(np.copysign(82.0, angle), 0.0) == 'clamped'
    narrower.advance_to(0.5)
    assert abs(narrower.target) == 75.0
    assert max(abs(actual) for _, actual, _ in narrower.log) <= 80.0
