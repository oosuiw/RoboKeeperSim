"""The onset detector gates a separate, causal direction controller."""
import pytest

torch = pytest.importorskip('torch')
from rl.observed_zone import ObservedZoneStream
from rl.p2 import VERSION, geometry_id
from test_ball_direction import policy
from test_ball_presence import deterministic, scan


def test_wait_internal_p2_and_continuous_p3(tmp_path):
    torch.manual_seed(17)
    deterministic(tmp_path)
    warm = tmp_path / 'warm.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=policy().state_dict()), warm)
    stream = ObservedZoneStream(tmp_path / 'observer.pt', warm, None)
    p = scan()
    expected = None
    for _ in range(2):
        stream.reset()
        assert stream.step(p[:0]) == 0
        assert stream.step(p * 0) == 0
        assert stream.previous == -1
        assert stream.step(p) == 0
        assert 0 <= stream.previous < 12
        actions = [stream.step(x) for x in (p, p[:0], p)]
        assert all(1 <= a <= 12 for a in actions)
        if expected is not None:
            assert actions == expected
        expected = actions
    with pytest.raises(ValueError):
        stream.step(p, interval=-1.)
    with pytest.raises(ValueError):
        stream.step(torch.zeros(5, 14))


def test_sensor_clock_ignores_repeated_and_out_of_order_packets():
    stream = ObservedZoneStream.__new__(ObservedZoneStream)
    stream.last_stamp_ns = None
    intervals = []

    def step(points, interval):
        intervals.append(interval)
        return 7

    stream.step = step
    start = 1_794_316_888_649_930_954
    assert stream.step_stamped(None, start) == 7
    assert stream.step_stamped(None, start) == 0
    assert stream.step_stamped(None, start - 1) == 0
    assert stream.step_stamped(None, start + 50_000_000) == 7
    assert stream.step_stamped(None, start + 150_000_000) == 7
    assert intervals == [.05, .05, .1]
