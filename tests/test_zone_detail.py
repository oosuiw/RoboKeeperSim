import pytest

torch = pytest.importorskip('torch')

from rl.ball_direction import BallDirection
from rl.zone_detail import DETAIL_DIM, DETAIL_NAMES, detail_features


def lines(side=1., dx=0., dy=0., dz=0.):
    p = torch.zeros(5, 13)
    p[:, 0] = (torch.tensor([8.44, 8.41, 8.46, 8.43, 8.45]) + dx) / 9.
    p[:, 1] = torch.tensor([.06, 0., -.06, .05, -.01]) + dy
    p[:, 2] = torch.tensor([.14]*3 + [.28]*2) + dz
    p[:, 3] = -.7 + torch.tensor([0., .001, .002, 0., .001])
    p[:, 4] = torch.tensor([1., 1., 1., 2., 2.]) / 95.
    p[:, 5] = side
    return p


@pytest.fixture
def selector(monkeypatch):
    # Fix only selection so shape and timing assertions are independent of
    # the random weights of an untrained classifier.
    direction = BallDirection()
    monkeypatch.setattr(direction, 'select', lambda points: (points[:, 5] != 0) & (points[:, 2] < .5))
    return direction


def test_only_selected_returns_and_no_neighbour_or_input_order_dependence(selector):
    clean = [lines(), lines(-1.), lines(dy=.01)]
    altered = []
    for p in clean:
        extra = lines(dz=1.)
        extra[:, :2] += .2
        q = torch.cat((p, extra, torch.zeros(1, 13))).flip(0)
        q[:, 6:] = torch.randn(len(q), 7)
        altered.append(q)
    expected = detail_features(selector, clean)
    assert expected.shape == (3, DETAIL_DIM) and DETAIL_DIM == len(DETAIL_NAMES) == 32
    torch.testing.assert_close(expected, detail_features(selector, altered), atol=4.e-5, rtol=1.e-5)


def test_same_sensor_history_survives_missing_and_out_of_order_sensor(selector):
    empty = torch.zeros(1, 13)
    scans = [lines(), lines(-1., dy=.16), empty, lines(-1., dy=.12), lines(-1., dy=.18),
             lines(dx=-.1, dy=.02, dz=.03)]
    x = detail_features(selector, scans)
    assert not x[2].any()
    assert x[0, DETAIL_NAMES.index('same_sensor')] == 1  # first-frame padding
    assert x[1, DETAIL_NAMES.index('same_sensor')] == 0
    for name, value in [('lateral', .02*24), ('vertical', .03*16), ('approach', .1*2),
                        ('ring_overlap', 1.), ('ring_lateral', .02*24), ('ring_vertical', .03*20)]:
        assert x[-1, DETAIL_NAMES.index(name)].item() == pytest.approx(value, abs=2.e-5)
    expired = detail_features(selector, [scans[0], *([empty]*8), scans[-1]])[-1]
    assert expired[DETAIL_NAMES.index('same_sensor')] == expired[DETAIL_NAMES.index('ring_overlap')] == 0


def test_ring_changes_and_time_order(selector):
    p = lines()
    reversed_time = p.clone()
    reversed_time[:, 3] = -p[:, 3]
    a, b = detail_features(selector, [p, reversed_time])
    rise, bow, duration = [DETAIL_NAMES.index(k) for k in ('line_rise', 'line_bow', 'line_duration')]
    assert a[rise].item() == pytest.approx(.02*20., abs=2.e-5)
    assert a[bow] > 0 and a[duration] > 0
    torch.testing.assert_close(b[[rise, bow, duration]], torch.stack((-a[rise], a[bow], a[duration])))
    sparse = p[:3]
    c = detail_features(selector, [p, sparse])[-1]
    # Only ring 1 survived. Its line did not move despite a different mean height.
    assert c[DETAIL_NAMES.index('vertical')] < 0
    assert c[DETAIL_NAMES.index('ring_vertical')] == 0


def test_causal_padding_and_true_selector_replay():
    direction = BallDirection()
    with torch.no_grad():
        # Exercise the real per-frame depth normalization and selection path.
        for v in direction.parameters():
            v.zero_()
        direction.depth_filter[-1].bias.fill_(2.)
    scans = [lines((-1.)**i, dx=-.02*i, dy=.003*i) for i in range(16)]
    scans[3] = torch.zeros(1, 13)
    scans[5] = scans[5][:1]
    scans[7] = torch.empty(0, 13)
    batch = detail_features(direction, scans)
    assert torch.isfinite(batch).all() and batch.abs().max() <= 4.
    assert not batch[[3, 7]].any()
    assert torch.equal(batch[:1], detail_features(direction, [scans[0]]*9)[-1:])
    for i in range(len(scans)):
        prefix = detail_features(direction, scans[max(0, i-8):i+1])
        torch.testing.assert_close(batch[i], prefix[-1], rtol=0., atol=0.)
    assert detail_features(direction, []).shape == (0, DETAIL_DIM)
    assert not detail_features(direction, [scans[3], scans[7]]).any()


def test_cached_selection_is_exact_when_input_buffers_are_reused(selector):
    from rl.zone_detail import selected_detail
    recent, saved = [], []
    buf = lines()
    for i in range(16):
        buf.copy_(lines((-1.)**i, dx=-.01*i, dy=.003*i))
        if i in (1, 4):
            buf.zero_()
        recent.append(buf.clone())
        saved = [*saved[-8:], buf[selector.select(buf), :6]]
        buf.fill_(1.)
        torch.testing.assert_close(selected_detail(saved)[-1], detail_features(selector, recent)[-1],
                                   atol=0., rtol=0.)
