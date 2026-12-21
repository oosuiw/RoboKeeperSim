import pytest

torch = pytest.importorskip('torch')

from rl.ball_direction import BallDirection
from rl.zone_ordinal import OrdinalExpert, fit_ordinal


def fixtures():
    gen = torch.Generator().manual_seed(124)
    return [dict(first=i, start=2, target=2*i,
                 features=torch.randn(7, 21, generator=gen),
                 detail=torch.randn(7, 32, generator=gen)) for i in range(5)]


def mirror(ball):
    result = ball.clone()
    result[:, [2, 4, 6, 12, 14, 18]] *= -1.
    d = result[:, 21:]
    d[:, [0, 9, 14, 16, 22, 25, 28, 31]] *= -1.
    d[:, [18, 19]] = -d[:, [19, 18]]
    return result


def test_deterministic_expert_preserves_warm_and_rng_and_reload(tmp_path):
    direction, episodes = BallDirection(), fixtures()
    before = {k: v.clone() for k, v in direction.state_dict().items()}
    state = torch.random.get_rng_state()
    a = fit_ordinal(direction, episodes, 41, epochs=2)
    assert torch.equal(state, torch.random.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in direction.state_dict().items())
    assert not a.training and not any(p.requires_grad for p in a.warm.parameters())
    b = fit_ordinal(direction, episodes, 41, epochs=2)
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    path = tmp_path / 'expert.pt'
    torch.save(a.state_dict(), path)
    c = OrdinalExpert().eval()
    c.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    x = torch.randn(9, 53)
    torch.testing.assert_close(a(x), c(x), rtol=0., atol=0.)
    with pytest.raises(ValueError, match='53'):
        c(x[:, :21])


def test_symmetric_stateless_predictions_and_empty_selection():
    h = fit_ordinal(BallDirection(), fixtures(), 17, epochs=3)
    x = torch.randn(10, 53)
    x[-1].zero_()
    logits = h(x)
    assert logits.shape == (10, 12) and torch.isfinite(logits).all()
    torch.testing.assert_close(logits, h(mirror(x)).flip(-1), rtol=1.e-5, atol=2.e-5)
    x[3:] = torch.randn_like(x[3:]) * 3.
    torch.testing.assert_close(logits[:3], h(x)[:3], rtol=0., atol=0.)
    torch.testing.assert_close(logits[:3], h(x[:3]), rtol=1.e-5, atol=2.e-5)
    assert h(x[:0]).shape == (0, 12)


def test_no_supervision_before_both_movement_and_gate():
    direction, shots = BallDirection(), fixtures()
    a = fit_ordinal(direction, shots, 23, epochs=2)
    for shot in shots:
        stop = max(shot['first'], shot['start'])
        shot['features'][:stop] = 1000.
        shot['detail'][:stop] = -1000.
    quiet = dict(shots[0], target=-1, first=7)
    unissued = dict(shots[1], target=1, start=7)
    b = fit_ordinal(direction, [*shots, quiet, unissued], 23, epochs=2)
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    with pytest.raises(ValueError, match='issued command'):
        fit_ordinal(direction, [quiet, unissued], 23, epochs=1)
    with pytest.raises(ValueError, match='crossing zone'):
        fit_ordinal(direction, [dict(shots[0], target=12)], 23, epochs=1)


def test_endpoint_supervision_only_on_training_rows(tmp_path):
    from tools.train_zone_rl import crossing_labels
    import json
    shots = fixtures()
    for i, shot in enumerate(shots):
        shot['file'] = str(tmp_path / f'{i}.pt')
    with pytest.raises(ValueError, match='crossing labels'):
        fit_ordinal(BallDirection(), shots, 17, epochs=1, crossing=True)
    label = tmp_path / '0.json'
    label.write_text(json.dumps(dict(cross=[0., 1., .36], zone=1)))
    assert crossing_labels(shots, .26) == 1
    assert shots[0]['crossing_y_dz'] == pytest.approx((1., .10))
    direction = BallDirection()
    a = fit_ordinal(direction, shots, 17, epochs=2, crossing=True)
    b = fit_ordinal(direction, shots, 17, epochs=2)
    assert not torch.equal(a.net[-1].weight, b.net[-1].weight)
    assert a(torch.rand(4, 53)).shape == (4, 12)
    with pytest.raises(ValueError, match='inconsistent'):
        crossing_labels(shots, -1.)
