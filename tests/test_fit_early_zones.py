"""Offline zone supervision must preserve the deployed point/onset path."""
import copy

import pytest

torch = pytest.importorskip('torch')

from rl.p2 import MotionGate, Policy, VERSION, geometry_id
from rl.p2_input import CHANNELS
from tools.fit_early_zones import batch, mirror, prepare, run


def episode(first, zone=6):
    rows = []
    for i in range(first + 4):
        points = torch.zeros((2, CHANNELS))
        points[:, 5] = 1. if i % 2 else -1.
        points[:, 0] = .93 - max(i - first + 1, 0) * .08
        rows.append(dict(points=points, ms=i * 50., target=zone if i >= first else -1,
                         moving_count=int(i == first)))
    return rows


def model():
    net = Policy()
    net.onset = copy.deepcopy(net)
    net.onset.motion = MotionGate()
    net.add_dynamics()
    return net


def test_supervision_is_causal_and_weights_only_post_onset_returns():
    net = model()
    rows = episode(6)
    x, dt, valid, y, steps, weights = batch([prepare(net, rows), prepare(net, episode(5))])
    assert steps.tolist() == [0, 1, 2, 3] * 2
    assert y.tolist() == [6] * 8
    assert weights.tolist() == [20., 10., 5., 3.] * 2
    assert valid[0].nonzero().flatten().tolist() == [6, 7, 8, 9]
    future = episode(6, zone=3)
    future[-1]['points'] *= 2
    altered, intervals, *_ = prepare(net, future)
    torch.testing.assert_close(x[0, :-1], altered[:-1])
    torch.testing.assert_close(dt[0], intervals)
    rows[7]['target'] = 4
    with pytest.raises(ValueError, match='single physics zone'):
        prepare(net, rows)


def test_reflection_only_changes_lateral_coordinate_sensor_and_zone():
    rows = episode(6, zone=11)
    rows[0]['points'][:, 1] = .35
    augmented = mirror(rows)
    assert augmented[0]['target'] == -1 and augmented[6]['target'] == 0
    for source, reflected, restored in zip(rows, augmented, mirror(augmented)):
        for i in (1, 5):
            torch.testing.assert_close(source['points'][:, i], -reflected['points'][:, i])
        torch.testing.assert_close(source['points'], restored['points'])
        assert source['target'] == restored['target']


def test_early_fit_preserves_onset_encoder_and_ball(tmp_path):
    torch.manual_seed(65)
    net = model()
    source, out = tmp_path/'warm.pt', tmp_path/'fitted.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), source)
    a, b = tmp_path/'a.pt', tmp_path/'b.pt'
    torch.save(episode(6), a)
    torch.save(episode(7), b)
    stats = run(source, out, [a], [b], epochs=2)
    actual = torch.load(out, weights_only=True)['model']
    assert 0. < stats['fraction'] <= 1.
    for metric in ('first', 'early', 'correct'):
        assert stats['selected'][metric] >= stats['baseline'][metric]
    assert stats['selected']['loss'] < stats['baseline']['loss']
    assert any(not torch.equal(v, actual[k]) for k, v in net.state_dict().items())
    for key, value in net.state_dict().items():
        if not key.startswith(('memory.', 'dynamics.', 'zone.')):
            assert torch.equal(value, actual[key])
    with pytest.raises(ValueError, match='Duplicate'):
        run(source, out, [a], [a], epochs=1)


@pytest.mark.parametrize('zone,near,far', [(0, 1, 11), (11, 10, 0), (3, 2, 5), (3, 4, 1)])
def test_partial_credit_is_adjacent_only_and_expires(zone, near, far):
    from tools.fit_early_zones import metrics, zone_costs

    logits = torch.zeros(3, 12)
    logits[:, near] = 5.
    y = torch.full((3,), zone)
    steps = torch.arange(3)
    hard = zone_costs(logits, y, steps)
    soft = zone_costs(logits, y, steps, partial=True)
    assert soft[0] < soft[1] < hard[1]
    assert torch.equal(soft[2:], hard[2:])
    exact = logits.roll(zone - near, dims=1)
    missed = logits.roll(far - near, dims=1)
    assert (zone_costs(exact, y, steps, partial=True) < soft).all()
    assert (zone_costs(missed, y, steps, partial=True)[:2] > soft[:2]).all()
    stats = metrics(logits.argmax(1), y, steps)
    assert stats['first'] == stats['second'] == stats['late'] == 0
    assert stats['first_adjacent'] == stats['second_adjacent'] == 1
    assert stats['first_credit'] == .5 and stats['second_credit'] == .25
    assert metrics(missed.argmax(1), y, steps)['quality'] == 0.


def test_partial_credit_backprop_is_finite_for_confident_wrong_predictions():
    from tools.fit_early_zones import zone_costs

    logits = torch.zeros(4, 12)
    logits[:, -1] = 1000.
    logits.requires_grad_()
    y = torch.zeros(4, dtype=torch.long)
    steps = torch.arange(4)
    soft = zone_costs(logits, y, steps, partial=True)
    assert torch.isfinite(soft).all()
    soft.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[:, 0] < 0.).all()
    assert (logits.grad[:2, 1] < 0.).all()
    assert (logits.grad[2:, 1] == 0.).all()


def test_disjoint_capture_ids_with_different_foot_or_file_name(tmp_path):
    # Prefixes and metadata may change across recording tools. The random
    # shot and its mirrored counterpart must remain in one split.
    legacy = tmp_path / '100123_001.pt'
    for paired in [tmp_path / 'direct_left_100123_001.pt', tmp_path / 'renamed.pt']:
        if paired.stem == 'renamed':
            paired.with_suffix('.json').write_text('{"seed": 100123, "index": 1}')
        with pytest.raises(ValueError, match='Duplicate training/development seed'):
            run(tmp_path / 'base.pt', tmp_path / 'out.pt', [paired], [legacy])
