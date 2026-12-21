"""The optional direction head may change zones, never onset or cadence."""
import copy
import hashlib

import pytest

torch = pytest.importorskip('torch')
from rl.direction import DirectionHead
from rl.p2 import Policy, MotionGate, Trainer, VERSION, geometry_id, predict_command
from rl.p2_input import CHANNELS
from tools.fit_direction import run


def make_policy():
    net = Policy()
    net.onset = copy.deepcopy(net)
    net.onset.motion = MotionGate()
    net.add_dynamics()
    return net


def scans(n, zone=7):
    rows = []
    for i in range(n):
        p = torch.rand((1 + i % 4, CHANNELS))
        p[:, 5] = 1 if i % 2 else -1
        p[:, 0] = .93 - max(0, i - 3) * .08
        if i == 2:
            p = torch.zeros(1, CHANNELS)
        rows.append(dict(points=p, ms=50. * i + i % 3, moving_count=int(i >= 4),
                         target=zone if i >= 4 else -1))
    return rows


def test_direction_batch_equals_variable_length_stream_and_has_finite_gradients():
    torch.manual_seed(107)
    net = make_policy()
    net.direction = DirectionHead()
    episodes = [[r['points'] for r in scans(n)] for n in (13, 5)]
    intervals = [torch.linspace(.046, .053, len(ep)) for ep in episodes]
    logits, values, points = net.sequences(episodes, intervals)
    live, critics, scores = [], [], []
    for ep, dt in zip(episodes, intervals):
        state = None
        for p, step in zip(ep, dt):
            z, v, ball, state = net.step(p, state, step)
            live.append(z)
            critics.append(v)
            scores.append(ball)
    torch.testing.assert_close(logits, torch.stack(live))
    torch.testing.assert_close(values, torch.stack(critics))
    torch.testing.assert_close(points, torch.cat(scores))
    assert logits.argmax(1).tolist() == torch.stack(live).argmax(1).tolist()
    logits[:, 2].mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    assert net.direction.model[-1].weight.grad.abs().sum() > 0


def test_direction_fit_preserves_reference_and_reloads_with_causal_history(tmp_path):
    torch.manual_seed(62)
    policy = make_policy()
    source = tmp_path/'base.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=policy.state_dict()), source)
    train, dev = tmp_path/'10_0.pt', tmp_path/'11_0.pt'
    torch.save(scans(8), train)
    torch.save(scans(10, 1), dev)
    out = tmp_path/'warm.pt'
    stats = run(source, out, [train], [dev], epochs=2, partial_credit=True)
    assert stats['training_sha256'] == hashlib.sha256(
        hashlib.sha256(train.read_bytes()).hexdigest().encode()).hexdigest()
    assert stats['selected']['shots'] == 1
    original = Trainer(tmp_path, evaluate=True, checkpoint=source, write_log=False)
    extended = Trainer(tmp_path, write_log=False)
    try:
        a, b = original.net, extended.net
        assert not hasattr(a, 'direction')
        assert hasattr(b, 'direction') and not hasattr(b.onset, 'direction')
        for key, value in a.state_dict().items():
            assert torch.equal(value, b.state_dict()[key])
        stored = torch.load(out, weights_only=True)['model']
        assert all(torch.equal(v, stored[k]) for k, v in b.state_dict().items())
        assert any(p is b.direction.model[0].weight for g in extended.opt.param_groups for p in g['params'])
        state_a = state_b = None
        for row in scans(12):
            x, state_a = predict_command(a, row['points'], state_a, False)
            y, state_b = predict_command(b, row['points'], state_b, False)
            assert bool(x) == bool(y)
    finally:
        original.close()
        extended.close()
    with pytest.raises(ValueError, match='seed and index'):
        run(source, out, [train], [tmp_path/'right_10_0.pt'])


def test_direction_empty_is_finite_and_not_influenced_by_future():
    head = DirectionHead()
    data = torch.zeros(2, 12, 12)
    future = data.clone()
    future[:, 7:] = torch.randn_like(data[:, 7:])
    a, _ = head.features(data)
    b, _ = head.features(future)
    assert torch.isfinite(a).all()
    torch.testing.assert_close(a[:, :7], b[:, :7])


def test_supervised_ensemble_keeps_motion_and_averages_causal_readouts(tmp_path):
    from tools.fit_first_direction import run as fit_first, side_loss
    net = make_policy()
    net.direction = DirectionHead()
    path = tmp_path / 'source.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), path)
    shot = tmp_path / 'shot.pt'
    torch.save(scans(9), shot)
    out = tmp_path / 'warm.pt'
    fit_first(path, out, [shot], epochs=2, warm_epochs=1)
    trainer = Trainer(tmp_path, evaluate=True, checkpoint=out, write_log=False)
    try:
        head = trainer.net.direction
        assert len(head.extra) == 2
        for k, v in net.state_dict().items():
            if not k.startswith('direction.'):
                assert torch.equal(trainer.net.state_dict()[k], v)
        x, prior = torch.randn(5, 21), torch.randn(5, 12)
        reference = DirectionHead()
        values = []
        for member in (head.model, *head.extra):
            reference.model.load_state_dict(member.state_dict())
            values.append(reference(x, prior))
        torch.testing.assert_close(head(x, prior), torch.stack(values).mean(0))
        labels = torch.tensor([5, 6])
        scores = torch.zeros(2, 12)
        scores[:, 5] = 3.
        losses = side_loss(scores, labels)
        assert losses[0] < losses[1]
    finally:
        trainer.close()
