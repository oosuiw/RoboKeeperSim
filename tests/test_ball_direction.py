import copy

import pytest

torch = pytest.importorskip('torch')
from rl.ball_direction import BallDirection
from rl.p2 import MotionGate, Policy, Trainer, VERSION, geometry_id, predict_command
from tools.fit_ball_direction import examples, run


def policy():
    net = Policy()
    net.onset = copy.deepcopy(net)
    net.onset.motion = MotionGate()
    net.add_dynamics()
    net.direction = BallDirection()
    return net


def test_rejected_pose_and_neighbour_features_never_reach_direction(monkeypatch):
    net = policy()
    # Fix classification to isolate all direct and indirect direction routes.
    monkeypatch.setattr(net.direction, 'select', lambda p, *_: p[:, 2] < .3)
    a = b = None
    for step in range(12):
        points = torch.rand(4, 13)
        points[:, 0] = .94 - .04 * step
        points[:, 2] = .18
        points[:, 5] = 1
        altered = points.clone()
        altered[:, 6:] = torch.randn_like(altered[:, 6:])
        person = torch.rand(16, 13)
        person[:, 2] += .4
        person[:, 5] = 1
        x, _, _, a = net.step(points, a)
        y, _, _, b = net.step(torch.cat((person, altered)), b)
        torch.testing.assert_close(x, y)
    x.sum().backward()
    assert net.zone.weight.grad is None
    assert net.encoder[0].weight.grad is None
    assert net.direction.model[0].weight.grad is not None


def test_ball_only_stream_matches_batch_with_empty_scans():
    torch.manual_seed(3)
    net = policy()
    with torch.no_grad():
        net.direction.depth_filter[-1].bias.fill_(3.)
    scans = [torch.rand(i+1, 13) for i in range(9)]
    scans[0].zero_()
    scans[5].zero_()
    expected = net.sequences([scans])[0]
    state = None
    for frame, want in zip(scans, expected):
        pred, _, _, state = net.step(frame, state)
        torch.testing.assert_close(pred, want)
        assert torch.isfinite(pred).all()


def test_ball_only_training_and_reload(tmp_path):
    net = policy()
    del net.direction
    src = tmp_path / 'warm.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), src)
    paths = []
    for i in range(2):
        rows = []
        for t in range(8):
            p = torch.rand(3, 13)
            p[:, 5] = 1.
            rows.append(dict(points=p, labels=torch.tensor([1., 0., 0.]),
                             moving_count=int(t >= 4), target=i if t >= 4 else -1))
        path = tmp_path / f'91_{i}.pt'
        torch.save(rows, path)
        paths.append(path)
    out = tmp_path / 'ball_direction.pt'
    with pytest.raises(ValueError, match='Duplicate'):
        run(src, out, paths, paths[:1])
    run(src, out, paths[:1], paths[1:], epochs=2, steps=2)
    trainer = Trainer(tmp_path, evaluate=True, write_log=False)
    try:
        assert isinstance(trainer.net.direction, BallDirection)
        assert not hasattr(trainer.net.direction, 'early')
        for k, v in net.state_dict().items():
            assert torch.equal(trainer.net.state_dict()[k], v)
        a = b = None
        for r in rows:
            x, a = predict_command(net, r['points'], a, False)
            y, b = predict_command(trainer.net, r['points'], b, False)
            assert bool(x) == bool(y)
    finally:
        trainer.close()


def test_teacher_never_uses_kicker_or_validation_labels():
    head = BallDirection()
    p = torch.rand(8, 13)
    p[:, 5] = 1
    labels = torch.tensor([1., 0.] * 4)
    tail = (torch.arange(4).repeat_interleave(2), torch.arange(4), torch.ones(4).long(), [4])
    a = examples(head, (p, labels, *tail), teacher=True)[0]
    b = examples(head, (p, labels, *tail), teacher=False)[0]
    altered = p.clone()
    altered[1::2] = torch.rand_like(altered[1::2])
    torch.testing.assert_close(a, examples(head, (altered, labels, *tail), teacher=True)[0])
    torch.testing.assert_close(b, examples(head, (p, 1-labels, *tail), teacher=False)[0])
