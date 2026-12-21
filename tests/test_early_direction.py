"""The first direction estimate must not influence the time of first motion."""
import copy
import pytest

torch = pytest.importorskip("torch")
from rl.direction import DirectionHead
from rl.early_direction import EarlyDirection
from rl.p2 import Policy, Trainer, VERSION, geometry_id, predict_command


def streams():
    gen = torch.Generator().manual_seed(112)
    for i in range(14):
        if i in (0, 4):
            yield torch.zeros(1, 13)
        else:
            p = torch.rand(i + 3, 13, generator=gen)
            p[:, 0] = .90 + .06 * p[:, 0]
            p[:, 1] -= .5
            p[:, 5] = (-1.) ** i
            yield p


def test_early_direction_reflection_and_silence():
    head = EarlyDirection(3)
    raw = torch.randn(6, head.inputs)
    assert torch.equal(head.reflect(head.reflect(raw)), raw)
    torch.testing.assert_close(head.estimate(raw), -head.estimate(head.reflect(raw)))
    logits = torch.randn(6, 12)
    raw[:, -16] = 1.5
    torch.testing.assert_close(head(raw, logits).softmax(-1), logits.softmax(-1))


def test_early_direction_stream_and_checkpoint(tmp_path):
    torch.manual_seed(73)
    policy = Policy()
    policy.onset = copy.deepcopy(policy)
    from rl.p2 import MotionGate
    policy.onset.motion = MotionGate()
    policy.add_dynamics()
    policy.direction = DirectionHead()
    reference = copy.deepcopy(policy)
    reference.require_observation = True  # Trainer enables the empty-scan guard for v7.
    policy.direction.early = EarlyDirection(2)
    path = tmp_path / 'candidate.pt'
    torch.save(dict(geometry=geometry_id(), model=policy.state_dict(), version=VERSION), path)
    trainer = Trainer(tmp_path, evaluate=True, checkpoint=path, write_log=False)
    try:
        net = trainer.net
        assert len(net.direction.early.models) == 2
        assert not hasattr(net.onset, 'direction')
        scans = list(streams())
        batch = policy.sequences([scans], [torch.full((len(scans),), .05)])[0]
        h = ref = state = None
        started = False
        seq = []
        for p in scans:
            pred, _, _, h = net.step(p, h)
            seq.append(pred)
            a, ref = predict_command(reference, p, ref, started)
            b, state = predict_command(net, p, state, started)
            assert bool(a) == bool(b)
            started |= bool(a)
        torch.testing.assert_close(torch.stack(seq), batch)
        assert torch.isfinite(batch).all()
    finally:
        trainer.close()


def test_features_identical_with_or_without_post_onset_frames(tmp_path):
    from tools.fit_short_flight import examples
    policy = Policy()
    policy.direction = DirectionHead()
    rows = [dict(points=p, moving_count=0, target=-1, acquired=[]) for p in streams()]
    rows[6].update(moving_count=3, target=9, acquired=[2., 2.1, 2.2])
    path = tmp_path / "10_1.pt"
    torch.save(rows, path)
    a = examples(policy, [path])
    rows[6].update(moving_count=1, target=1, acquired=[38.])
    torch.save(rows[:7], path)
    b = examples(policy, [path])
    torch.testing.assert_close(a[0], b[0])
    assert all(not torch.equal(x, y) for x, y in zip(a[1:], b[1:]))


def test_short_flight_trainer_preserves_original_weights(tmp_path):
    from tools.fit_short_flight import run
    from rl.p2 import MotionGate
    policy = Policy()
    policy.onset = copy.deepcopy(policy)
    policy.onset.motion = MotionGate()
    policy.add_dynamics()
    policy.direction = DirectionHead()
    src = tmp_path / 'base.pt'
    torch.save(dict(geometry=geometry_id(), model=policy.state_dict(), version=VERSION), src)
    captures = []
    for i in range(2):
        rows = [dict(points=p, moving_count=0, target=-1, acquired=[]) for p in streams()]
        rows[6+i].update(moving_count=3, target=2+7*i, acquired=[2., 2.1, 2.2])
        path = tmp_path / f'101_{i}.pt'
        torch.save(rows, path)
        captures.append(path)
    output = tmp_path / 'model.pt'
    with pytest.raises(ValueError):
        run(src, output, captures * 2)
    run(src, output, captures)
    trained = torch.load(output, weights_only=True)['model']
    assert 'direction.early.models.5.0.weight' in trained
    assert all(torch.equal(v, trained[k]) for k, v in policy.state_dict().items())
    assert all(torch.isfinite(v).all() for v in trained.values())
