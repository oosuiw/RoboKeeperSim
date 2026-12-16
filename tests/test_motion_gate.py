"""CPU regressions for the point-only motion gate and v4 migration."""
import copy

import pytest

torch = pytest.importorskip('torch')
from rl.p2 import (Policy, Trainer, VERSION, calibrate_onset, geometry_id,
                   optimize_onset, predict_command)
from rl.p2_input import CHANNELS


def cloud(x):
    points = torch.zeros(1, CHANNELS)
    points[0, 0] = x
    points[0, 5] = 1.
    return points


def episode(n=8):
    rows = []
    for i in range(n+2):
        moving = i >= n
        rows.append(dict(points=cloud(.65 if moving else .94), action=0,
                         moving_count=int(moving), target=4 if moving else -1,
                         labels=torch.ones(1), logp=torch.tensor(0.), weight=1.,
                         **{'return': 0.}))
    return rows


def test_gate_learns_silent_single_returns_without_changing_zone_network(tmp_path):
    torch.manual_seed(7)
    model = Policy()
    with torch.no_grad():
        model.commit.weight.zero_()
        model.commit.bias.fill_(-4.)
    learner = Trainer(tmp_path, net=model)
    rows = [episode(8), episode(10)]
    gate = model.onset.motion
    before = gate.head.weight.clone()
    reference = {k: v.clone() for k, v in model.state_dict().items()
                 if not k.startswith('onset.motion.')}
    assert optimize_onset(model, learner.onset_opt, rows) > 0.
    assert not torch.equal(gate.head.weight, before)
    assert calibrate_onset(model, rows) < .1
    for key, value in reference.items():
        torch.testing.assert_close(model.state_dict()[key], value)
    hidden = None
    for r in episode(9)[:-1]:
        zone, hidden = predict_command(model, r['points'], hidden, False)
        assert bool(zone) == (r['target'] >= 0)
    # A padded frame cannot cause a false start, nor interrupt a running stream.
    empty = torch.zeros_like(cloud(0.))
    with torch.no_grad():
        model.onset.commit.bias.fill_(100.)
    assert predict_command(model, empty, None, False)[0] == 0
    assert predict_command(model, empty, None, True)[0] != 0
    learner.close()


def test_batched_and_streaming_gate_have_identical_causal_history(tmp_path):
    torch.manual_seed(11)
    learner = Trainer(tmp_path, net=Policy())
    detector = learner.net.onset
    with torch.no_grad():
        detector.motion.head.weight.normal_(0., .02)
    stream = [cloud(.93), cloud(.91), cloud(.92), cloud(.94), cloud(.73), cloud(.55)]
    batched = detector.sequences([stream, stream[:4]])[0]
    hidden = None
    for i, points in enumerate(stream):
        live, _, _, hidden = detector.step(points, hidden)
        torch.testing.assert_close(live, batched[i])
    torch.testing.assert_close(batched[:4], batched[-4:])
    learner.close()


def test_v4_best_warm_start_and_v5_resume_preserve_detector(tmp_path):
    old = Policy()
    optimizer = torch.optim.AdamW(old.parameters())
    old.onset = copy.deepcopy(old)
    with torch.no_grad():
        old.onset.commit.bias.add_(1.)
    warm = tmp_path/'warm.pt'
    torch.save(dict(version=4, geometry=geometry_id(), model=old.state_dict(),
                    shots=1152, updates=145, optimizer=optimizer.state_dict()), warm)
    initial = warm.read_bytes()
    learner = Trainer(tmp_path)
    assert learner.total == learner.updates == 0 and learner.source_shots == 1152
    inputs = [[r['points'] for r in episode()]]
    torch.testing.assert_close(old.onset.sequences(inputs)[0], learner.net.onset.sequences(inputs)[0])
    evaluation = Trainer(tmp_path, evaluate=True, checkpoint=warm, write_log=False)
    assert evaluation.total == 1152 and evaluation.onset_opt is None
    assert not any(p.requires_grad for p in evaluation.net.onset.parameters())
    evaluation.close()
    learner.batch = [episode()]
    learner.total = 1
    learner.save()
    assert learner.onset_opt.state and learner.onset_loss is not None
    learner.close()
    resumed = Trainer(tmp_path)
    assert resumed.total == resumed.updates == 1 and resumed.onset_opt.state
    assert resumed.onset_loss == learner.onset_loss
    for key, value in learner.net.onset.state_dict().items():
        torch.testing.assert_close(resumed.net.onset.state_dict()[key], value)
    assert warm.read_bytes() == initial and VERSION == 5
    resumed.close()
    with pytest.raises(FileNotFoundError):
        Trainer(tmp_path, evaluate=True, checkpoint=tmp_path/'no-such.pt')
    with pytest.raises(ValueError):
        Trainer(tmp_path, checkpoint=warm)


def test_exported_warm_keeps_zone_parameters_and_resets_counters(tmp_path):
    from tools.warm_continuous import fit_continuous

    base = Policy()
    source = tmp_path/'prior.pt'
    torch.save(dict(version=4, geometry=geometry_id(), model=base.state_dict(), shots=1152), source)
    dest = tmp_path/'next'/'warm.pt'
    with pytest.raises(ValueError):
        fit_continuous([], source, source, {})
    fit_continuous([episode() for _ in range(16)], source, dest, dict(seed=2))
    exported = torch.load(dest, weights_only=True)
    assert exported['calibration_shots'] == 16 and 'optimizer' not in exported
    with torch.no_grad():
        exported['model']['onset.motion.batches'].fill_(1)
    torch.save(exported, dest)
    learner = Trainer(dest.parent)
    try:
        assert learner.total == 0 and learner.source_shots == 1152
        assert learner.net.onset.motion.batches.item() == 2
        for k, v in base.state_dict().items():
            torch.testing.assert_close(learner.net.state_dict()[k], v)
    finally:
        learner.close()
