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


def test_v4_best_warm_start_and_v7_resume_preserve_detector(tmp_path):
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
    assert warm.read_bytes() == initial and VERSION == 7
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


def test_idle_augmentation_never_repeats_a_moving_scan():
    from rl.p2 import _with_idle_examples
    long_wait = episode(600)
    early = episode(2)
    a, negative, b = list(_with_idle_examples([long_wait, early]))
    assert a is long_wait and b is early
    assert len(negative) == 12 and all(r['target'] == -1 for r in negative)
    assert len(long_wait) == 602 and len(early) == 4


def test_repeated_stationary_scans_then_immediate_command(tmp_path):
    torch.manual_seed(41)
    learner = Trainer(tmp_path, net=Policy())
    with torch.no_grad():
        learner.net.onset.commit.bias.fill_(-8.)
    calibrate_onset(learner.net, [episode(8), episode(16)])
    hidden = None
    for i, row in enumerate(episode(600)):
        zone, hidden = predict_command(learner.net, row['points'], hidden, i > 600)
        assert bool(zone) == (i >= 600)
    learner.close()


def test_v5_latest_can_resume_as_v7_without_reordering_optimizer(tmp_path):
    from rl.p2 import MotionGate
    old = Policy()
    optimizer = torch.optim.AdamW(old.parameters())
    optimizer.zero_grad()
    old.zone.weight.sum().backward()
    optimizer.step()
    old.onset = copy.deepcopy(old)
    old.onset.motion = MotionGate()
    onset = torch.optim.AdamW(old.onset.motion.parameters())
    torch.save(dict(version=5, geometry=geometry_id(), model=old.state_dict(),
                    shots=99, updates=13, optimizer=optimizer.state_dict(),
                    onset_optimizer=onset.state_dict()), tmp_path/'latest.pt')
    learner = Trainer(tmp_path)
    assert learner.total == 99 and learner.updates == 13
    assert not learner.net.dynamics.weight.count_nonzero()
    torch.testing.assert_close(learner.opt.state[learner.net.zone.weight]['exp_avg'],
                               optimizer.state[old.zone.weight]['exp_avg'])
    learner.batch = [episode()]
    learner.close()
    resumed = Trainer(tmp_path)
    assert resumed.updates == 14 and len(resumed.opt.param_groups) == 2
    torch.testing.assert_close(learner.net.dynamics.weight, resumed.net.dynamics.weight)
    resumed.close()


def test_both_learned_heads_can_start_even_on_identical_returns(tmp_path):
    from rl.motion import MotionMixture
    learner = Trainer(tmp_path, evaluate=True, net=Policy())
    net = learner.net
    gate = net.onset.motion
    gate.mixture = MotionMixture(copy.deepcopy(gate))
    with torch.no_grad():
        net.onset.commit.bias.fill_(-100.)
        net.ball.bias.fill_(100.)
        for head in (gate, gate.mixture.prior):
            head.head.weight.zero_()
            head.head.bias.fill_(10.)
    hidden = None
    for _ in range(4):
        zone, hidden = predict_command(net, cloud(.93), hidden, False)
        assert not zone
    assert predict_command(net, cloud(.93), hidden, False)[0] != 0
    with torch.no_grad():
        for head in (gate, gate.mixture.prior):
            head.head.bias.fill_(-10.)
    assert predict_command(net, cloud(.5), hidden, False)[0] == 0
    learner.close()


def test_continuous_similarity_never_disables_an_expert_by_distance():
    from rl.motion import MotionMixture
    from rl.p2 import MotionGate
    mix = MotionMixture(MotionGate())
    old = mix.frame(cloud(.93), torch.ones(1))
    def strengths(metres):
        frame = mix.frame(cloud(.93 - metres/9.), torch.ones(1))
        return mix.support(frame, old, old)
    close, far = strengths(.01999), strengths(.02001)
    assert (close >= far).all() and (far > 0).all()
    assert (close - far).max() < .001
    assert not mix.support(old, old, mix.frame(torch.zeros_like(cloud(0)), torch.ones(1))).any()


def test_mixed_live_matches_training_and_resumes(tmp_path):
    from rl.motion import MotionMixture
    from rl.p2 import _onset_examples, MotionGate
    model = Policy()
    model.onset = copy.deepcopy(model)
    model.onset.motion = MotionGate()
    model.onset.motion.mixture = MotionMixture(MotionGate())
    with torch.no_grad():
        model.onset.motion.head.bias.fill_(3.)
        model.onset.motion.mixture.prior.head.bias.fill_(-3.)
    learner = Trainer(tmp_path, net=model)
    eps = [episode(8), episode(9)]
    x, base, y, _, support = _onset_examples(model, eps)
    assert len(support) == len(y) == 13
    expected = model.onset.motion(x, base, support).flatten()
    actual = []
    for rows in eps:
        history, state = [], None
        for i,r in enumerate(rows):
            p = r['points']
            mix = model.onset.motion.mixture
            frame = mix.frame(p, model.ball(model.encoder(p)).flatten())
            s = mix.support(frame, history[-2], history[-4]) if i >= 4 else None
            logits, _, _, state = model.onset.step(p, state, support=s)
            if i >= 4:
                actual.append(logits[1:].logsumexp(0) - logits[0])
            history.append(frame)
    torch.testing.assert_close(expected, torch.stack(actual))
    prior = copy.deepcopy(model.onset.motion.mixture.prior.state_dict())
    before = model.onset.motion.mixture.correction.detach().clone()
    learner.batch = eps
    learner.close()
    resumed = Trainer(tmp_path)
    assert resumed.updates == 1
    mix = resumed.net.onset.motion.mixture
    assert not torch.equal(before, mix.correction)
    torch.testing.assert_close(mix.log_weights, model.onset.motion.mixture.log_weights)
    assert not any(p.requires_grad for p in mix.prior.parameters())
    for key,value in prior.items():
        torch.testing.assert_close(value, mix.prior.state_dict()[key])
    resumed.close()
