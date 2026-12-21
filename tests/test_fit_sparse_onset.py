"""Sparse motion calibration only changes the selected motion head coefficients."""
import copy

import pytest

torch = pytest.importorskip('torch')
from rl.motion import MotionMixture
from rl.p2 import MotionGate, Policy, Trainer, VERSION, geometry_id
from rl.p2_input import CHANNELS
from tools.fit_sparse_onset import feature_mask, fit, run, training_weights


def episode(first, count):
    rows = []
    for i in range(first + 3):
        moving = i >= first
        p = torch.zeros(2, CHANNELS)
        p[:, 0] = .65 if moving else .94
        p[:, 5] = 1 if i % 2 else -1
        rows.append(dict(points=p, target=5 if moving else -1,
                         moving_count=(count if i == first else 1) if moving else 0))
    return rows


def model():
    torch.manual_seed(32)
    net = Policy()
    net.onset = copy.deepcopy(net)
    net.add_dynamics()
    net.onset.motion = MotionGate()
    net.onset.motion.mixture = MotionMixture(MotionGate())
    return net


def test_only_first_sparse_scan_is_upweighted_and_waits_are_negative():
    episodes = [episode(6, n) for n in (1, 2, 3)]
    assert training_weights(episodes).tolist() == [75., 75., 4., 1.] * 2 + [75., 75., 1., 1.]
    episodes[0][4]['target'] = 0
    with pytest.raises(ValueError, match='disagree'):
        training_weights(episodes)


def test_export_reload_preserves_encoder_mixture_and_zone(tmp_path):
    source, output = tmp_path / 'initial.pt', tmp_path / 'warm.pt'
    net = model()
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), source)
    capture = tmp_path / 'episode.pt'
    torch.save(episode(8, 1), capture)
    stats = run(source, output, [capture])
    assert stats['shots'] == stats['sparse_first'] == 1 and stats['after'] < stats['before']
    trained = Trainer(tmp_path, evaluate=True, checkpoint=output)
    gate = net.onset.motion
    mask = feature_mask(gate)
    before = gate.head.weight[0]
    after = trained.net.onset.motion.head.weight[0]
    assert not torch.equal(before[:-1][mask], after[:-1][mask])
    assert torch.equal(before[:-1][~mask], after[:-1][~mask])
    assert before[-1] == after[-1]
    for k, v in trained.net.state_dict().items():
        if not k.startswith('onset.motion.head.'):
            assert torch.equal(v, net.state_dict()[k]), k
    trained.close()
    with pytest.raises(ValueError, match='Duplicate'):
        run(source, output, [capture, capture])
    with pytest.raises(ValueError, match='separate'):
        run(source, source, [capture])


def test_empty_or_negative_only_data_cannot_replace_a_detector():
    net = model()
    with pytest.raises(ValueError, match='both'):
        fit(net, [episode(10, 1)[:8]])


def test_startup_fit_can_respond_immediately_and_preserves_full_history(tmp_path):
    net = model()
    source, output = tmp_path / 'initial.pt', tmp_path / 'startup.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), source)
    path = tmp_path / 'train.pt'
    torch.save(episode(9, 2), path)
    stats = run(source, output, [path], startup_only=True)
    assert stats['moving'] > 0
    original = Trainer(tmp_path, evaluate=True, checkpoint=source)
    updated = Trainer(tmp_path, evaluate=True, checkpoint=output)
    try:
        a, b = original.net.onset, updated.net.onset
        for k, v in a.state_dict().items():
            assert torch.equal(v, b.state_dict()[k])
        stream = [r['points'] for r in episode(6, 2)]
        old = a.sequences([stream])[0]
        new = b.sequences([stream])[0]
        torch.testing.assert_close(old[4:], new[4:])
        assert not torch.equal(old[:4], new[:4])
        # An affirmative startup logit issues a command without a mandatory wait.
        with torch.no_grad():
            b.startup.weight.zero_()
            b.startup.bias.fill_(8.)
        from rl.p2 import predict_command
        assert predict_command(updated.net, stream[-1], None, False)[0] != 0
    finally:
        original.close()
        updated.close()


def test_validation_counts_latched_false_start_once_and_ignores_padding():
    from tools.fit_sparse_onset import validation_rows, validation_score, validation_key
    # A false start cannot also earn credit for a subsequent correct scan.
    idle = episode(10, 1)[:6]
    idle[4]['points'].zero_()
    rows = validation_rows([episode(6, 1), episode(5, 2), episode(4, 5), idle])
    logits = torch.tensor([1, 1, 1, 1, -1, 1, 1, 1, 1, 1, -1])
    stats = validation_score(logits, rows)
    assert stats == dict(false_starts=1, sparse=2, sparse_on_time=1, ordinary=1, ordinary_on_time=1)
    assert validation_key(dict(stats, false_starts=0, sparse_on_time=0)) > validation_key(stats)


def test_guarded_fit_can_keep_previous_detector_and_refuses_reused_data(tmp_path):
    net = model()
    source = tmp_path / 'source.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), source)
    tr, dev, idle = [tmp_path / name for name in ('tr.pt', 'dev.pt', 'idle.pt')]
    torch.save(episode(6, 1), tr)
    torch.save(episode(7, 2), dev)
    torch.save(episode(9, 1)[:7], idle)
    out = tmp_path / 'result.pt'
    with pytest.raises(ValueError, match='Duplicate'):
        run(source, out, [tr], dev=[tr])
    with pytest.raises(ValueError, match='startup|full-history'):
        run(source, out, [tr], startup_only=True, dev=[dev])
    stats = run(source, out, [tr], dev=[dev, idle])
    assert stats['selected']['false_starts'] <= stats['baseline']['false_starts']
    assert stats['selected']['sparse'] == 1 and stats['development_shots'] == 2
    saved = torch.load(out, weights_only=True)
    for name, value in net.state_dict().items():
        if not name.startswith('onset.motion.head.'):
            assert torch.equal(value, saved['model'][name])


def test_balanced_weights_apply_only_to_first_observation():
    from tools.fit_sparse_onset import balance_weights, motion_groups
    ep = episode(5, 1)
    ep[5]['acquired'] = [1.8, .17]
    ep[5]['ms'] = 70.
    groups = motion_groups([ep], [3]).expand(3, -1)
    weights = balance_weights(torch.tensor([0, 1, -1]), groups, 18, 2.)
    assert weights.tolist() == [90., 72., 1.]
    assert motion_groups([episode(5, 2)], [0])[0, 0].isinf()


def test_balanced_rank_protects_sparse_and_repeated_feints():
    from tools.fit_sparse_onset import balance_key
    base = dict(false_starts=0, ordinary_on_time=100, sparse_on_time=12,
                fast_on_time=16, repeat_on_time=9)
    for field in ['sparse_on_time', 'repeat_on_time', 'fast_on_time']:
        worse = dict(base, ordinary_on_time=110)
        worse[field] -= 1
        assert balance_key(worse, base) < balance_key(base, base)
    assert balance_key(dict(base, ordinary_on_time=110, false_starts=1), base) < balance_key(base, base)


def test_balanced_batches_keep_negative_only_episodes_and_global_ids(tmp_path):
    from tools.fit_sparse_onset import motion_batch, group_score
    net = model()
    files = [tmp_path / name for name in ('idle.pt', 'repeat.pt')]
    torch.save(episode(9, 1)[:6], files[0])
    shot = episode(5, 4)
    shot[5]['acquired'] = [.2]
    torch.save(shot, files[1])
    files[1].with_suffix('.json').write_text('{"kicker":{"feint_count":2}}')
    x, b, rows, groups = motion_batch(net, files, batch_size=1)
    assert rows[1].tolist() == [0, 0, 1, 1, 1]
    scores = group_score(torch.tensor([-1., -1., 1., 1., 1.]), rows, groups)
    assert scores['fast'] == scores['repeat'] == 1
    assert scores['fast_on_time'] == scores['repeat_on_time'] == 0
    assert scores['false_starts'] == 1
    single = motion_batch(net, files)
    torch.testing.assert_close(x, single[0])
    torch.testing.assert_close(b, single[1])
    with pytest.raises(ValueError, match='development'):
        run(tmp_path / 'src.pt', tmp_path / 'dst.pt', files, balance_motion=True)


def test_balanced_run_exports_only_the_motion_head(tmp_path):
    net = model()
    src, out = tmp_path / 'source.pt', tmp_path / 'out.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), src)
    train, dev = tmp_path / 'train.pt', tmp_path / 'dev.pt'
    torch.save(episode(5, 1), train)
    torch.save(episode(6, 3), dev)
    stats = run(src, out, [train], dev=[dev], balance_motion=True)
    assert stats['selected']['false_starts'] <= stats['baseline']['false_starts']
    state = torch.load(out, weights_only=True)['model']
    for key, val in net.state_dict().items():
        if not key.startswith('onset.motion.head.'):
            assert torch.equal(state[key], val)


def test_shared_motion_heads_match_the_earliest_causal_detector(tmp_path):
    from tools.combine_motion_heads import combine
    net = model()
    a = dict(version=VERSION, geometry=geometry_id(), model=net.state_dict())
    b = copy.deepcopy(a)
    b['model']['onset.motion.head.weight'][0, 0] += 3.
    b['model']['onset.motion.head.bias'][0] -= .1
    out = tmp_path / 'combined.pt'
    torch.save(combine(a, b), out)
    other = copy.deepcopy(net)
    other.load_state_dict(b['model'])
    trainer = Trainer(tmp_path, evaluate=True, checkpoint=out, write_log=False)
    try:
        gate = trainer.net.onset.motion
        x = torch.randn(10, gate.mean.numel())
        prior = torch.randn(10, 1)
        support = torch.rand(10, 4)
        with torch.no_grad():
            gate.mixture.correction.fill_(.3)
            for model_gate in (net.onset.motion, other.onset.motion):
                model_gate.mixture.correction.fill_(.3)
        expected = torch.maximum(net.onset.motion(x, prior, support),
                                 other.onset.motion(x, prior, support))
        torch.testing.assert_close(gate(x, prior, support), expected)
        assert 'alternate_delta' in dict(gate.named_buffers())
    finally:
        trainer.close()
    b['model']['zone.bias'][0] += 1.
    with pytest.raises(ValueError, match='Only'):
        combine(a, b)
