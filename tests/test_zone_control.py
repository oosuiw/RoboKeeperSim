import copy

import pytest
torch = pytest.importorskip('torch')

from rl.p2 import VERSION, geometry_id
from rl.zone_control import ZoneActor, ZoneStream, encode, evaluate, load_actor, observation, rollout
from test_ball_direction import policy


def test_initial_policy_and_replay_boundaries():
    torch.manual_seed(4)
    net = policy()
    actor = ZoneActor(net.direction)
    x = torch.randn(8, 21)
    prev = torch.arange(-1, 7)
    torch.testing.assert_close(actor(observation(x, prev)), net.direction(x))
    assert not any(p.requires_grad for p in actor.prior.parameters())
    shots = [dict(features=x, start=s, first=f, target=y)
             for s, f, y in [(3, 3, 4), (8, 5, 8), (6, 7, 3), (8, 8, -1)]]
    batch, commands, _ = rollout(actor, shots)
    assert [len(c) for c in commands] == [5, 0, 2, 0]
    assert batch['done'].tolist() == [False]*4 + [True, False, True]
    assert not batch['next_obs'][batch['done']].any()
    assert not batch['obs'][[0, 5], 21:].any()
    assert batch['obs'][1, 21 + commands[0][0]] == 1
    assert batch['reward'][5] == -10
    m, _ = evaluate(actor, shots)
    assert m['on'] == m['miss'] == m['early'] == m['quiet_cases'] == 1
    assert m['n'] == 3


def test_stream_matches_replay_and_no_target_leakage(tmp_path):
    torch.manual_seed(6)
    net = policy()
    net.onset.commit.weight.data.zero_()
    net.onset.commit.bias.data.fill_(5.)
    warm = tmp_path/'warm.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), warm)
    stream = ZoneStream(warm)
    rows = [dict(points=torch.rand(13, 13), ms=50.*i, moving_count=int(i >= 2),
                 target=3 if i >= 2 else -1) for i in range(10)]
    ep = encode(stream.net, rows)
    assert ep['start'] == 0
    other = copy.deepcopy(rows)
    for i, row in enumerate(other):
        row.update(target=7 if i >= 4 else -1, moving_count=int(i >= 4))
    changed = encode(stream.net, other)
    assert ep['start'] == changed['start']
    torch.testing.assert_close(ep['features'], changed['features'])
    with torch.no_grad():
        stream.actor.residual[-1].weight.normal_()
    _, cmds, _ = rollout(stream.actor, [ep])
    expected = [a+1 for a in cmds[0]]
    for _ in range(2):
        stream.reset()
        assert [stream.step(row['points']) for row in rows] == expected
    with pytest.raises(ValueError, match='different warm'):
        load_actor(stream.net, 'bad', warm)


def test_bundle_checks_warm_and_replays_ordinal_members(tmp_path):
    from rl.zone_control import bundle_controllers, file_digest, load_perception
    from rl.zone_ordinal import OrdinalExpert
    torch.manual_seed(12)
    warm, gate, bad, output = [tmp_path/name for name in ('warm', 'gate', 'bad', 'team')]
    net = policy()

    def save(path):
        torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), path)
    save(warm)
    net.onset.commit.bias.data.add_(.3)
    save(gate)
    next(net.direction.parameters()).data.add_(.01)
    save(bad)
    base = load_perception(warm)
    members = []
    for i in range(2):
        actor = ZoneActor(base.direction, 32, policy='evidence')
        actor.residual.body[-1].bias.data.normal_()
        actor.attach_ordinal(OrdinalExpert(), .5)
        path = tmp_path/f'member{i}'
        torch.save(dict(version=1, warm_sha256=file_digest(warm), policy='evidence',
                        detail_dim=32, ordinal=actor.ordinal.state_dict(), blend=.5,
                        residual=actor.residual.state_dict()), path)
        members.append(path)
    with pytest.raises(ValueError, match='Only onset'):
        bundle_controllers(warm, members, output, gate=bad)
    bundle_controllers(warm, members, output, gate=gate)
    with pytest.raises(ValueError, match='different warm'):
        ZoneStream(warm, output)
    stream = ZoneStream(gate, output)
    obs = torch.randn(8, 65)
    expected = torch.stack([load_actor(base, file_digest(warm), p)(obs) for p in members]).mean(0)
    torch.testing.assert_close(stream.actor(obs), expected)
    with pytest.raises(FileExistsError):
        bundle_controllers(warm, members, output)


def test_first_member_routing_uses_only_command_history():
    from rl.zone_control import ZoneEnsemble
    net = policy()
    first, later = [ZoneActor(net.direction) for _ in range(2)]
    later.residual[-1].bias.data[2] = 17.
    combo = ZoneEnsemble([first, later], first_count=1)
    rows = observation(torch.rand(4, 21), torch.tensor([-1, 0, 11, -1]))
    output = combo(rows)
    torch.testing.assert_close(output[[0, 3]], first(rows[[0, 3]]))
    torch.testing.assert_close(output[1:3], later(rows[1:3]))
    torch.testing.assert_close(output[:1], combo(rows[:1]))
    with pytest.raises(ValueError, match='separate'):
        ZoneEnsemble([first], first_count=1)


def test_selective_reversal_never_delays_first_correction():
    from rl.zone_control import greedy_command
    scores = torch.zeros(6, 12)
    scores[:, 4] = .12
    scores[4, 4] = .6
    prev = torch.tensor([-1, 5, 5, 3, 3, 8])
    older = torch.tensor([-1, -1, 4, 2, 4, 4])
    assert greedy_command(scores, prev, older).tolist() == [4]*6
    assert greedy_command(scores, prev, older, .25).tolist() == [4, 4, 5, 4, 4, 4]


def test_compare_policies_with_different_gates(tmp_path):
    from tools.eval_zone_rl import compare
    from rl.zone_control import file_digest
    net = policy()
    w1, w2 = tmp_path/'before.pt', tmp_path/'after.pt'
    cache1, cache2 = tmp_path/'one.pt', tmp_path/'two.pt'
    shot = dict(features=torch.randn(4, 21), target=4, first=1, start=1,
                count=3, sha256='same', file='same.pt', shot_id=(82, 0))
    for w, path, start in [(w1, cache1, 2), (w2, cache2, 1)]:
        net.onset.commit.bias.data.add_(.5)
        torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), w)
        torch.save(dict(source=file_digest(w), episodes=[dict(shot, start=start)]), path)
    results = compare(w2, [], [cache2], [], reference_warm=w1, reference_test=[cache1])
    assert results['reference']['command']['late'] == 1
    assert results['warm']['command']['on'] == 1
    assert results['warm']['paired']['common_on'] == 0
    torch.save(dict(source=file_digest(w1), episodes=[dict(shot, sha256='other')]), cache1)
    with pytest.raises(ValueError, match='identical recordings'):
        compare(w2, [], [cache2], [], reference_warm=w1, reference_test=[cache1])
    with pytest.raises(ValueError, match='both reference'):
        compare(w2, [], [cache2], [], reference_warm=w1)


def test_empty_roi_matches_masked_scan_in_mixture_and_stream(tmp_path):
    from rl.motion import MotionMixture
    torch.manual_seed(148)
    net = policy()
    net.onset.motion.mixture = MotionMixture(copy.deepcopy(net.onset.motion))
    net.onset.commit.bias.data.fill_(-100.)
    for head in (net.onset.motion, net.onset.motion.mixture.prior):
        head.head.weight.data.zero_()
        head.head.bias.data.fill_(-100.)
    warm = tmp_path/'empty.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), warm)
    stream = ZoneStream(warm)
    scans = [torch.rand(4, 13) if i % 3 == 0 else torch.empty(0, 13) for i in range(10)]
    padded = [p if len(p) else torch.zeros(1, 13) for p in scans]

    def replay(clouds):
        return encode(stream.net, [dict(points=p, ms=i*50, moving_count=0, target=-1)
                                   for i, p in enumerate(clouds)], detail=True)

    real, masked = replay(scans), replay(padded)
    assert real['start'] == masked['start'] == len(scans)
    for name in ('features', 'detail'):
        torch.testing.assert_close(real[name], masked[name])
    for clouds in (scans, padded):
        stream.reset()
        assert [stream.step(p) for p in clouds] == [0]*len(scans)


def test_missed_scan_only_realigns_the_ball_reference():
    from rl.zone_control import _align_gap
    direction = policy().direction
    previous = torch.zeros(1, 8, 12)
    previous[0, :, 1] = torch.arange(8) / 100.
    original = previous.clone()
    current = torch.zeros(1, 1, 12)
    raw = direction.features(current, previous)[0].reshape(21)
    before, after = ((None, previous),), ((None, current),)

    def align(intervals):
        return _align_gap(direction, raw, before, after, intervals)

    assert align([.05]*8) is raw
    assert align([.05]*6 + [.10, .10]) is raw
    assert align([.05]*6 + [.10]) is raw
    assert align([.05]*7 + [.15]) is raw
    # Horizontal reference feature is ten times the median in metres.
    assert raw[4].item() == pytest.approx(.2)
    assert align([.05]*7 + [.10])[4].item() == pytest.approx(.3)
    # A missing lag 4 leaves the midpoint of the real lags 6 and 8.
    assert align([.05]*4 + [.10] + [.05]*3)[4].item() == pytest.approx(.2)
    torch.testing.assert_close(previous, original)


def test_gap_alignment_stream_matches_replay_and_resets(tmp_path):
    torch.manual_seed(13)
    net = policy()
    net.onset.commit.weight.data.zero_()
    net.onset.commit.bias.data.fill_(10.)
    warm = tmp_path/'missed.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), warm)
    stream = ZoneStream(warm, align_gaps=True)
    rows = [dict(points=torch.rand(10, 13), ms=50.*i, moving_count=int(i >= 10),
                 target=3 if i >= 10 else -1) for i in range(23) if i != 9]
    episode = encode(stream.net, rows, align_gaps=True)
    expected = rollout(stream.actor, [episode])[1][0]
    for _ in range(2):
        stream.reset()
        assert not stream.intervals
        got = [stream.step(row['points'], .1 if i == 9 else .05) for i, row in enumerate(rows)]
        assert got == [0]*episode['start'] + [a+1 for a in expected]


def test_detector_gap_advances_only_memory_without_emitting(tmp_path):
    torch.manual_seed(25)
    net = policy()
    net.onset.commit.weight.data.zero_()
    net.onset.commit.bias.data.fill_(-20.)
    net.onset.motion.head.weight.data.zero_()
    net.onset.motion.head.bias.data.fill_(-20.)
    warm = tmp_path/'onset-gap.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), warm)
    stream = ZoneStream(warm, align_onset=True, align_gaps=True)
    rows = [dict(points=torch.rand(7, 13), ms=50.*i, moving_count=0, target=-1)
            for i in range(18) if i != 10]
    ep = encode(stream.net, rows, align_onset=True, align_gaps=True)
    regular = encode(stream.net, rows, align_gaps=True)
    assert ep['start'] == len(rows)
    torch.testing.assert_close(ep['features'], regular['features'])
    for i, row in enumerate(rows):
        assert stream.step(row['points'], .1 if i == 10 else .05) == 0
    stream.reset()
    assert not stream.recent
