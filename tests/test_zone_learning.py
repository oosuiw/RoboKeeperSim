
import pytest

torch = pytest.importorskip('torch')
from rl.p2 import VERSION, geometry_id
from rl.zone_control import (ZoneActor, ZoneStream, encode, file_digest,
                             observation, rollout)
from rl.zone_detail import DETAIL_DIM
from rl.zone_assisted import AssistedQRSAC
from tools.train_zone_rl import command_score, identity
from test_ball_direction import policy


def test_detail_warm_start_and_policy_step(tmp_path):
    torch.manual_seed(930)
    net = policy()
    net.onset.commit.weight.data.zero_()
    net.onset.commit.bias.data.fill_(7.)
    warm = tmp_path / 'warm.pt'
    torch.save(dict(version=VERSION, geometry=geometry_id(), model=net.state_dict()), warm)
    stream = ZoneStream(warm)
    rows = []
    for i in range(14):
        p = torch.rand(8, 13)
        p[:, 0] = .93 - max(i-5,0)*.08
        p[:, 1] *= .12
        p[:, 2] = .16
        p[:, 4] = 2/95
        p[:, 5] = 1 if i % 2 else -1
        rows.append(dict(points=p, ms=i*50, target=4 if i >= 5 else -1, moving_count=int(i>=5)))
    ep = encode(stream.net, rows, detail=True)
    warm_actor = ZoneActor(stream.net.direction)
    actor = ZoneActor(stream.net.direction, DETAIL_DIM)
    a = rollout(warm_actor, [ep])[1]
    batch, b, _ = rollout(actor, [ep], reward_mode='correction', auxiliary=True)
    assert a == b and batch['obs'].size(1) == 33+DETAIL_DIM
    assert batch['obs'][0, -12:].sum() == 0
    assert batch['obs'][1, -12:].argmax().item() == b[0][0]
    assert batch['target'][:5].eq(-1).all()
    instance = AssistedQRSAC(actor, updates=1, batch_size=8, atoms=4)
    instance.update(batch)
    assert not torch.equal(actor.residual[-1].weight, torch.zeros_like(actor.residual[-1].weight))
    saved = tmp_path / 'controller.pt'
    torch.save(dict(version=1, warm_sha256=file_digest(warm), detail_dim=DETAIL_DIM,
                    residual=actor.residual.state_dict()), saved)
    restored = ZoneStream(warm, saved)
    expected = rollout(actor, [ep])[1][0]
    for _ in range(2):
        restored.reset()
        assert [restored.step(row['points'])-1 for row in rows] == expected
    missing = dict(ep)
    del missing['detail']
    with pytest.raises(ValueError, match='detail'):
        rollout(restored.actor, [missing])


def test_no_shared_seed_across_modes():
    a = dict(file='missing-a', sha256='abc', shot_id=(1,7), sensor_mode='empirical')
    b = dict(file='missing-b', sha256='def', shot_id=(1,7), sensor_mode='kick_v2')
    assert identity([a]) & identity([b]) == {(1,7)}


def test_command_score_responds_to_accuracy_and_corrections():
    m = dict(n=200, on=195, first_mae=1.5, first_exact=.25, within_one=.6,
             corrected_next=.5, second_exact=.6, third_exact=.7, scan_rate=.65,
             changes=2.1, big=.2)
    for k in ('corrected_next','second_exact','within_one','first_exact'):
        assert command_score(dict(m, **{k:m[k]+.05})) > command_score(m)
    assert command_score(dict(m,first_mae=1.4)) > command_score(m)
    with pytest.raises(ValueError):
        command_score(dict(m,on=0))


def test_responsive_reward_is_ordered_and_allows_correction():
    from rl.zone_reward import responsive_reward
    action = torch.arange(12)[None, None, :]
    previous = torch.arange(-1, 12)[None, :, None]
    target = torch.arange(12)[:, None, None]
    tick = torch.zeros_like(target)
    r = responsive_reward(action, target, previous, tick)
    assert torch.equal(r.argmax(-1), target.view(12, 1).expand(12, 13))
    assert r[0, 0].diff().lt(0).all()
    assert r.min() >= -12 and r.max() == 12
    for t in [1, 2, 11]:
        vals = responsive_reward(action, target, previous, tick+t)
        exact = vals.gather(-1, target.expand(12, 13, 1))
        assert ((vals < exact) | (action == target)).all()
        assert (exact[:, 1:] == exact[:, 1:2]).all()
    assert (responsive_reward(action, target, previous, tick-1) == -12).all()


def test_evidence_controller_does_not_copy_previous_choice():
    from rl.ball_direction import BallDirection
    actor = ZoneActor(BallDirection(), DETAIL_DIM, policy='evidence')
    feat = torch.randn(8, 21 + DETAIL_DIM)
    obs = observation(feat, torch.arange(8))
    torch.testing.assert_close(actor(obs), actor.prior(feat[:, :21]))
    # Equal confidence, different previous labels give the same correction.
    with torch.no_grad():
        actor.residual.body[-1].weight.normal_()
    x = torch.cat((obs, torch.ones(8, 12)/12), -1)
    y = x.clone()
    y[:, -24:-12] = y[:, -24:-12].flip(-1)
    torch.testing.assert_close(actor.residual(x), actor.residual(y))


def test_two_identical_sensor_views_require_explicit_pair_and_distinct_modes(tmp_path):
    from tools.train_zone_rl import load_split
    path = tmp_path / 'views.pt'
    a = dict(sha256='same', shot_id=(15, 2), sensor_mode='empirical')
    b = dict(a, sensor_mode='kick_v2')
    torch.save(dict(source='warm', episodes=[a, b]), path)
    with pytest.raises(ValueError, match='Repeated'):
        load_split([path], 'warm')
    assert load_split([path], 'warm', paired=True) == [a, b]
    for other in (a, dict(b, shot_id=(15,3)), dict(b, sensor_mode='unspecified')):
        torch.save(dict(source='warm', episodes=[a, other]), path)
        with pytest.raises(ValueError):
            load_split([path], 'warm', paired=True)


def test_action_expansion_is_valid_only_for_early_observations():
    from rl.zone_replay import expand_early
    from rl.zone_reward import responsive_reward
    from rl.ball_direction import BallDirection
    actor = ZoneActor(BallDirection())
    shots = [dict(features=torch.randn(n, 21), start=0, first=1, target=3)
             for n in [4, 2]]
    batch, _, _ = rollout(actor, shots, reward_mode='responsive', auxiliary=True)
    after = batch['next_obs'].clone()
    wide = expand_early(batch)
    assert len(wide['action']) == 6 + 3*11
    for i in range(6):
        rows = (wide['obs'] == batch['obs'][i]).all(1)
        if int(batch['age'][i]) not in (0, 1):
            assert rows.sum() == 1
            continue
        assert sorted(wide['action'][rows].tolist()) == list(range(12))
        for j in rows.nonzero().flatten():
            act = wide['action'][j]
            prev = int(wide['obs'][j, -12:].argmax()) if wide['obs'][j, -12:].any() else -1
            assert wide['reward'][j] == responsive_reward(
                act, torch.tensor(3), torch.tensor(prev), batch['age'][i])
            if batch['done'][i]:
                assert not wide['next_obs'][j].any()
            else:
                assert torch.equal(wide['next_obs'][j, :-12], after[i, :-12])
                assert wide['next_obs'][j, -12:].sum() == 1
                assert wide['next_obs'][j, -12+int(act)] == 1
    assert torch.equal(after, batch['next_obs'])
    agent = AssistedQRSAC(actor, expand_actions=True, updates=1, atoms=4, batch_size=8)
    agent.update(batch)
    assert agent.size == len(wide['action'])
    assert not {'target','age','utilities'} & set(agent.replay)


def test_paired_validation_needs_both_views_of_the_same_physical_shot(tmp_path):
    from tools.train_zone_rl import load_split
    path = tmp_path/'pair.pt'
    a = dict(sha256='one', shot_id=(42, 0), sensor_mode='kick_v2', target=3)
    b = dict(a, sha256='two', sensor_mode='empirical', target=4)
    torch.save(dict(source='warm', episodes=[a]), path)
    with pytest.raises(ValueError, match='Missing sensor'):
        load_split([path], 'warm', paired=True)
    torch.save(dict(source='warm', episodes=[a, b]), path)
    with pytest.raises(ValueError, match='targets'):
        load_split([path], 'warm', paired=True)
