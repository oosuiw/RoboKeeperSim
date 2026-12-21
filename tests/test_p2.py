"""CPU checks for causal observations, continuous commands, PPO scoring and checkpoints."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from rl.p2 import choose, Policy, Trainer, observe, perception_stats, score_commands, change_cost
from rl.p2_input import roi


def frame(emit, stamp, entity=6):
    return NS(hit=np.ones((1, 2), bool), xyz=np.array([[[7., 0., .3], [8., .2, 1.5]]]),
              entity=np.array([[entity, 8]]), ring=np.array([[95, 0]]), t_emit=emit,
              timestamp=np.full((1, 2), stamp))


def test_early_weighted_rewards_and_change_costs():
    perfect = score_commands([0, 5, 5, 5, 5, 5, 5], 1, 5)
    assert perfect['rewards'] == [0, 20, 10, 5, 3, 2, 1+10]
    assert perfect['reward'] == 51
    assert score_commands([0, 4, 4, 4, 4, 4, 4], 1, 5)['rewards'] == [0, -2, -1, -.5, -.3, -.2, -.1]
    assert score_commands([0, 4, 5, 5], 1, 5)['reward'] == pytest.approx(-2+10+5-.06)
    assert score_commands([0, 5, 4, 5], 1, 5)['changes'] == 2
    assert score_commands([0, 5, 4, 5], 1, 5)['change_penalty'] == pytest.approx(2.36)
    assert change_cost(5, 11, 5) == pytest.approx(4.8)
    assert change_cost(5, 11, 5) > change_cost(5, 4, 5) > change_cost(5, 5, 5)
    assert score_commands([5, 4, 5], 0, 5)['reward'] > score_commands([5, 11, 5], 0, 5)['reward']


@pytest.mark.parametrize('distance,penalty', [(1, 2), (2, 5), (3, 8), (4, 12), (11, 12)])
def test_zone_error_is_graded_symmetric_and_tapers(distance, penalty):
    for truth, zone in ((1, 1+distance), (12, 12-distance)):
        result = score_commands([zone]*3, 0, truth)
        assert result['rewards'] == [-penalty, -penalty/2, -penalty/4]
        assert result['outcome'] == 'wrong'


def test_timing_penalties_and_unobservable_onset():
    early = score_commands([5]*30, 1, 5)
    assert early['outcome'] == 'early' and early['reward'] == -20
    late = score_commands([0, 0, 5], 1, 5)
    assert late['outcome'] == 'late' and late['rewards'] == [0, -27, 10]
    missing = score_commands([0, 0, 0], 1, 5)
    assert missing['outcome'] == 'missing' and missing['rewards'] == [0, -27, -21]
    assert missing['reward'] == sum(missing['rewards']) < late['reward']
    assert score_commands([0, 0], None, 5)['reward'] == 0
    assert score_commands([], None, 5)['reward'] == 0
    assert score_commands([5, 5], None, 5)['reward'] == -20


def test_waiting_never_beats_issuing_then_correcting():
    # Check even the worst possible switch, in every direction and zone.
    for truth in range(1, 13):
        for later in range(1, 13):
            waiting = score_commands([0, later], 0, truth)['reward']
            for now in range(1, 13):
                assert score_commands([now, later], 0, truth)['reward'] > waiting


def test_ws_hull_and_structure():
    points = np.array([[.15, 1.5, .2], [.15, 1., .19], [6, 0, .1], [8.7, -1.5, 2],
                       [3, 0, .14], [8.71, 0, .3], [.3, .03, .27], [.3, .05, .27]])
    assert roi(points).tolist() == [True, False, True, True, False, False, False, True]


@pytest.mark.parametrize('sensor,angle', [('lidar1', .5), ('lidar2', -.7)])
def test_roi_matches_full_transform_without_point_cap(sensor, angle):
    T = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    T[:3, 3] = [.12, .6, .45]
    xyz = np.random.default_rng(13).uniform([0, -2, 0], [10, 2, 2], (4000, 3))
    raw = (xyz - T[:3, 3]) @ T[:3, :3]
    f = NS(xyz=raw, ring=np.zeros(len(raw)), timestamp=np.ones(len(raw)), t_emit=1.)
    points, idx = observe(f, T, sensor)
    assert len(idx) > 700
    np.testing.assert_array_equal(idx, np.flatnonzero(roi(xyz)))
    np.testing.assert_allclose(points[:, :3].numpy() * [9, 1, 1], xyz[idx], atol=1e-6)
    assert (points[:, 5] == (1 if sensor == 'lidar1' else -1)).all()


def test_no_gt_or_future_points_in_actor():
    cloud, idx = observe(frame(.2, .1), np.eye(4), 'lidar1')
    other, _ = observe(frame(.2, .1, 0), np.eye(4), 'lidar1')
    assert idx.tolist() == [0, 1] and cloud[0, 4] == 1
    assert torch.equal(cloud, other)
    net = Policy()
    first = net.step(cloud)[0]
    full, _, _ = net.sequences([[cloud, other * -1], [cloud.flip(0)]])
    torch.testing.assert_close(first, full[0])
    torch.testing.assert_close(first, full[-1])
    f = frame(.2, .1)
    f.xyz[:] = np.nan
    pts, idx = observe(f, np.eye(4), 'lidar1')
    logits, _, _, _ = net.step(pts)
    assert not len(idx) and torch.isfinite(logits).all()
    assert logits.exp().sum().item() == pytest.approx(1.)
    assert choose(torch.tensor([0.] + [-20.]*12)) == 0
    assert choose(torch.tensor([0.] + [-1.]*11 + [-.1])) == 12


def test_mixed_sweep_and_roi_miss():
    f = frame(1.2, 1.1)
    f.entity[:] = 6
    f.timestamp[0, 0] = .99
    idx = np.array([0, 1])
    s = perception_stats(f, idx, torch.tensor([.99, .9]), 1.)
    assert s['top'] and not s['moving_top'] and s['detected'] and s['tp'] == 1
    s = perception_stats(f, idx[:1], torch.tensor([.99]), 1.)
    assert s['raw'] == 1 and not s['kept'] and not s['detected']


def shoot(trainer, number, empty=False):
    scheduled = []
    e = NS(sensors={'lidar1': NS(T_bs=np.eye(4))},
           schedule_observation=lambda t, cb: scheduled.append((t, cb)),
           ground_truth=lambda t: {'ball_center': [8.5-10*(t-1.), 0., .3]})
    published = []
    seq = NS(phase='flight', on_prediction=lambda t,z: published.append((t,z)), rec=NS(id=number, t_launch=1., t_cross=1.4, gt_zone=3),
             e=e, geo=NS(goal_x=.5))
    for t, stamp, emit in [(1., .97, 1.), (1.1, 1.05, 1.12), (1.2, 1.17, 1.21),
                           (1.3, 1.27, 1.4), (1.4, 1.36, 1.41), (1.5, 1.46, 1.55)]:
        while scheduled and scheduled[0][0] <= t:
            e.t, cb = scheduled.pop(0)
            cb()
        e.t = t
        trainer.frame(seq, 'lidar1', frame(emit, stamp, 0 if empty else 6))
    return published



def test_onset_latched_until_crossing_including_repeats_and_empty_scans(tmp_path, monkeypatch):
    a = Trainer(tmp_path, True, net=Policy())
    def scripted(points, hidden, interval=.05):
        i = hidden or 0
        logits = torch.full((13,), -30.)
        logits[5] = 0.
        logits[0] = 20. if i != 1 else -20.
        return logits, None, torch.zeros(len(points)), i+1
    monkeypatch.setattr(a.net.onset, 'step', scripted)
    monkeypatch.setattr(a.net, 'step', scripted)
    sent = shoot(a, 0)
    assert sent == [(1.12, 5), (1.21, 5)]
    assert a.recent[0]['commands'] == [5, 5] and a.recent[0]['ms'] == 120
    assert a.recent[0]['outcome'] == 'wrong'
    assert shoot(a, 1, empty=True) == sent
    assert a.recent[-1]['outcome'] == 'early'
    assert a.recent[-1]['reward'] == -20
    a.close()


def test_motion_does_not_require_teacher_or_gt():
    from rl.p2 import predict_command
    p, _ = observe(frame(.2, .1), np.eye(4), 'lidar1')
    net = Policy()
    with torch.no_grad():
        net.commit.weight.zero_()
        net.commit.bias.fill_(-100.)
    assert predict_command(net, p, None, False)[0] == 0
    assert 1 <= predict_command(net, p, None, True)[0] <= 12


def test_resume_and_frozen_evaluation(tmp_path):
    net = Policy()
    with torch.no_grad():
        net.commit.bias.fill_(10.)
    learner = Trainer(tmp_path, net=net)
    initial = learner.net.zone.weight.detach().clone()
    with pytest.raises(RuntimeError, match='다른 창'):
        Trainer(tmp_path, net=Policy())
    for i in range(8):
        shoot(learner, i)
    assert learner.updates == 1 and learner.count == 8
    learner.close()
    assert not torch.equal(initial, learner.net.zone.weight)
    saved = learner.path.read_bytes()
    resumed = Trainer(tmp_path)
    assert resumed.total == 8 and resumed.updates == 1 and resumed.opt.state
    torch.testing.assert_close(learner.net.zone.weight, resumed.net.zone.weight)
    resumed.close()
    validation = Trainer(tmp_path, evaluate=True)
    shoot(validation, 0)
    validation.close()
    assert validation.total == 8 and learner.path.read_bytes() == saved
    state = torch.load(learner.path, weights_only=True)
    state['version'] = 2
    torch.save(state, learner.path)
    with pytest.raises(ValueError, match='구조'):
        Trainer(tmp_path)


def test_parallel_actor_cannot_save_or_update(tmp_path):
    learner = Trainer(tmp_path, net=Policy())
    actor = Trainer(tmp_path, net=Policy(), collect_only=True)
    for i in range(8):
        shoot(actor, i)
    assert len(actor.rollouts) == 8 and not actor.path.exists()
    assert not (tmp_path/'training.jsonl').exists()
    with pytest.raises(RuntimeError):
        actor.accept(*actor.rollouts[0])
    for row, episode in actor.rollouts:
        learner.count += 1
        learner.accept(row, episode)
    assert learner.total == 8 and learner.updates == 1
    assert len((tmp_path/'training.jsonl').read_text().splitlines()) == 8
    actor.close()
    learner.close()


def test_parallel_group_is_one_update_across_old_batch_boundary(tmp_path):
    learner = Trainer(tmp_path, net=Policy())
    learner.total = 11
    actor = Trainer(tmp_path, net=Policy(), collect_only=True)
    for i in range(16):
        shoot(actor, i)
    for row, episode in actor.rollouts:
        learner.count += 1
        learner.accept(row, episode, auto_save=False)
    assert learner.updates == 0
    learner.save()
    learner.close()
    actor.close()
    resumed = Trainer(tmp_path)
    assert resumed.total == 27 and resumed.updates == 1
    resumed.close()


def test_early_detector_and_teacher_are_independent(tmp_path):
    # A policy that never opens its gate still gets physics labels for every
    # moving scan, and cannot collect PPO credit for a pre-kick guess.
    from rl.p2 import optimize
    actor = Trainer(tmp_path, net=Policy(), collect_only=True)
    with torch.no_grad():
        actor.net.onset.commit.bias.fill_(-100.)
    assert not shoot(actor, 0)
    row, ep = actor.rollouts[0]
    assert row['outcome'] == 'missing'
    assert [r['target'] for r in ep] == [-1, 2, 2]
    assert [r['weight'] for r in ep] == [0., 20., 10.]
    assert [r['interval'] for r in ep] == pytest.approx([.05, .12, .09])
    old = actor.net.zone.weight.detach().clone()
    optimize(actor.net, actor.opt, [ep])
    assert not torch.equal(old, actor.net.zone.weight)
    assert actor.net.dynamics.weight.count_nonzero()
    actor.close()


def test_temporal_zone_policy_matches_live_with_irregular_arrivals(tmp_path):
    actor = Trainer(tmp_path, net=Policy(), collect_only=True)
    with torch.no_grad():
        actor.net.dynamics.weight.normal_(0., .1)
    clouds = [torch.randn(k, 13) for k in (3, 9, 5, 1, 8)]
    dt = torch.tensor([.05, .042, .057, .1, .052])
    logits, _, _ = actor.net.sequences([clouds, clouds[:2]], [dt, dt[:2]])
    hidden = None
    for i, (cloud, elapsed) in enumerate(zip(clouds, dt)):
        actual, _, _, hidden = actor.net.step(cloud, hidden, float(elapsed))
        torch.testing.assert_close(actual, logits[i])
    torch.testing.assert_close(logits[:2], logits[-2:])
    actor.close()


def test_penalize_departure_and_unnecessary_reversal_but_allow_recovery():
    loss = score_commands([4, 5, 4], 0, 5)
    assert loss['departures'] == loss['bad_reversals'] == 1
    assert loss['change_penalty'] == pytest.approx(3.36)
    repair = score_commands([5, 4, 5], 0, 5)
    assert repair['departures'] == 1 and repair['bad_reversals'] == 0
    assert repair['change_penalty'] == pytest.approx(2.36)
