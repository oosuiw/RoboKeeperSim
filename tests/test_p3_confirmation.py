"""Causal cancellation, continuous commands, and disjoint scoring."""
import json
from types import SimpleNamespace

import pytest
torch = pytest.importorskip('torch')
import numpy as np

from rl.joint_onset import confirmed_return, CONFIRM_MARGIN, eligible_direction
from rl.live_p3 import shot_options, live_reward, Trial
from rl.zone_metrics import episode_rows
from tools.train_live_p3 import better, display_return
from tools.train_monitor import render
from test_ball_presence import deterministic


def test_cancel_overlap_then_emit_without_extra_scan(tmp_path):
    m = deterministic(tmp_path)
    m.confirm_margin = CONFIRM_MARGIN
    assert m._trigger(True, True, 8.)
    assert not m._trigger(True, True, -1.)
    assert not m.fired and not m.confirmed and m.rejected == 1
    assert m._trigger(True, True, 7.)
    assert not m._trigger(True, True, 8.)
    assert m.fired and m.confirmed
    for _ in range(3):
        m._trigger(False, True, -9.)
    assert m.confirmed
    m._trigger(True, True, -7.)
    assert m.confirmed
    m._trigger(True, True, -8.)
    assert not m.fired and m.revoked == 1
    assert m._trigger(True, True, .3)
    assert m._trigger(True, True, 2.)  # veto and re-arm on this scan
    assert not m._trigger(True, True, 6.) and m.confirmed
    m.reset()
    assert not (m.confirmed or m.fired or m.rejected or m.revoked)


def test_trial_counts_only_accepted_pair():
    observer = SimpleNamespace(confirm_margin=5., fired=True)
    policy = SimpleNamespace(reset=lambda: None, observer=observer, step_stamped=lambda x, t: x)
    trial = Trial(policy, first_command='p3')
    for cmd in (0, 0, 0, 6, 0, 0, 5):
        trial.decide(cmd, SimpleNamespace(t_header=1.), 1.)
        trial.times.append(1.)
    assert trial.detected == 2


def test_expected_pair_return_and_censor():
    def ret(scores, first, cut=False):
        return confirmed_return(torch.tensor(scores, dtype=torch.float), torch.ones(len(scores),dtype=torch.bool),
                                first, cut, 5.)
    assert ret([99, -99, 99, 99], 2) == 14
    assert ret([99, 99, 99, 99], 2) == -18
    assert ret([-99, 99, 99], 0) == 3
    assert ret([-99, -99], 0) == -18
    assert ret([99, -99], None, True) == 0
    assert ret([99, -99], 0, True) == 3
    x = torch.tensor([-.1, 6.], requires_grad=True)
    confirmed_return(x, torch.ones(2,dtype=torch.bool), 0, True, 5.).backward()
    assert (x.grad > 0).all()


def test_quiet_failure_and_delayed_long_wait_block_promotion():
    b = dict(direct_on=55, direct_late=1, miss=0, early=1, false_feints=1,
             first_exact=.56, within_one=.9, score=1., quiet_failures=0, long_wait_failures=0)
    assert better(dict(b, score=1.5), b, b)
    for k in ['quiet_failures', 'long_wait_failures', 'revoked']:
        assert not better(dict(b, score=1.5, **{k:1}), b, b)


def test_no_replay_across_gap_or_cumulative_early_fine():
    shot = dict(first=3, start=0, features=range(6), target=3, allow_silence=True)
    row, = episode_rows([shot], [[2,-1,-1,3,3,3]])
    row.update(motion_scan=2, detector_scan=0, revoked=1)
    assert row['status']=='early' and row['changes']==1 and row['correct']==3
    assert not eligible_direction(row)
    assert display_return(row,dict(reward=torch.tensor([-400.]))) == -18.


def test_balanced_coverage_and_corrective_utility():
    rng = np.random.default_rng(77)
    cases = [shot_options(rng, i, True) for i in range(240)]
    feints = [c for c in cases if c['feint_rate']]
    assert len(feints)==80
    assert len({(c['kicker_foot'],c['kicker_feint_foot'],c['feint_clearance']) for c in feints})==20
    assert {c['feint_count'] for c in feints}=={1,2,3}
    def score(a, prev, age):
        return float(live_reward(*map(torch.tensor, (a, 4, prev, age, -1))))
    assert score(4,-1,0) > score(5,-1,0) > score(7,-1,0) > score(10,-1,0)
    assert score(4,5,1) > score(4,5,2) > score(5,5,1)
    assert score(4,-1,0)+score(4,4,1) > score(5,-1,0)+score(4,5,1)


def test_graphs_exclude_cancelled_direction(tmp_path):
    def put(name, *rows):
        (tmp_path/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    put('config.json',dict(source='live_gpu_simulator', joint=True, batch=8, interval=512, patience=10))
    put('status.json',dict(status='training', shots=2))
    r=dict(zone=4, start=1, motion=0, commands=[4], feint=True)
    put('shots.jsonl',dict(r, shot=1, status='early', onset_reward=-18., reward=-18., use_direction=False),
        dict(r, shot=2, status='on', onset_reward=14., reward=31., use_direction=True))
    assert '감지 보상 -2.00' in render(tmp_path,120,30,metric='onset_reward')
    assert '방향 보상 +31.00' in render(tmp_path,120,30,metric='direction_reward')


def test_independent_confirmation_gradient_and_snapshot(tmp_path):
    from rl.ball_presence import BallObserver
    from rl.joint_onset import OnsetLearner
    m = deterministic(tmp_path)
    m.confirm_margin = 5.
    learner = OnsetLearner(m)
    h = torch.zeros(4, 48)
    h[0, 0] = h[1, 1] = h[2, 2] = h[3, 3] = 1.
    stats = learner.update([(h, torch.ones(4, dtype=torch.bool), 2, True)])
    assert stats['confirm_delta'] > 0 and stats['onset_delta'] > 0
    assert not torch.equal(m.confirm_read[:-1], m.motion.read.weight[1])
    ck = torch.load(tmp_path/'observer.pt', weights_only=True)
    ck.update(motion=m.motion.state_dict(), confirm_margin=5., confirm_read=m.confirm_read)
    torch.save(dict(onset_model=ck), tmp_path/'joint.pt')
    reloaded = BallObserver(tmp_path/'joint.pt')
    torch.testing.assert_close(reloaded.confirm_read, m.confirm_read)
    assert reloaded._trigger(True, True, 8.)
    assert not reloaded._trigger(True, True, -2., 8.)
    assert reloaded.confirmed
