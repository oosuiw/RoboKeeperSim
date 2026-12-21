from types import SimpleNamespace

import pytest
torch = pytest.importorskip('torch')

from rl.joint_onset import OnsetLearner, eligible_direction, expected_return, onset_reward
from tools.train_live_p3 import better
from tools.watch_p3 import adapt


def test_feint_without_motion_in_prefix_teaches_wait_only():
    logits = torch.tensor([-1., 3.], requires_grad=True)
    r = expected_return(logits, torch.tensor([False, True]), None, truncated=True)
    r.backward()
    assert logits.grad[0] == 0 and logits.grad[1] < 0
    assert expected_return(torch.tensor([-200.]), torch.tensor([True]), None, truncated=True) == 0
    assert expected_return(torch.tensor([-200.]), torch.tensor([True]), 0, truncated=True) == 3


@pytest.mark.parametrize('detected,reward,include', [(1,-18,False),(10,14,True),
                        (11,3,True),(12,-6,True),(None,-18,False)])
def test_direction_excludes_early_and_silent_traces(detected, reward, include):
    r = dict(motion_scan=10, detector_scan=detected, target=4, size=19,
             start=19 if detected is None else detected+1)
    assert onset_reward(r) == reward
    assert eligible_direction(r) is include


def test_readout_changes_without_changing_presence():
    head = torch.nn.Linear(48, 2).requires_grad_(False)
    original = head.weight.clone()
    agent = OnsetLearner(SimpleNamespace(motion=SimpleNamespace(read=head), thresholds=(0.,0.,2.)))
    result = agent.update([(torch.ones(3,48),torch.ones(3,dtype=torch.bool),1,False)])
    assert result['onset_delta'] > 0
    assert torch.equal(original[0],head.weight[0]) and not torch.equal(original[1],head.weight[1])


def test_no_selection_for_slower_direct_reaction():
    base = dict(direct_on=100,direct_late=4,miss=0,early=12,false_feints=11,
                first_exact=.57,within_one=.90,score=2.)
    improved = dict(base, early=4,false_feints=3,score=2.1)
    assert better(improved,base,base)
    assert not better(dict(improved,direct_late=5,direct_on=99),base,base)


def test_dashboard_separates_early_trigger_from_direction_reward():
    config = dict(joint=True, batch=8, interval=512, patience=10)
    rows = [dict(shot=1,feint=True,status='early',motion=4,start=3,zone=7,commands=[3,7,7,7],
                 reward=-60, onset_reward=-18, use_direction=False),
            dict(shot=2,feint=False,status='on',motion=1,start=2,zone=7,commands=[7,7],
                 reward=25, onset_reward=14, use_direction=True)]
    stats, *_ = adapt(config, dict(shots=2,direction_shots=1), rows, [], {})
    assert stats['direction_mean']==25 and stats['gate_mean']==-2
