import copy
import math

import pytest
import torch
from torch import nn

from rl.zone_assisted import AssistedQRSAC
from rl.zone_qrsac import QRSAC
from rl.zone_control import ZoneActor
from rl.ball_direction import BallDirection
from rl.zone_reward import correction_reward


def transitions(width=33):
    age = torch.tensor([-1, 0, 1, 2])
    target = torch.tensor([-1, 8, 8, 8])
    previous = torch.tensor([-1, 2, 2, 2])
    action = torch.tensor([2, 2, 2, 8])
    utilities = correction_reward(torch.arange(12)[None], target[:, None],
                                  previous[:, None], age[:, None])
    return dict(obs=torch.randn(4, width), next_obs=torch.randn(4, width),
                done=torch.arange(4) == 3, age=age, target=target,
                action=action, utilities=utilities, reward=utilities[torch.arange(4), action])


def test_all_action_loss_uses_ordinal_utility_and_early_weights_without_labels():
    actor = nn.Linear(38, 12)
    nn.init.zeros_(actor.bias)
    nn.init.zeros_(actor.weight)
    learner = AssistedQRSAC(actor, first_weight=6, second_weight=3, kl_weight=0.)
    batch = transitions(38)
    del batch['target']
    examples = learner._supervision(batch)
    obs, prior, utility, target, weight = examples
    assert obs.shape == (3, 38) and target is None
    torch.testing.assert_close(weight, torch.tensor([.6, .3, .1]))
    torch.testing.assert_close(utility.sum(-1), torch.zeros(3), atol=1e-6, rtol=0.)
    learner._aux_loss(*examples).backward()
    # Action 8 is optimal at every live step, 7 is closer than 1.
    assert actor.bias.grad.argmin() == 8
    assert actor.bias.grad[8] < actor.bias.grad[7] < actor.bias.grad[1]


def test_opt_in_does_not_relabel_replay_or_modify_critics():
    torch.manual_seed(40)
    actor = ZoneActor(BallDirection())
    baseline = copy.deepcopy(actor)
    cfg = dict(atoms=3, updates=1, batch_size=4, capacity=8)
    torch.manual_seed(19)
    old = QRSAC(baseline, **cfg)
    torch.manual_seed(19)
    new = AssistedQRSAC(actor, **cfg)
    batch = transitions()
    torch.manual_seed(12)
    old.update(batch)
    torch.manual_seed(12)
    stats = new.update(batch)
    assert stats['aux_steps'] == 3 and all(math.isfinite(x) for x in stats.values())
    assert set(new.replay) == {'obs', 'next_obs', 'done', 'action', 'reward'}
    for key in new.replay:
        torch.testing.assert_close(old.replay[key][:4], new.replay[key][:4])
    for a, b in zip(old.critics.parameters(), new.critics.parameters()):
        torch.testing.assert_close(a, b)
    assert not torch.equal(actor.residual[-1].bias, baseline.residual[-1].bias)
    assert all(torch.equal(a, b) for a, b in zip(actor.prior.parameters(), baseline.prior.parameters()))


def test_premature_labels_are_excluded_and_invalid_data_never_enter_replay():
    learner = AssistedQRSAC(nn.Linear(33, 12), updates=1, atoms=2, batch_size=4)
    batch = transitions()
    batch['target'][1] = 12
    with pytest.raises(ValueError, match='physical target'):
        learner.update(batch)
    assert learner.size == 0
    batch['age'].fill_(-1)
    batch['target'].fill_(-1)
    assert learner.update(batch)['aux_steps'] == 0
    learner.aux_steps = 0
    del batch['target'], batch['age'], batch['utilities']
    assert 'aux_steps' not in learner.update(batch)


def test_rollout_utilities_agree_with_factual_rewards_for_each_live_action():
    from rl.zone_control import rollout

    actor = ZoneActor(BallDirection())
    shots = [dict(features=torch.randn(6, 21), start=start, first=first, target=target)
             for start, first, target in [(1, 3, 8), (2, 2, 4), (4, 2, 11), (3, 6, -1)]]
    plain, _, _ = rollout(actor, shots, reward_mode='correction')
    batch, _, _ = rollout(actor, shots, reward_mode='correction', auxiliary=True)
    for key in plain:
        torch.testing.assert_close(plain[key], batch[key])
    torch.testing.assert_close(batch['utilities'].gather(1, batch['action'][:, None])[:, 0],
                               batch['reward'])
    assert (batch['target'][batch['age'] < 0] == -1).all()
    agent = AssistedQRSAC(actor, updates=1, atoms=2, batch_size=4)
    assert agent.update(batch)['aux_steps'] == 3
