import math

import pytest

torch = pytest.importorskip('torch')
from rl.zone_ppo import PPO, _gae, _policy_loss


def test_gae_no_credit_or_bootstrap_across_shots():
    reward = torch.tensor([1., 2., 20.])
    done = torch.tensor([False, True, True])
    value = torch.tensor([.5, .25, 1.])
    following = torch.tensor([.25, 1., 999.])
    advantage, target = _gae(reward, done, value, following, gamma=.5, lam=.8)
    torch.testing.assert_close(advantage, torch.tensor([1.325, 1.75, 19.]))
    torch.testing.assert_close(target, torch.tensor([1.825, 2., 20.]))


def test_clipping_limits_only_improvements_in_each_sign():
    ratio = torch.tensor([2., .4, .4, 2.], requires_grad=True)
    loss = _policy_loss(ratio, torch.tensor([1., -1., 1., -1.]), .2)
    loss.backward()
    torch.testing.assert_close(ratio.grad, torch.tensor([0., 0., -.25, .25]))


def test_warm_actor_learns_rewarded_action_with_frozen_features():
    torch.manual_seed(42)
    encoder = torch.nn.Linear(33, 8).requires_grad_(False)
    actor = torch.nn.Sequential(encoder, torch.nn.Linear(8, 12))
    x = torch.ones(240, 33)
    before = actor(x)[0].softmax(0).detach()
    frozen = encoder.weight.clone()
    ppo = PPO(actor)
    assert torch.equal(actor(x)[0].softmax(0), before)
    a = torch.distributions.Categorical(probs=before).sample((len(x),))
    batch = dict(obs=x, action=a, next_obs=x, reward=torch.where(a == 3, 10., -5.),
                 done=torch.ones(len(x), dtype=torch.bool))
    stats = ppo.update(batch)
    assert 1 <= stats['steps'] <= 6 and all(math.isfinite(v) for v in stats.values())
    assert actor(x)[0].softmax(0)[3] > before[3]
    assert torch.equal(encoder.weight, frozen)
    batch['done'][-1] = False
    with pytest.raises(ValueError, match='complete'):
        ppo.update(batch)
