import math

import pytest
import torch
from torch import nn

from rl.zone_qrsac import QRSAC, _quantile_loss


def transitions(n):
    return dict(obs=torch.randn(n, 33), next_obs=torch.randn(n, 33),
                reward=torch.linspace(-4., 7., n), done=torch.arange(n) % 2 == 0,
                action=torch.arange(n) % 12)


def test_quantile_mixture_and_asymmetry():
    # Predicted median 0, target mixture of -2 and +2 has mean 0 yet positive loss.
    target = torch.tensor([[[-2.], [2.]]])
    loss = _quantile_loss(torch.zeros(1, 1), target, torch.tensor([[.5, .5]]))
    assert loss.item() == pytest.approx(.75)
    pred = torch.zeros(1, 2, requires_grad=True)
    _quantile_loss(pred, target, torch.tensor([[0., 1.]])).backward()
    assert pred.grad[0, 1] == pytest.approx(3 * pred.grad[0, 0].item())


def test_soft_backup_keeps_whole_distribution_and_masks_terminal():
    actor = nn.Linear(33, 12)
    learner = QRSAC(actor, atoms=2, alpha=.2, gamma=.5)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        for target, atoms in zip(learner.targets, [[0., 4.], [1., 2.]]):
            target.head[-1].weight.zero_()
            target.head[-1].bias.copy_(torch.tensor(atoms))
    batch = transitions(2)
    y, p = learner._backup(batch)
    assert not y.requires_grad and not p.requires_grad
    assert torch.equal(y[0], batch['reward'][0].expand(12, 2))
    kl = -(learner.prior(batch['next_obs'])[1].log_softmax(-1) + math.log(12))
    expected = 7. + .5 * (torch.tensor([1., 2.]) + .2 * math.log(12) - kl[:, None])
    assert torch.allclose(y[1], expected)


def test_update_replay_wrap_and_fixed_prior():
    torch.manual_seed(21)
    actor = nn.Linear(33, 12)
    learner = QRSAC(actor, capacity=12, atoms=4, updates=2, batch_size=8)
    original = actor.weight.detach().clone()
    slow = next(learner.targets.parameters()).detach().clone()
    batch = transitions(8)
    stats = learner.update(batch)
    assert all(math.isfinite(v) for v in stats.values())
    assert torch.equal(learner.prior.weight, original)
    assert not torch.equal(actor.weight, original)
    assert not torch.equal(next(learner.targets.parameters()), slow)
    assert all(p.grad is None for p in learner.targets.parameters())
    batch['obs'].fill_(42.)
    assert not torch.eq(learner.replay['obs'][:8], 42.).any()
    assert learner.update(batch)['replay_size'] == 12
    assert learner.position == 4
    assert torch.eq(learner.replay['obs'][:4], 42.).all()
    assert torch.eq(learner.replay['obs'][8:], 42.).all()
    batch['action'][0] = 12
    with pytest.raises(ValueError):
        learner.update(batch)
