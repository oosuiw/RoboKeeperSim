"""Controlled action expansion for prerecorded, motor-independent ROI streams."""
import torch


@torch.no_grad()
def expand_early(batch):
    """Enumerate each possible command once for the first two moving scans.

    The observation sequence in this environment is exogenous. Replacing the
    current action therefore changes the reward and the previous-command block
    of the next observation. No other part of the next observation is reused
    as a label or exposed to the actor before that observation arrives.

    This expansion is invalid for closed-loop simulation with moving geometry.
    """
    age = batch['age']
    early = ((age == 0) | (age == 1)).nonzero().flatten()
    keys = ('obs', 'action', 'reward', 'next_obs', 'done')
    if not len(early):
        return {k: batch[k] for k in keys}
    if batch['utilities'].shape != (len(age), 12):
        raise ValueError('All 12 immediate action rewards are required')
    # Keep each observed transition once. Add only the other 11 options.
    action = torch.arange(12, device=age.device)
    alternative = action[None, :] != batch['action'][early, None]
    rows = early.repeat_interleave(11)
    choices = action.expand_as(alternative)[alternative]
    successor = batch['next_obs'][rows].clone()
    successor[:, -12:] = torch.nn.functional.one_hot(choices, 12).to(successor)
    successor[batch['done'][rows]] = 0.
    extra = dict(obs=batch['obs'][rows], done=batch['done'][rows],
                 reward=batch['utilities'][rows, choices], action=choices,
                 next_obs=successor)
    return {k: torch.cat((batch[k], extra[k])) for k in keys}
