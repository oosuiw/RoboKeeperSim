"""Per-command zone rewards shared by the discrete PPO and QR-SAC trials."""

import torch


def zone_reward(action, target, previous, age):
    """Score emitted commands using the physical crossing zone, offline only.

    Integer tensors use zones 0..11 and previous=-1 for a first command.
    age counts scans since the first moving return, independent of when
    commands started. Negative ages include the entire no-kick episode.
    """
    # Columns are absolute errors 0, 1, 2, 3+. Only the first two scans
    # earn positive partial credit. Missing a scan cannot reset this clock.
    scores = action.new_tensor([[10., 7., 3., -5.],
                                [8., 4., 1., -5.],
                                [6., 0., -3., -5.]], dtype=torch.float32)
    error = (action - target).abs()
    base = scores[age.clamp(0, 2), error.clamp(max=3)]

    # Progress telescopes on a round trip, while both changes pay travel.
    # A direct correction earns 0.05 per zone after travel, at most 0.55.
    # Staying correct earns more than even the longest correction.
    old_error = (previous - target).abs()
    travel = (action - previous).abs()
    change = .20 * (old_error - error) - .15 * travel
    change = change + .75 * ((old_error == 0) & (error == 0))
    change = change - .80 * ((old_error == 0) & (error != 0))
    # Premature guesses never receive credit for holding a future answer.
    reward = base + torch.where((previous >= 0) & (age > 0), change, 0.)
    return torch.where(age < 0, -10., reward)


def correction_reward(action, target, previous, age):
    """Opt-in ordinal reward for early guesses and prompt corrections.

    The conventions match zone_reward. Only the training scorer sees target
    and age. In particular, a late first command cannot claim age-zero credit.
    """
    # Keep a distance gradient through all 12 zones, including gross errors.
    # Columns: exact, one away, two away, three away, slope beyond three.
    table = action.new_tensor([[12., 8., 4., 0., -1.1],
                               [8., 4., 1., -2., -.8],
                               [6., 0., -2., -3., -.7]], dtype=torch.float32)
    tick = age.clamp(0, 2)
    error = (action - target).abs()
    base = table[tick, error.clamp(max=3)] + table[tick, 4] * (error - 3).clamp_min(0)

    # A potential difference sums to zero around a cycle. A correction earns
    # up to 2 points and pays no travel cost, even when crossing the target.
    old = (previous - target).abs()
    progress = .15 * (old - error) + .35 * (error == 0) - .35 * (old == 0)
    jump = (action - previous).abs()
    # A sideways or worsening change costs more than two wrong holds.
    change = progress - torch.where(error >= old, .80 + .03 * jump, 0.)
    hold = torch.where(error == 0, 2.25, -.35)
    adjustment = torch.where(jump == 0, hold, change)
    reward = base + torch.where((previous >= 0) & (age > 0), adjustment, 0.)
    return torch.where(age < 0, -12., reward)


def responsive_reward(action, target, previous, age):
    """Distance-aware ablation with little advantage to repeating a command.

    Correcting an error and staying right receive equal credit on that scan.
    This prevents the previous action from dominating the new observation.
    A wrong hold costs less than a switch that fails to reduce the error.
    """
    error = (action - target).abs()
    old = (previous - target).abs()
    table = action.new_tensor([[12., 9., 5., 1., -1.5],
                               [10., 3., 0., -3., -1.],
                               [7., 0., -2., -3., -.8]], dtype=torch.float32)
    tick = age.clamp(0, 2)
    value = table[tick, error.clamp(max=3)] + table[tick, 4]*(error-3).clamp_min(0)
    failed = torch.where(previous == action, -.55, -.85 - .08*(previous-action).abs())
    adjustment = torch.where(error == 0, .5, torch.where(error < old, .2, failed))
    return torch.where(age < 0, -12., value + torch.where((age > 0) & (previous >= 0), adjustment, 0.))


def p3_reward(action, target, previous, age, older):
    """Zero-based actions, age from physical P3. Only emitted commands count."""
    table = action.new_tensor([[15., 7., -2., -8.],
                               [10., -2., -5., -8.],
                               [6., -2., -5., -8.]], dtype=torch.float32)
    error = (action - target).abs()
    base = table[age.clamp(0, 2), error.clamp(max=3)]
    old = (previous - target).abs()
    jump = (action - previous).abs()
    adjustment = torch.where((old > 0) & (error == 0), 5., 0.)
    adjustment -= 8. * ((old == 0) & (error != 0))
    adjustment -= jump.float() * ((old > 0) & (error >= old))
    adjustment -= 4. * ((older == action) & (previous != action))
    return torch.where(age < 0, -12., base + torch.where((age > 0) & (previous >= 0), adjustment, 0.))
