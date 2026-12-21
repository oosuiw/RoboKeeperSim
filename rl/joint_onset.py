"""The wait/start policy for joint simulator training, independent of zone rewards."""
import torch


def expected_return(logits, eligible, first, *, truncated=False):
    """Integrate over first-stop times before the motor can affect the next scan.

    For an early trigger we only have a prefix. Waiting through that prefix is
    neutral, not a missed kick. Once the first two moving scans are available,
    all later responses have the same late utility on a truncated trace.
    """
    t = torch.arange(len(logits), device=logits.device)
    if first is None:
        reward = torch.full_like(logits, -18.)
        timeout = 0.
    else:
        reward = torch.where(t < first, -18., torch.where(t == first, 14.,
                             torch.where(t == first + 1, 3., -6.)))
        timeout = (-6. if len(logits) > first+1 else 3.) if truncated else -18.
    prob = torch.sigmoid(logits / 1.8) * eligible
    waiting = torch.cat((prob.new_ones(1), (1 - prob).cumprod(0)))
    return (waiting[:-1] * prob * reward).sum() + timeout * waiting[-1]


# A second scan of a moving ball scores well above a one-scan foot overlap.
# This margin is relative to the learned start score, not a distance in metres.
CONFIRM_MARGIN = 5.


def confirmed_return(logits, eligible, first, truncated, margin, confirmation=None):
    """First accepted P2/P3 pair. A veto leaves the current scan free to re-arm.

    Each scan has independent proposal and confirmation draws conditional on
    the observed prefix. Track the surviving pending mass, including retries.
    """
    propose = torch.sigmoid(logits / 1.15) * eligible
    confirmation = logits if confirmation is None else confirmation
    confirm = torch.sigmoid((confirmation - margin) / 1.15) * eligible
    # Among surviving paths, the previous proposal is independent of the
    # previous confirmation draw. The first possible emission is scan 1.
    hazard = propose[:-1] * confirm[1:]
    waiting = torch.cat((hazard.new_ones(1), (1 - hazard).cumprod(0)))
    if first is None or first + 1 >= len(logits):
        reward = torch.full_like(hazard, -18.)
        timeout = 0.
    else:
        age = torch.arange(len(hazard), device=logits.device) - first
        reward = torch.where(age < 0, -18., torch.where(age == 0, 14.,
                             torch.where(age == 1, 3., -6.)))
        timeout = (3. if first + 2 == len(logits) else -6.) if truncated else -18.
    return (waiting[:-1] * hazard * reward).sum() + timeout * waiting[-1]


def onset_reward(row):
    first, detected = row['motion_scan'], row['detector_scan']
    if row.get('revoked'):
        return -18.
    if detected is None:
        return 0. if first == row['size'] else -18.
    delay = detected - first
    return -18. if delay < 0 else 14. if delay == 0 else 3. if delay == 1 else -6.


def eligible_direction(row):
    """Never pass a trajectory affected by a premature command to the critics."""
    return (not row.get('revoked') and row['target'] >= 0 and row['detector_scan'] is not None and
            row['detector_scan'] >= row['motion_scan'] and row['start'] < row['size'])


class OnsetLearner:
    """Freeze point recognition and the GRU. Update only the motion readout."""
    def __init__(self, observer):
        self.observer = observer
        head = observer.motion.read
        self.base = torch.cat((head.weight[1], head.bias[1:])).detach().clone()
        self.params = self.base.clone().requires_grad_()
        params = [self.params]
        self.confirm = None
        if getattr(observer, 'confirm_margin', None) is not None:
            # Preserve P2 sensitivity while learning to veto foot overlap at P3.
            if getattr(observer, 'confirm_read', None) is None:
                observer.confirm_read = self.base.clone()
            self.confirm_base = observer.confirm_read.detach().clone()
            self.confirm = self.confirm_base.clone().requires_grad_()
            params.append(self.confirm)
        self.opt = torch.optim.Adam(params, lr=.001)

    def update(self, traces):
        values = []
        for hidden, eligible, first, truncated in traces:
            logits = hidden @ self.params[:-1] + self.params[-1] - self.observer.thresholds[2]
            margin = getattr(self.observer, 'confirm_margin', None)
            if margin is None:
                values.append(expected_return(logits, eligible, first, truncated=truncated))
            else:
                confirm = hidden @ self.confirm[:-1] + self.confirm[-1] - self.observer.thresholds[2]
                values.append(confirmed_return(logits, eligible, first, truncated, margin, confirm))
        value = torch.stack(values).mean()
        loss = -value + .8 * (self.params-self.base).square().sum()
        if self.confirm is not None:
            loss = loss + .8 * (self.confirm-self.confirm_base).square().sum()
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.opt.param_groups[0]['params'], 3., error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            head = self.observer.motion.read
            head.weight[1].copy_(self.params[:-1])
            head.bias[1].copy_(self.params[-1])
            if self.confirm is not None:
                self.observer.confirm_read.copy_(self.confirm)
        return dict(onset_expected=float(value.detach()), onset_delta=float(
            (self.params.detach()-self.base).norm()), onset_batch=len(traces),
            confirm_delta=None if self.confirm is None else float(
                (self.confirm.detach()-self.confirm_base).norm()))
