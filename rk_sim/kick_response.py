"""Opt-in far, low Airy return model. Calibration contains only per-ring statistics."""
from functools import partial
from pathlib import Path

import numpy as np
from .ball_response import BallResponse, flight_threshold, RADIUS

PROFILES = Path(__file__).resolve().parents[1] / "config/airy_kick_profiles.npz"


def profile(v, u, ch, sid, ground, p, mu, bank, rng, refine=False, *, balance=False, curvature=0.42):
    """Sample correlated row shapes. Inputs must be in firing order, one sensor scan."""
    d = np.linalg.norm(v, axis=1)
    keep = np.flatnonzero((~ground) & (p >= flight_threshold(d)))
    if len(keep) < 3 or len(keep) > 20:
        return mu
    depth = np.median(d[keep])
    height = np.median(v[keep, 2])
    weight = np.interp(depth, [7.60, 7.94, 8.45, 8.7], [0, 1, 1, 0]) * np.interp(
        height, [0.46, 0.62], [1, 0]
    )
    if weight <= 0 or not np.all(np.isin(ch[keep], [1, 2, 3, 4])):
        return mu
    rows = [keep[ch[keep] == k] for k in range(1, 5)]
    n = np.array([len(t) for t in rows])
    if not n[1:3].sum() or n.max() > 7:
        return mu
    if any(len(t) > 1 and (np.linalg.norm(np.diff(u[t], axis=0), axis=1) > 0.009).any() for t in rows):
        return mu
    # Four coefficients per row, plus support count. Keep the cross-channel
    # covariance of the offsets and signed slopes within the same draw.
    pool = bank[sid]
    count = pool[:, :, 0]
    cost = (
        abs(count - n).sum(1)
        + 2.5 * ((count > 0) != (n > 0)).sum(1)
        + 0.6 * abs(count.sum(1) - len(keep))
    )
    odds = np.exp(-(cost - cost.min()) / 1.85)
    src = pool[rng.choice(len(pool), p=odds / odds.sum())]
    draw = mu.copy()
    for k, t in enumerate(rows):
        size = len(t)
        if not size:
            continue
        nn, offset, span, left, right = src[k]
        if not nn:
            continue
        # Map the signed inner trend and the two terminal residuals to the
        # actual support; do not add a second copy of the baseline gradient.
        if size == 1:
            q = np.zeros(1)
        elif nn <= 1:
            q = mu[t] - mu[t].mean()
        elif size == 2:
            q = np.array([-0.5, 0.5]) * span
        else:
            inner = span + left - right
            q = np.zeros(size)
            if size > 3:
                q[1:-1] = np.linspace(-0.5, 0.5, size - 2) * inner
            if nn == 2:
                q = np.linspace(-0.5, 0.5, size) * span
            else:
                q[0], q[-1] = q[1] + left, q[-2] + right
        if refine and size >= 3:
            # Keep signed end-to-end tilt but limit high-frequency curvature.
            chord = np.linspace(q[0], q[-1], size)
            q = chord + (curvature if balance else 0.48) * (q - chord)
        if refine:
            offset *= 0.93 if sid == 1 else 1.16
            q *= 0.88 if sid == 1 else 1.04
        if balance and size >= 3 and nn > 1:
            # A symmetric chord exaggerates negative leading steps for steep rows.
            # Redistribute part of that slope toward the trailing side.
            q *= 1.08
            lead = min(q[0] - q[1], 0.0)
            q[0] += min(-0.24 * lead, 0.025) + 0.002
            q[-1] += min(-0.20 * lead, 0.015) + 0.002
        draw[t] = mu[keep].mean() + offset + q - q.mean()
    diff = draw[keep] - mu[keep]
    diff -= diff.mean()
    diff *= min(1.0, 0.15 / max(1e-9, np.max(abs(diff))))
    out = mu.copy()
    out[keep] += weight * rng.uniform(0.88, 1.10) * diff
    return out


def refined(v, u, ch, sid, ground, p, mu, bank, rng, *, balance=False, curvature=0.42):
    # Only the horizontal ends of long rows of sensor 1 may be removed.
    # Never create an unobserved slot, split a row, or erase an entire channel.
    use = np.flatnonzero((~ground) & (p >= flight_threshold(np.linalg.norm(v, axis=1))))
    if len(use) < 3 or len(use) > 20:
        return p, mu
    depth = np.median(np.linalg.norm(v[use], axis=1))
    h = np.median(v[use, 2])
    weight = np.interp(depth, [7.72, 8.0, 8.45, 8.7], [0, 1, 1, 0]) * np.interp(h, [0.46, 0.62], [1, 0])
    if weight <= 0 or not np.all(np.isin(ch[use], [1, 2, 3, 4])):
        return p, mu
    prob = p.copy()
    if sid == 1:
        # Couple support across rows of the same scan. Consume the same number
        # of RNG draws as the preceding candidate for paired comparisons.
        shared = None
        for k in (2, 3):
            idx = use[ch[use] == k]
            if len(idx) < 3 or np.any(np.linalg.norm(np.diff(u[idx], axis=0), axis=1) > 0.009):
                continue
            chance = 0 if len(idx) < 4 else (0.58 if len(idx) == 4 else 0.83)
            draw = rng.random()
            if balance:
                if shared is None:
                    shared = draw
                draw = shared
                chance = 0.62 if len(idx) >= 4 else 0.0
            if draw >= chance * weight:
                continue
            first = prob[idx[0]] < prob[idx[-1]]
            prob[idx[0] if first else idx[-1]] = 0.0
    return prob, profile(v, u, ch, sid, ground, prob, mu, bank, rng, refine=True, balance=balance, curvature=curvature)


def smooth(noise, ids, p, d, *, amount, airborne):
    """Share the scan's existing range error along a ring without shifting its mean."""
    out = noise.copy()
    keep = airborne & (p >= flight_threshold(d))
    for ch in (2, 3):
        j = np.flatnonzero(keep & (ids % 96 == ch))
        if len(j) >= 3 and np.all(np.diff(ids[j]) == 96):
            out[j] += amount * (noise[j].mean() - noise[j])
    return out


def candidate(v, u, ch, sid, ground, p, mu, bank, rng, *, amount=0.28, fringe=0.065, curvature=0.42):
    d = np.linalg.norm(v, axis=1)
    active = (~ground) & (p >= flight_threshold(d))
    idx = np.flatnonzero(active)
    if len(idx) < 3 or len(idx) > 20 or not np.all(np.isin(ch[idx], [1, 2, 3, 4])):
        return p, mu
    weight = np.interp(np.median(d[idx]), [7.72, 8.0, 8.45, 8.7], [0, 1, 1, 0]) * np.interp(
        np.median(v[idx, 2]), [0.46, 0.62], [1, 0]
    )
    if not weight:
        return p, mu
    prob = p.copy()
    if sid == 2 and fringe:
        # A coherent uncertainty for both low rings. Never synthesize an angle:
        # only reconsider an adjacent firing that already exists in the scan.
        threshold = (
            0.4 + np.random.Generator(rng.bit_generator.jumped()).uniform(-fringe, fringe) * weight
        )
        for k in (2, 3):
            j = idx[ch[idx] == k]
            if len(j) < 2 or np.any(np.linalg.norm(np.diff(u[j], axis=0), axis=1) > 0.009):
                continue
            if threshold > 0.4 and len(j) >= 3 and (prob[~ground] >= 0.4).sum() > 3:
                h = j[0] if p[j[0]] < p[j[-1]] else j[-1]
                if p[h] < threshold:
                    prob[h] = 0.0
            elif threshold < 0.4 and len(j) < 5:
                near = (~ground) & (ch == k) & (p >= threshold) & (p < 0.4)
                near &= np.linalg.norm(np.cross(v, u), axis=1) < 0.15
                near &= (
                    np.minimum(np.linalg.norm(u - u[j[0]], axis=1), np.linalg.norm(u - u[j[-1]], axis=1))
                    < 0.009
                )
                if near.any():
                    h = np.flatnonzero(near)[np.argmax(p[near])]
                    prob[h] = 0.4
    prob, m = refined(v, u, ch, sid, ground, prob, mu, bank, rng, balance=True, curvature=curvature)
    return prob, m, partial(smooth, amount=weight * amount, airborne=~ground)


class KickResponse(BallResponse):
    def __init__(self, seed):
        super().__init__(seed)
        self.shape_rng = {s: np.random.default_rng([seed, s, 7613]) for s in (1, 2)}
        with np.load(PROFILES, allow_pickle=False) as z:
            self.bank = {s: z[str(s)] for s in (1, 2)}
        self.launch = None

    def set_launch(self, pos, vel, t0, grounded):
        self.launch = (t0, float(np.linalg.norm(vel))) if grounded else None

    def adjust(self, v, u, ch, sid, ground, p, mu, stamps, entities, ranges,
               *, rest_radii=4., curvature=(.72, .90)):
        from .scene import KICKER

        if ground.all():
            return p, mu, None
        # Blend the measured static support before selecting the profile.
        # Otherwise the flight threshold switches from rings 1/2 to 0/1 in
        # one firing, bypassing the calibrated rows. The support fades over
        # rest_radii of travel, the range profile over one radius.
        blend = None
        if self.launch is not None:
            t0, speed = self.launch
            travel = (stamps - t0) * speed / RADIUS
            d = np.linalg.norm(v, axis=1)
            j = (~ground) & (stamps >= t0) & (travel < rest_radii) & (d > 7.72) & (d < 8.7)
            if j.any():
                rest_p, rest_mu = self.predict(v[j], u[j], ch[j], sid, np.ones(j.sum(), bool))
                ramp = np.interp(d[j], [7.72, 8., 8.55, 8.7], [0., 1., 1., 0.])
                a = travel[j] / rest_radii
                weight = ramp * (1. - a*a*(3. - 2.*a))
                p = p.copy()
                p[j] += weight * (rest_p - p[j])
                b = np.minimum(travel[j], 1.)
                blend = (j, rest_p, rest_mu, ramp * (1. - b*b*(3. - 2.*b)))
        out = candidate(v, u, ch, sid, ground, p, mu, self.bank, self.shape_rng[sid],
                        curvature=curvature[sid-1])
        prob, mean = out[:2]
        smooth_noise = out[2] if len(out) > 2 else None
        if blend is not None:
            j, rest_p, rest_mu, weight = blend
            mean = mean.copy()
            mean[j] += np.where(rest_p > .01, weight * (rest_mu - mean[j]), 0.)
        # A sampled depth residual must not pull the ball through a nearer
        # kicking limb. Keep the original ray hit in front of the sphere.
        leg = (~ground) & (entities == KICKER)
        if leg.any():
            along = np.sum(v[leg] * u[leg], axis=1)
            lateral2 = np.sum(np.cross(v[leg], u[leg]) ** 2, axis=1)
            front = along - np.sqrt(np.maximum(0., RADIUS**2 - lateral2))
            prob = prob.copy()
            prob[leg] = np.where(ranges[leg] <= front, 0., prob[leg])
        return prob, mean, smooth_noise
