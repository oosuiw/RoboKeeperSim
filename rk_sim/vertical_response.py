"""Experimental elevation-dependent firing probability for far, low launches."""
import numpy as np

from .ball_response import RADIUS, flight_threshold
from .kick_response import KickResponse


class VerticalResponse(KickResponse):
    # Effective coordinates for the firing likelihood, fitted on recorded
    # November trajectories. They do not represent measured mounting error.
    REST_RADII = 3.2
    RESPONSE_SHIFT_M = .19
    VERTICAL_GAIN = {1: 1.18, 2: .96}
    RANGE_CONTRACTION = {1: .06, 2: .10}
    far_launch = False

    def set_launch(self, pos, vel, t0, grounded):
        super().set_launch(pos, vel, t0, grounded)
        self.far_launch = bool(grounded and 8.0 <= pos[0] <= 8.75 and vel[0] < 0.)

    def support(self, v, u, ch, sid, ground, p, stamps):
        """Re-evaluate likelihood only. Leave true rays, ranges and occluders untouched."""
        if not self.far_launch or self.launch is None or ground.all():
            return p
        t0, speed = self.launch
        progress = np.clip((stamps-t0)*speed/(.5*self.REST_RADII*RADIUS), 0., 1.)
        d = np.linalg.norm(v, axis=1)
        # Keep the apparent elevation continuous as the next sweep approaches.
        # Cutting back to zero at 7.2 m causes a false downward centroid step.
        w = np.interp(d, [0., 7.98, 8.58, 8.70], [0., 1., 1., 0.])
        w *= np.interp(d, [1.2, 3.8], [0., 1.])
        w *= np.interp(v[:, 2], [.55, 1.50], [1., 0.])
        w *= progress**2 * (3. - 2.*progress)
        use = (~ground) & (w>0.)
        if not use.any():
            return p
        # The tangent coordinate is relative to the nominal elevation of each
        # real firing. The original support cut, slot, time and SDK angle stay fixed.
        r = v[use].copy()
        r[:, 2] += self.RESPONSE_SHIFT_M*w[use]
        residual = r[:, 2] - u[use, 2]*d[use]
        gain = (self.VERTICAL_GAIN[sid]-1.)*np.interp(d[use], [7., 7.8], [0., 1.])
        r[:, 2] += residual*gain*w[use]
        r *= (d[use]/np.linalg.norm(r, axis=1))[:, None]
        prob = p.copy()
        prob[use], _, _ = self._flight_fit(r, u[use], sid, d[use])
        return prob

    def adjust(self, v, u, ch, sid, ground, p, mu, stamps, entities, ranges):
        if not self.far_launch or self.launch is None or ground.all():
            return super().adjust(v, u, ch, sid, ground, p, mu, stamps, entities, ranges)
        prob = self.support(v, u, ch, sid, ground, p, stamps)
        prob, mean, noise = super().adjust(
            v, u, ch, sid, ground, prob, mu, stamps, entities, ranges,
            rest_radii=self.REST_RADII, curvature=(.52, .64))

        # The extra upper stripe also broadens X. Contract the conditional
        # residuals only, preserving the range centroid and static samples.
        d = np.linalg.norm(v, axis=1)
        keep = (~ground) & (prob >= flight_threshold(d)) & (ch >= 1) & (ch <= 4)
        if keep.sum() >= 3 and np.any(ch[keep] == 3):
            t0, speed = self.launch
            travel = np.clip((stamps[keep].min()-t0)*speed/RADIUS, 0., 1.)
            w = np.interp(d[keep].mean(), [7.72, 7.98, 8.55, 8.70], [0., 1., 1., 0.])
            w *= np.interp(v[keep, 2].mean(), [.19, .42], [1., 0.])
            if w > 0. and travel > 0.:
                mean = mean.copy()
                mean[keep] -= self.RANGE_CONTRACTION[sid]*w*travel*(mean[keep]-mean[keep].mean())
        return prob, mean, noise

    def apply_sweep(self, sensor, frame, sample):
        """Use one world position per simultaneous 8-ray Airy firing, with exact fallback."""
        from .scene import BALL

        p = sensor.p
        times = frame.timestamp.reshape(-1, 8)
        origins = p.origins.reshape(-1, 8, 3)
        if np.any(times != times[:, :1]) or np.any(origins != origins[:, :1]):
            return self.apply(sensor, frame, *sample(frame.timestamp.ravel()))

        centers, fixed = sample(times[:, 0])
        transform = sensor.T_bs
        v = (centers - transform[:3, 3]) @ transform[:3, :3] - origins[:, 0]
        u = p.dir.reshape(-1, 8, 3)
        d2 = np.einsum('ij,ij->i', v, v)
        along = np.einsum('ij,ikj->ik', v, u)
        within = (d2 <= 8.9**2) & (d2 >= np.where(fixed, 2.8**2, .65**2))
        active = sensor.valid.reshape(-1, 8) & (along > 0) & within[:, None]
        idx = np.flatnonzero(active & (d2[:, None] - along**2 < .29**2))
        old = np.flatnonzero((active | ~np.isfinite(d2[:, None])) & (frame.entity.reshape(-1, 8) == BALL))
        group = idx // 8
        self._write_returns(sensor, frame, idx, old, v[group], u.reshape(-1, 3)[idx],
                            d2[group], along.ravel()[idx], fixed[group])
