"""Optional empirical Airy response for the 69 cm ball. No observed points at runtime."""
from pathlib import Path
import numpy as np
from scipy.special import expit
from .airy_geometry import sdk_points
from .ball import DEFAULT_BALL_RADIUS as RADIUS

PARAMS = Path(__file__).resolve().parents[1] / 'config/airy_ball_response.npz'


def flight_threshold(distance):
    # Near/middle/far calibration on 22 whole scans, with smooth transitions.
    return np.interp(distance, [2.75, 3.25, 5.25, 5.75], [.4, .3, .3, .4])


def flight_design(v, u, sid):
    """Signed offsets from the ball in the local horizontal/vertical tangent plane."""
    d = np.linalg.norm(v, axis=1)
    axis = v / d[:, None]
    h = np.column_stack((-axis[:, 1], axis[:, 0], np.zeros(len(v))))
    h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    x = np.sum(u*h, axis=1) * d / RADIUS
    y = np.sum(u*np.cross(axis, h), axis=1) * d / RADIUS
    z = np.clip(np.log(d/3.), -1.3, 1.)
    low = np.clip((.6-v[:, 2])/.4, 0., 1.)
    sensor = np.full(len(d), sid - 1.5)
    return np.c_[np.ones(len(d)), x, y, x*x, y*y, x*y, z, z*x, z*y, z*x*x, z*y*y,
                 low, low*x, low*y, low*x*x, low*y*y, sensor, sensor*x, sensor*y,
                 sensor*z, sensor*low, sensor*low*x, sensor*low*y]


def _bracket(values, knots):
    pos = np.interp(values, knots, np.arange(len(knots)))
    i = np.minimum(pos.astype(int), len(knots)-2)
    return i, pos-i


# A small independent component plus a smooth component along each raw channel.
# Adjacent firings are 96 slots apart. Never wrap across a frame boundary.
_LAGS = np.arange(-5, 6)


def _flight_noise(slots, samples, distance):
    """Correlate sorted flying slots, retaining the configured marginal variance."""
    neighbors = slots[:, None] + 96*_LAGS
    j = np.minimum(np.searchsorted(slots, neighbors), len(slots)-1)
    # One block subtends about 0.4 degrees. The empirical correlation length
    # of about 31 mm therefore spans fewer blocks as the ball moves away.
    width = np.clip(4.5/distance, .55, 2.5)
    kernel = np.exp(-.5*(_LAGS/width[:, None])**2)
    kernel[:, len(_LAGS)//2] += .55
    w = (slots[j] == neighbors)*kernel
    return np.sum(samples[j]*w, axis=1)/np.linalg.norm(w, axis=1)


class BallResponse:
    def __init__(self, seed):
        with np.load(PARAMS, allow_pickle=False) as f:
            self.profiles = f['profiles']
            self.flight = f['flight']
            self.height = f['height']
            self.anchors = f['anchors']
            self.low_depth = f['low_depth']
            self.depth_knots = f['depth_knots']
            self.row_depth = f['row_depth']
            self.row_bias = f['row_bias']
            self.row_curve = f['row_curve']
            self.high_depth = f['high_depth']
            self.low_bow = f['low_bow'].item()
        self.rng = {s: np.random.default_rng([seed, s, 0xA17]) for s in (1, 2)}

    def _low_range_residual(self, d, height, channel, sid):
        """Interpolate within-scan channel contrasts for low flying balls."""
        table = self.low_depth[sid-1]
        residual = np.zeros_like(d)
        # Fade out where low-channel support is sparse. Height is relative
        # to the optical origin, using the same local coordinates as flight_design.
        weight = np.clip((.45-height)/.2, 0., 1.) * np.clip(d-1.5, 0., 1.)
        use = (weight > 0) & (channel < table.shape[1])
        if use.any():
            pos = np.interp(d[use], self.depth_knots, np.arange(len(table)))
            left = np.minimum(pos.astype(int), len(table)-2)
            t = pos-left
            c = channel[use]
            residual[use] = weight[use]*((1.-t)*table[left, c]+t*table[left+1, c])
        return residual

    def _row_contrast(self, d, height, channel, y, sid):
        """Additional low-flight depth contrast, relative to expected beam support."""
        out = np.zeros_like(d)
        use = (channel < 13) & (height < .45) & (d > 1.5) & (d < 5.5)
        if not use.any():
            return out
        d, h, c = d[use], height[use], channel[use].astype(int)
        y = np.clip(y[use], -1.6, 1.6)
        table = self.row_depth[sid-1]

        def curve(k):
            return ((table[k, 0]+table[k, 4+c])*y + table[k, 1]*y*y
                    + table[k, 2]*np.maximum(y-.65, 0.)**2
                    + table[k, 3]*np.maximum(-y-.65, 0.)**2 + .6*table[k, 17+c])

        i, t = _bracket(d, [1., 2., 3., 4., 5.5, 7.5])
        delta = np.clip((.45-h)/.2, 0., 1.)*((1.-t)*curve(i)+t*curve(i+1))
        # Precomputed from calibrated angles and predicted stripe widths.
        # Do not centre on the set of rays passed to this call.
        bias = self.row_bias[sid-1]
        i, a = _bracket(d, [.65, 1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5, 5., 5.5, 6., 7.5, 8.9])
        j, b = _bracket(h, np.linspace(-.05, .5, 23))
        expected = ((1.-a)*((1.-b)*bias[i, j]+b*bias[i, j+1])
                    + a*((1.-b)*bias[i+1, j]+b*bias[i+1, j+1]))
        fade = np.interp(d, [1.5, 2.5, 3.5, 5.5], [0., 1., 1., 0.])
        out[use] = fade*(np.clip(delta, -.08, .08)-expected)
        return out

    def _stripe_residual(self, d, v, channel, x, y, sid):
        """Within-channel shape and the change in depth between elevated rows."""
        x = np.clip(x, -1.35, 1.35)
        h = np.clip(y, -1.5, 1.5)
        az = np.clip(2*v[:, 1]/np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9), -1., 1.)
        angular = np.c_[np.ones(len(d)), h, h*h, az, az*h]
        powers = np.c_[x, x*x-.22, x**3-.5*x, x**4-.6*x*x+.03]
        table = self.row_curve[sid-1]
        # Channels 24 and above share a fitted profile.
        row = 5 + np.minimum(channel, 24)

        def profile(k):
            return np.einsum('ijk,ij->ik', table[k, :5], angular) + table[k, row]

        i, t = _bracket(d, [1., 2., 3., 4.5, 6., 8.])
        coeff = (1.-t[:, None])*profile(i) + t[:, None]*profile(i+1)
        elevated = np.clip((v[:, 2]-.25)/.2, 0., 1.)
        weight = elevated*np.clip((1.6-abs(y))/.6, 0., 1.)
        result = weight*np.clip(np.sum(coeff*powers, axis=1), -.036, .036)
        # Distant low stripes were flatter than the base quadratic predicts.
        result += (1.-elevated)*np.clip((d-3.)/4., 0., 1.)*self.low_bow*powers[:, 1]
        # At higher elevations, include vertical curvature and channel offsets.
        high = v[:, 2] > .45
        if high.any():
            u, a = h[high], az[high]
            el = v[high, 2]/d[high]
            square = u*u-.27
            terms = np.c_[u, square, u**3-.6*u, np.maximum(-u-.65, 0.)**2,
                          np.maximum(u-.65, 0.)**2, a*u, a*square, el*u, el*square]
            depth = self.high_depth[sid-1]
            n = terms.shape[1]

            def vertical(k):
                return np.sum(depth[k, :n]*terms, axis=1) + depth[k, n+channel[high]]

            delta = (1.-t[high])*vertical(i[high]) + t[high]*vertical(i[high]+1)
            result[high] += np.clip((v[high, 2]-.45)/.2, 0., 1.)*np.clip(delta, -.06, .06)
        return result

    def _flight_fit(self, v, u, sid, d):
        """Probability and uncorrected range. Reuse the same fit for support-only queries."""
        X = flight_design(v, u, sid)
        logit, offset = self.flight @ X.T
        # Vertical support from archived channel counts. Keep the fitted
        # lateral profile and centroid, adjust only the vertical curvature.
        airborne, low_ball = [np.interp(d, np.arange(1.5, 8.), h) for h in self.height[sid-1]]
        low, z, y = X[:, 11], X[:, 6], X[:, 2]
        radius = airborne + low*(low_ball-airborne)
        b = self.flight[0]
        linear = b[2]+b[8]*z+b[13]*low+(sid-1.5)*(b[18]+b[22]*low)
        quad = b[4]+b[10]*z+b[15]*low
        peak = b[0]+b[6]*z+b[11]*low+(sid-1.5)*(b[16]+b[19]*z+b[20]*low)-linear**2/(4*quad)
        level = flight_threshold(d)
        target = (np.log(level/(1.-level))-peak)/radius**2
        logit += (target-quad)*(y+linear/(2*quad))**2
        return expit(logit), offset, X

    def predict(self, v, u, channel, sid, grounded):
        # Input in sensor coordinates, v from each optical origin to the centre.
        d = np.linalg.norm(v, axis=1)
        prob = np.zeros(len(v))
        mean = d.copy()
        flying = ~grounded
        if flying.any():
            dist, local, ch = d[flying], v[flying], channel[flying]
            prob[flying], offset, X = self._flight_fit(local, u[flying], sid, dist)
            y = X[:, 2]
            offset += self._low_range_residual(dist, local[:, 2], ch, sid)
            offset += self._row_contrast(dist, local[:, 2], ch, y, sid)
            offset += self._stripe_residual(dist, local, ch, X[:, 1], y, sid)
            mean[flying] += np.clip(offset, -.21, .06)
        sel = grounded & (channel < 8)
        if sel.any():
            # Each fitted channel has a continuous angular interval and depth curve.
            # Interpolate probability and conditional means, not missing coefficients.
            c = channel[sel]
            a = v[sel, :2]
            b = u[sel, :2]
            x = (a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/np.linalg.norm(b, axis=1)/RADIUS
            t = np.interp(d[sel], self.anchors, [0., 1.])
            mass, depth = np.zeros_like(x), np.zeros_like(x)
            for profiles, weight in zip(self.profiles, (1.-t, t)):
                mid, width, edge, peak, b0, b1, b2 = profiles[sid-1, c].T
                dx = x-mid
                w = weight*peak*expit((width-abs(dx))/np.maximum(edge, .001))
                mass += w
                depth += w*(b0 + b1*dx + b2*dx*dx)
            prob[sel] = mass
            mean[sel] += depth/np.maximum(mass, 1e-12)
        return prob, mean

    def adjust(self, v, u, ch, sid, ground, p, mu, stamps, entities, ranges):
        return p, mu, None

    def apply(self, sensor, frame, centers, grounded):
        """Keep GPU returns outside the model and preserve nearer visible surfaces."""
        from .scene import BALL
        p = sensor.p
        T = sensor.T_bs
        v = (centers-T[:3, 3]) @ T[:3, :3] - p.origins.reshape(-1, 3)
        u = p.dir.reshape(-1, 3)
        d2 = np.einsum('ij,ij->i', v, v)
        along = np.einsum('ij,ij->i', v, u)
        active = sensor.valid.ravel() & (along > 0) & (d2 <= 8.9**2)
        active &= (d2 >= np.where(grounded, 2.8**2, .65**2))
        idx = np.flatnonzero(active & (d2-along**2 < .29**2))
        # A chunk can straddle a place/remove event. Use actual firing times.
        old = np.flatnonzero((active | ~np.isfinite(d2)) & (frame.entity.ravel() == BALL))
        self._write_returns(sensor, frame, idx, old, v[idx], u[idx], d2[idx], along[idx], grounded[idx])

    def _write_returns(self, sensor, frame, idx, old, v, u, d2, along, static):
        """Run the same SDK quantization and visibility checks for either sampling path."""
        from .scene import BALL

        p, sid = sensor.p, sensor.sensor_id
        entity = frame.entity.ravel()
        ranges = frame.distance.ravel()
        intensity = frame.intensity.ravel()
        points = frame.xyz.reshape(-1, 3)
        entity[old] = 0
        points[old] = ranges[old] = intensity[old] = np.nan
        if not len(idx):
            return
        rng = self.rng[sid]
        prob, mean = self.predict(v, u, idx % 96, sid, static)
        prob, mean, noise_filter = self.adjust(
            v, u, idx % 96, sid, static, prob, mean,
            frame.timestamp.ravel()[idx], entity[idx], ranges[idx])
        # A connected contour avoids isolated flight returns outside real stripes.
        proposed = prob >= flight_threshold(np.sqrt(d2))
        proposed[static] = rng.random(static.sum()) < prob[static]
        if sensor.range_noise_sd:
            noise = rng.normal(0., sensor.range_noise_sd, len(idx))
            if not static.all():
                noise[~static] = _flight_noise(idx[~static], noise[~static], np.sqrt(d2[~static]))
            if noise_filter is not None:
                noise = noise_filter(noise, idx, prob, np.sqrt(d2))
            mean += noise
        xyz, distance, valid = sdk_points(mean, p.azimuth_units.ravel()[idx], p.calibration, idx % 96)
        use = proposed & valid & (~np.isfinite(ranges[idx]) | (distance < ranges[idx]))
        i = idx[use]
        points[i], ranges[i], entity[i] = xyz[use], distance[use], BALL
        incident = np.arcsin(np.clip(np.sqrt(np.maximum(0., d2[use]-along[use]**2))/RADIUS, 0., 1.))
        intensity[i] = sensor.intensity_model(entity[i], incident, distance[use], rng)
