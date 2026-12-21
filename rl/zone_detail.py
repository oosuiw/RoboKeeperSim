"""Optional ball-surface features for the early-command ablation.

One row per scan, using the same binary return selector as BallDirection.
Only the current and eight preceding ROI scans are needed. A stream can call
detail_features(direction, recent_clouds[-9:])[-1] at every scan.
"""
import torch


DETAIL_NAMES = (
    'sensor', 'returns', 'rings', 'width', 'height', 'depth',
    'peak_count', 'above_peak', 'below_peak', 'line_rise', 'line_bow', 'line_duration',
    'same_sensor', 'approach', 'lateral', 'vertical', 'lateral_per_m', 'vertical_per_m',
    'left_shift', 'right_shift', 'bottom_shift', 'top_shift', 'near_lateral', 'near_vertical',
    'ring_overlap', 'ring_lateral', 'ring_vertical', 'ring_count_change',
    'ring_rise_change', 'ring_bow_change', 'ring_width_change', 'ring_lateral_per_m',
)
DETAIL_DIM = len(DETAIL_NAMES)
_HISTORY = 8
_RINGS = 96


def _past(x):
    # unfold includes the current scan so the final history always ends at t-1.
    stream = torch.cat((x[:1].expand(_HISTORY, *x.shape[1:]), x))
    return stream.unfold(0, _HISTORY + 1, 1)[..., :-1]


def _reference(x, mask):
    history = _past(x)
    return history.masked_fill(~mask.unsqueeze(-2), float('nan')).nanmedian(-1).values.nan_to_num()


def _range(data, ids, size):
    # Empty groups are masked before reduction into the final feature vector.
    low = data.new_full((size,), torch.inf).scatter_reduce_(0, ids, data, 'amin')
    high = data.new_full((size,), -torch.inf).scatter_reduce_(0, ids, data, 'amax')
    return low.masked_fill(low.isinf(), 0.), high.masked_fill(high.isinf(), 0.)


@torch.no_grad()
def detail_features(direction, clouds):
    """Return [T, DETAIL_DIM] bounded floats without fitting a centre or a track.

    The source embeds x/9, metric y,z, relative beam time times ten, ring/95,
    and signed sensor ID in columns 0:6. Neighbour columns and confidence never
    enter the features. An empty selection produces zeros and no reference.
    """
    return selected_detail([p[direction.select(p), :6] for p in clouds])


@torch.no_grad()
def selected_detail(chosen):
    """Reuse only binary selected XYZT, ring and sensor from recent scans."""
    n = len(chosen)
    if not n:
        return torch.empty(0, DETAIL_DIM)
    points = torch.cat(chosen)
    if not len(points):
        return points.new_zeros(n, DETAIL_DIM)
    lengths = torch.tensor(list(map(len, chosen)), device=points.device)
    frame = torch.arange(n, device=points.device).repeat_interleave(lengths)
    x, y, z, t, ring, sensor = points.unbind(1)
    x = x * 9.
    slot = frame * _RINGS + (ring * 95).round().long().clamp(0, _RINGS - 1)

    def by_frame(v):
        return v.new_zeros(n).index_add_(0, frame, v)

    def by_ring(v):
        return v.new_zeros(n * _RINGS).index_add_(0, slot, v).view(n, _RINGS)

    count = by_ring(torch.ones_like(x))
    valid = count > 0
    nr = valid.sum(1).to(x.dtype)
    denom = lengths.clamp_min(1).to(x.dtype)
    sid = by_frame(sensor).sign()
    left, right = _range(y, frame, n)
    bottom, top = _range(z, frame, n)
    front, back = _range(x, frame, n)
    # Relative to the visible front to keep weights finite at every range.
    weight = (-45. * (x - front[frame])).exp()
    mass = by_frame(weight).clamp_min(1.e-6)
    near_y = by_frame(weight * y) / mass
    near_z = by_frame(weight * z) / mass

    # Form signed end-to-end depth change in actual beam order, allowing
    # shuffled inputs and duplicate timestamps without choosing arbitrary ties.
    start, end = _range(t, slot, n * _RINGS)
    def endpoint(at):
        hit = t == at[slot]
        return by_ring(hit * x) / by_ring(hit.to(x.dtype)).clamp_min(1)
    first_x, last_x = endpoint(start), endpoint(end)
    duration = (end - start).view_as(count)
    rise = last_x - first_x
    bow = ((first_x + last_x) * .5 - by_ring(x) / count.clamp_min(1)) * (count >= 3)
    lo, hi = _range(y, slot, n * _RINGS)
    width = (hi - lo).view_as(count)
    plane = torch.stack((by_ring(y) / count.clamp_min(1), by_ring(z) / count.clamp_min(1),
                         count, rise, bow, width), -1)
    # Count returns above/below the densest channel. Use a fractional peak
    # index on ties so symmetric channels do not always favor the lower one.
    levels = torch.arange(_RINGS, device=x.device, dtype=x.dtype)
    peak = count.amax(1)
    ties = (count == peak[:, None]) & valid
    centre = (levels * ties).sum(1) / ties.sum(1).clamp_min(1)
    above = (count * (levels > centre[:, None])).sum(1) / denom
    below = (count * (levels < centre[:, None])).sum(1) / denom

    # Match sensor IDs explicitly, even with a missing scan or repeated sensor.
    # Isolated missing ring measurements do not contribute zeros to the median.
    same = (_past(sid) == sid[:, None]) & (sid[:, None] != 0)
    ref = same.any(1)
    current = torch.stack((by_frame(x) / denom, by_frame(y) / denom, by_frame(z) / denom,
                           left, right, bottom, top, near_y, near_z), -1)
    delta = (current - _reference(current, same)) * ref[:, None]
    dx, dy, dz, dl, dr, db, dt, dny, dnz = delta.unbind(-1)
    scale = (-dx).clamp_min(.12)
    match = same[:, None] & _past(valid)
    shared = valid & match.any(-1)
    # Compare each line to its own previous returns before averaging. This
    # separates actual motion from switches in the set of illuminated rings.
    shift = (plane - _reference(plane, match)) * shared[..., None]
    common = shared.sum(1)
    ry, rz, rc, rr, rb, rw = (shift.sum(1) / common.clamp_min(1)[:, None]).unbind(-1)

    def line_mean(v):
        return (v * count).sum(1) / denom

    # Centimetre-scale lateral movement and sub-millisecond line times would
    # otherwise be small next to depth. Preserve larger movements with slopes.
    out = torch.stack((
        sid, denom / 8., nr / 3., (right-left)*6., (top-bottom)*6., (back-front)*12.,
        peak/4., above, below, line_mean(rise)*20., line_mean(bow)*40., line_mean(duration)*400.,
        ref.to(x.dtype), -dx*2., dy*24., dz*16., dy/scale*5., dz/scale*4.,
        dl*20., dr*20., db*12., dt*12., dny*24., dnz*16.,
        common/nr.clamp_min(1), ry*24., rz*20., rc*.5, rr*20., rb*40., rw*12., ry/scale*5.,
    ), 1)
    return out.clamp(-4., 4.).masked_fill((lengths == 0)[:, None], 0.)
