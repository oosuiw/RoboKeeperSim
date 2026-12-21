"""Simulator scan capture without any teacher dependencies."""
from types import SimpleNamespace

import numpy as np


def _compact(frame, transform):
    """Preserve the entire input hull and out-of-hull ball returns for the denominator."""
    ids = np.flatnonzero(frame.hit)
    xyz = frame.xyz.reshape(-1, 3)
    x, y, z = (xyz[ids] @ transform[:3, :3].T + transform[:3, 3]).T
    broad = (x > -.1) & (x < 9.4) & (abs(y) < 2.1) & (z > .04) & (z < 2.7)
    ids = ids[broad | (frame.entity.ravel()[ids] == 6)]
    return SimpleNamespace(xyz=xyz[ids], timestamp=frame.timestamp.ravel()[ids],
                           ring=frame.ring.ravel()[ids], entity=frame.entity.ravel()[ids],
                           t_start=getattr(frame, 't_start', None), t_emit=frame.t_emit,
                           t_header=getattr(frame, 't_header', None),
                           feature_reference=getattr(frame, 'feature_reference', frame.t_emit),
                           hit=np.ones(len(ids), dtype=bool))


def samples(seed, shots, *, shot_options=None, prepare=None, window_delivery=False, ball_response=None):
    """Yield (shot record, scans in arrival order) from isolated simulator episodes."""
    from rk_sim.runner import ShotSequencer, make_engine
    from .p2 import condition

    c = condition(seed)
    if shot_options:
        c['shot'].update(shot_options)
    if ball_response is not None:
        c['sensor']['ball_response'] = ball_response
    if window_delivery:
        c['sensor']['window_delivery'] = True
    engine = make_engine(c, seed=seed)
    try:
        seq = ShotSequencer(engine, c, np.random.default_rng(seed), log=lambda _: None,
                            prediction_only=True)
        seq.record_visuals = False
        if prepare is not None:
            prepare(seq, seed, shots)
        seq.start_series(shots)
        frames = []
        while seq.n_done < shots:
            key, frame = engine.step_to_next_frame()
            seq.on_frame(key, frame)
            t = max(engine.t, float(frame.t_emit))
            if seq.phase in ('hold', 'runup') or (seq.phase == 'flight' and t < seq.rec.t_cross):
                transform = engine.sensors[key].T_bs
                frames.append((t, key, transform, _compact(frame, transform)))
            done = seq.n_done
            seq.tick()
            if seq.n_done != done:
                yield seq.rec, sorted((f for f in frames if f[0] < seq.rec.t_cross), key=lambda f: f[0])
                frames = []
    finally:
        engine.destroy()
