"""gen_shots.py 청크 읽기: 슛 단위로 프레임 표·궤적·정답을 묶는다."""
import glob
import json
import os

import numpy as np

from rl.common import LEGACY_GEOMETRY

FCOL = dict(shot=0, sensor=1, t_start=2, t_header=3, t_emit=4, t_ball=5, n_ball_full=6, n_ball_crop=7, keeper=8,
            drop_head=9, drop_tail=10, n_kicker=11)


class Shot:
    def __init__(self, meta, frames, traj, fidx, chunk):
        self.meta, self.frames, self.traj, self.fidx, self.chunk = meta, frames, traj, fidx, chunk
        p = meta['plan']
        self.t_launch, self.t_cross = meta['t_launch'], meta['t_cross']
        self.cross = np.array(p['cross'], float)
        self.p1 = np.array(p['pos'], float)
        self.level, self.spin = p.get('level'), p.get('spin_type')
        self.speed = float(p['speed'])

    def pos(self, t):
        """공 중심 정답 (킥 전은 P1, 비행 중은 2 ms 궤적 보간)."""
        t = np.asarray(t, float)
        tr = self.traj
        out = np.stack([np.interp(t, tr[:, 0], tr[:, k]) for k in (1, 2, 3)], -1)
        return np.where((t < self.t_launch)[..., None], self.p1, out)


def chunk_geometry(fn):
    with np.load(fn) as z:
        return str(z['geometry_id']) if 'geometry_id' in z else LEGACY_GEOMETRY


def dataset_geometry(files):
    if not files:
        raise ValueError('No shot chunks found')
    versions = {chunk_geometry(fn) for fn in files}
    if len(versions) != 1:
        raise ValueError('Mixed beam geometries; keep legacy and SDK datasets in separate runs')
    return versions.pop()


def load_chunk(fn, arrays=False, geometry_id=None):
    with np.load(fn) as z:
        stored = str(z['geometry_id']) if 'geometry_id' in z else LEGACY_GEOMETRY
        if geometry_id is not None and stored != geometry_id:
            raise ValueError(f'Beam geometry mismatch in {fn}')
        S = json.loads(str(z['shots']))
        F, T = z['frames'], z['traj']
        shots = []
        for i, m in enumerate(S):
            fi = np.where(F[:, 0] == i)[0]
            shots.append(Shot(m, F[fi], T[T[:, 0] == i][:, 1:], fi, fn))
        if arrays:
            return shots, z['dist'], z['ent']
        return shots


def chunks(split_dir):
    return sorted(glob.glob(os.path.join(split_dir, '*.npz')))
