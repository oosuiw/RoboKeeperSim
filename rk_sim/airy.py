"""RoboSense Airy 센서 모델 (RGL 레이캐스트 기반).

저장된 원시 발사 방위각과 장치별 DIFOP 각도표, SDK 광학 원점으로 광선을 만든다.
- 프레임 = n_blocks(900) 블록 x 96 링. 블록 간격 block_dt(≈111 us), 한 프레임 ≈100 ms.
- 10Hz 정상 모드: 명목 블록당 0.4°, 기록된 0.39/0.41° 변동과 채널별 SDK 보간을 포함한다.
- SDK 정수 방위각 창을 적용한다(센서 좌표에서 -90° 제외, +90° 포함).
- 점별 timestamp = 프레임 시작 + 블록 시각 (+ 링 순서 미세 지연). header.stamp = 프레임 시작(ts_first_point).
- 움직이는 물체를 위해 블록을 chunk 단위로 나눠 캐스팅하고, 매 chunk 전에 scene_update(t)를 호출한다.
"""
import numpy as np

from . import rgl
from .airy_geometry import BLOCK_S, CHANNEL_US, load_calibration, ray_table, sdk_points, sdk_angles

N_RINGS = 96
# 실기 PointCloud2 레이아웃 (rslidar_sdk RSAIRY, point_step 27)
POINT_DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
                        ('ring', '<u2'), ('timestamp', '<f8'), ('feature', 'u1')])


class AiryPattern:
    """Frame layout from NPZ; rays use saved device DIFOP and SDK geometry."""

    def __init__(self, npz_path, key='lidar1', window_deg=(-90.0, 90.0)):
        self.key = key
        with np.load(npz_path) as d:
            self.n_blocks = d[f'{key}_dir'].shape[0]
            if f'{key}_azimuth_units' not in d:
                raise ValueError('SDK raw-azimuth pattern required; see tools/build_airy_pattern.py')
            azimuth_units = d[f'{key}_azimuth_units']
        self.calibration = load_calibration(key)
        self.block_dt = BLOCK_S
        self.omega = np.radians(-.4) / self.block_dt
        self.start_az = np.radians(-self.calibration['scan_start_azimuth_units'] * .01)
        self.azimuth_units, self.origins, self.dir, self.ring_order = ray_table(
            self.calibration, self.n_blocks, azimuth_units)
        self.window = np.radians(window_deg)
        self.elev = np.arcsin(np.clip(self.dir[..., 2], -1, 1))     # (B,96)

    @property
    def frame_period(self):
        return self.n_blocks * self.block_dt

    def block_times(self):
        return np.arange(self.n_blocks) * self.block_dt

    def block_az(self, blk):
        return self.start_az + self.omega * (np.asarray(blk) * self.block_dt)

    def point_az(self):
        """(n_blocks, 96) 각 점의 방위각, [-pi, pi)."""
        return np.arctan2(self.dir[..., 1], self.dir[..., 0])

    def valid_mask(self):
        horizontal = np.rint(np.asarray(self.calibration['horizontal_deg']) * 100).astype(int)
        angle = (self.azimuth_units + horizontal) % 36000
        start = int(round(-np.degrees(self.window[1]) * 100)) % 36000
        end = int(round(-np.degrees(self.window[0]) * 100)) % 36000
        if start == end:
            return np.ones(angle.shape, dtype=bool)
        return ((angle >= start) | (angle < end) if start > end
                else (angle >= start) & (angle < end))

    def trim_inactive_tail(self):
        """End a local scan after the last allowed beam, retaining all valid rays.

        Sensor revolution and dual-sensor scheduling remain independent of the
        shorter capture duration. Call only before constructing AirySensor.
        """
        valid = np.flatnonzero(self.valid_mask().any(axis=1))
        if not len(valid):
            raise ValueError('Empty Airy azimuth window')
        end = int(valid[-1]) + 1
        removed = self.n_blocks - end
        self.n_blocks = end
        for key in ('azimuth_units', 'origins', 'dir', 'elev'):
            setattr(self, key, getattr(self, key)[:end])
        return removed

    def directions(self):
        """(n_blocks, 96, 3) 센서 좌표계 단위 방향."""
        return self.dir


class AiryFrame:
    """조직화 프레임. 배열은 (n_blocks, 96), 센서 좌표계. 미반환/창 밖은 NaN."""

    def __init__(self, sensor_id, frame_id, t_start, n_blocks):
        self.sensor_id = sensor_id
        self.frame_id = frame_id
        self.t_start = t_start              # 스윕 시작(블록 0 명목 시각)
        self.t_header = t_start             # 메시지 header.stamp (결손 때 블록 수만큼 뒤로 갈 수 있음)
        self.t_emit = None                  # 드라이버 발행 시각 (None 이면 스윕 끝)
        self.drop_head = 0                  # 앞에서 빠진 블록 수 (조직화 배열에서 행 제거)
        self.drop_tail = 0
        shape = (n_blocks, N_RINGS)
        self.xyz = np.full(shape + (3,), np.nan, dtype=np.float32)
        self.intensity = np.full(shape, np.nan, dtype=np.float32)
        self.ring = np.zeros(shape, dtype=np.uint16)
        self.timestamp = np.zeros(shape, dtype=np.float64)
        self.feature = np.zeros(shape, dtype=np.uint8)
        self.entity = np.zeros(shape, dtype=np.int32)       # 정답 라벨 (0 = 미반환)
        self.distance = np.full(shape, np.nan, dtype=np.float32)

    @property
    def hit(self):
        return np.isfinite(self.xyz[..., 0])

    @property
    def rows(self):
        """실기 드라이버가 내보내는 행 범위 (결손 블록 제외)."""
        return slice(self.drop_head, self.xyz.shape[0] - self.drop_tail)

    def to_structured(self):
        """ROS 메시지용 (결손 행 제거 → height 859~900)."""
        return self._structured_all()[self.rows]

    def _structured_all(self):
        out = np.empty(self.xyz.shape[:2], dtype=POINT_DTYPE)
        out['x'] = self.xyz[..., 0]
        out['y'] = self.xyz[..., 1]
        out['z'] = self.xyz[..., 2]
        out['intensity'] = self.intensity
        out['ring'] = self.ring
        out['timestamp'] = self.timestamp
        out['feature'] = self.feature
        return out

    def points(self):
        """유효 점 (N,3) 센서 좌표."""
        return self.xyz[self.hit]


class IntensityModel:
    """간이 세기 모델: 개체 반사율 x cos(입사각)^k x 거리 감쇠, 가우시안 잡음. 실기 보정 전 임시값."""

    def __init__(self, base_by_entity=None, default=20.0, cos_power=0.5, dist_ref=10.0, dist_power=0.5, noise_sd=1.5, clip=(1.0, 255.0)):
        self.base = dict(base_by_entity or {})
        self.default = default
        self.cos_power = cos_power
        self.dist_ref = dist_ref
        self.dist_power = dist_power
        self.noise_sd = noise_sd
        self.clip = clip

    def __call__(self, entity_id, incident, distance, rng):
        if not hasattr(self, '_lut'):
            self._lut = np.full(64, self.default, dtype=np.float32)
            for k_, v_ in self.base.items():
                self._lut[k_] = v_
        base = self._lut[np.clip(entity_id, 0, 63)]
        c = np.clip(np.cos(incident), 0.05, 1.0) ** self.cos_power
        d = (self.dist_ref / np.maximum(distance, 0.5)) ** self.dist_power
        v = base * c * np.minimum(d, 2.0) + rng.normal(0, self.noise_sd, len(base))
        return np.clip(v, *self.clip).astype(np.float32)


class AirySensor:
    """한 대의 Airy. T_base_sensor 는 base_link 기준 장착 포즈(4x4)."""

    FIELDS = [rgl.XYZ_VEC3_F32, rgl.DISTANCE_F32, rgl.RAY_IDX_U32, rgl.ENTITY_ID_I32, rgl.INCIDENT_ANGLE_F32]

    def __init__(self, pattern, T_base_sensor, sensor_id, frame_id, chunk_blocks=10,
                 range_m=(0.2, 81.915), range_noise_sd=0.01, intensity_model=None,
                 dropout_incident_deg=80.0, seed=0, ring_fire_dt=1.0e-6,
                 beam_div_deg=0.0, n_subrays=7, return_mode='strongest', backend='auto', ring_offsets=None):
        """beam_div_deg: 빔 발산 반각. 0 이면 중심 광선 하나. >0 이면 중심 + 원뿔 둘레 (n_subrays-1) 개 서브레이를
        쏘고 return_mode 로 하나의 반환을 고른다. strongest = 서브레이 가중 수가 가장 많은 개체(거리 비슷한 묶음),
        first = 가장 가까운 묶음, last = 가장 먼 묶음. 보고 점은 SDK 광학 원점 + 중심 방향 × 선택 거리(5mm 양자화)."""
        self.p = pattern
        self.beam_div = np.radians(beam_div_deg)
        self.n_sub = int(n_subrays) if beam_div_deg > 0 else 1
        self.return_mode = return_mode
        # strongest 판정용 개체 반사율 (상대값). 임시: 공(흰색) 0.8, 골대 0.6, 몸통 0.5, 벽·천장 0.35, 바닥 0.25
        self.reflectivity = {6: 1.0, 4: 0.6, 5: 0.5, 7: 0.5, 3: 0.2, 2: 0.2, 1: 0.2}
        self.reflectivity_default = 0.3
        self._refl_lut = np.full(64, self.reflectivity_default)
        for k_, v_ in self.reflectivity.items():
            self._refl_lut[k_] = v_
        self.T_bs = np.asarray(T_base_sensor, dtype=np.float64)
        self.sensor_id = int(sensor_id)
        self.frame_id = frame_id
        self.chunk_blocks = int(chunk_blocks)
        self.range_noise_sd = float(range_noise_sd)
        self.intensity_model = intensity_model or IntensityModel()
        self.dropout_cos = np.cos(np.radians(dropout_incident_deg))
        self.rng = np.random.default_rng(seed)
        self.ring_fire_dt = ring_fire_dt
        # 발행 지터와 분리된 SDK normal-mode 채널 발사 오프셋 (8채널 × 12그룹).
        self.ring_offsets = (np.asarray(ring_offsets, float) if ring_offsets is not None
                             else CHANNEL_US.astype(np.float64) / 1_000_000)
        dirs = self.p.directions()                       # (B,96,3)
        self.valid = self.p.valid_mask()                 # (B,96)
        self.center_dirs = dirs
        blocks_valid = np.where(self.valid.any(axis=1))[0]
        # 유효 블록을 연속 구간으로 묶고 chunk 로 나눔
        self.chunks = []                                 # (blk0, blk1) 반개구간
        if len(blocks_valid):
            runs = np.split(blocks_valid, np.where(np.diff(blocks_valid) > 1)[0] + 1)
            for run in runs:
                for s in range(run[0], run[-1] + 1, self.chunk_blocks):
                    self.chunks.append((s, min(s + self.chunk_blocks, run[-1] + 1)))
        self.graphs = []
        self.core = None
        if backend == 'auto':
            from . import airy_core
            backend = 'cpp' if airy_core.available() else 'python'
        self.backend = backend
        if backend == 'cpp':
            from .airy_core import AiryCore
            self._angles = sdk_angles(self.p.azimuth_units, self.p.calibration)
            self.core = AiryCore(dirs, self.p.origins, self.valid, self.p.block_times(), chunk_blocks=self.chunk_blocks, range_m=range_m,
                                 beam_div_rad=float(self.beam_div), n_sub=self.n_sub, sensor_id=self.sensor_id,
                                 return_mode=return_mode, range_noise_sd=self.range_noise_sd, seed=seed,
                                 dropout_cos=float(self.dropout_cos), refl_lut=self._refl_lut)
            self.block_times = self.p.block_times()
            return
        rng_arr = np.array([range_m], dtype=np.float32)
        for b0, b1 in self.chunks:
            d = dirs[b0:b1].reshape(-1, 3)
            d = self._subray_dirs(d)                      # (n_beam*n_sub, 3) 서브레이가 연속
            az = np.arctan2(d[:, 1], d[:, 0])
            el = np.arcsin(np.clip(d[:, 2], -1, 1))
            poses = rgl.ray_poses_from_angles(az, el)
            poses[:, :3, 3] = np.repeat(self.p.origins[b0:b1].reshape(-1, 3), self.n_sub, axis=0)
            self.graphs.append(rgl.RaycastGraph(poses, rng_arr, self.FIELDS, self.sensor_id))
        self.block_times = self.p.block_times()

    def _subray_dirs(self, d):
        """빔 중심 방향 (N,3) → 서브레이 방향 (N*n_sub,3). 중심 + 반각 beam_div 원뿔 둘레 등간격."""
        if self.n_sub == 1:
            return d
        up = np.array([0.0, 0.0, 1.0])
        u = np.cross(up, d)
        bad = np.linalg.norm(u, axis=1) < 1e-9
        u[bad] = [1.0, 0.0, 0.0]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(d, u)
        out = [d]
        for k in range(self.n_sub - 1):
            ang = 2 * np.pi * k / (self.n_sub - 1)
            off = np.cos(ang) * u + np.sin(ang) * v
            s = d * np.cos(self.beam_div) + off * np.sin(self.beam_div)
            out.append(s / np.linalg.norm(s, axis=1, keepdims=True))
        return np.stack(out, 1).reshape(-1, 3)

    def _select_returns(self, idx, dist, ent, inc, n_beams):
        """서브레이 결과를 빔 단위 반환으로 합친다 (벡터화). 반환: beam_idx, dist, ent, inc, weight(0~1).
        같은 빔의 히트를 거리순으로 정렬하고 10 cm 이상 벌어지면 다른 묶음으로 본다. strongest 는 추정 반환 세기
        (반사율 x 가중 x cos(입사) / d^2) 합이 가장 큰 묶음, first/last 는 가장 가깝거나 먼 묶음."""
        S = self.n_sub
        beam = idx // S
        sub = idx % S
        D = np.full((n_beams, S), np.inf, dtype=np.float64)
        E = np.zeros((n_beams, S), dtype=np.int32)
        I = np.zeros((n_beams, S), dtype=np.float32)
        D[beam, sub] = dist
        E[beam, sub] = ent
        I[beam, sub] = inc
        W = np.where(np.arange(S) == 0, 2.0, 1.0)[None, :] * np.ones((n_beams, 1))     # 중심 서브레이 가중 2
        hit = np.isfinite(D)
        rows = np.where(hit.any(axis=1))[0]
        if len(rows) == 0:
            return (np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32))
        D, E, I, W, hit = D[rows], E[rows], I[rows], W[rows], hit[rows]
        order = np.argsort(D, axis=1)
        Ds = np.take_along_axis(D, order, 1)
        Es = np.take_along_axis(E, order, 1)
        Is = np.take_along_axis(I, order, 1)
        Ws = np.take_along_axis(W, order, 1)
        Hs = np.take_along_axis(hit, order, 1)
        brk = np.zeros_like(Ds, dtype=bool)
        gaps = np.zeros_like(Ds[:, 1:])
        np.subtract(Ds[:, 1:], Ds[:, :-1], out=gaps, where=Hs[:, 1:] & Hs[:, :-1])
        brk[:, 1:] = gaps > 0.10
        gid = np.cumsum(brk, axis=1)                        # (R,S) 묶음 번호, 거리순
        gid = np.where(Hs, gid, S)                          # 미히트는 무효 묶음 S
        R = len(rows)
        refl = self._refl_lut[np.clip(Es, 0, len(self._refl_lut) - 1)] if self.return_mode == 'strongest' else np.ones_like(Ds)
        pw = np.where(Hs, Ws * refl * np.clip(np.cos(Is), 0.05, 1.0) / np.maximum(Ds, 0.3) ** 2, 0.0)
        key = (np.arange(R)[:, None] * (S + 1) + gid).ravel()
        P = np.bincount(key, weights=pw.ravel(), minlength=R * (S + 1)).reshape(R, S + 1)[:, :S]
        if self.return_mode == 'first':
            chosen = np.zeros(R, dtype=np.int64)
        elif self.return_mode == 'last':
            chosen = np.where(Hs, gid, -1).max(axis=1)
        else:
            chosen = P.argmax(axis=1)
        sel = (gid == chosen[:, None])
        wsum = (Ws * sel).sum(axis=1)
        d_out = np.where(sel, Ds * Ws, 0.).sum(axis=1) / wsum
        i_out = np.where(sel, Is * Ws, 0.).sum(axis=1) / wsum
        e_out = Es[np.arange(R), np.argmax(Ws * sel, axis=1)]
        return (rows.astype(np.int64), d_out.astype(np.float32), e_out.astype(np.int32), i_out.astype(np.float32),
                (wsum / (S + 1)).astype(np.float32))

    def chunk_mid_times(self):
        return [(self.block_times[b0] + self.block_times[b1 - 1]) * 0.5 for b0, b1 in self.chunks]

    def capture(self, t_start, T_world_base=None, scene_update=None):
        """프레임 하나를 만든다. scene_update(t_abs) 는 chunk 마다 호출되어 물체를 그 시각 포즈로 옮긴다."""
        T_wb = np.eye(4) if T_world_base is None else np.asarray(T_world_base, dtype=np.float64)
        T_ws = T_wb @ self.T_bs
        fr = AiryFrame(self.sensor_id, self.frame_id, t_start, self.p.n_blocks)
        fr.ring[:] = self.p.ring_order[None, :]
        fr.timestamp[:] = t_start + self.block_times[:, None] + self.ring_offsets[None, :]
        if self.core is not None:
            dist, ent, inc, wgt = self.core.capture(T_ws, t_start, scene_update)
            fr.xyz[:], distance, ok = sdk_points(dist, self.p.azimuth_units, self.p.calibration, angles=self._angles)
            fr.distance[:] = np.where(ok, distance, np.nan)
            fr.entity[:] = np.where(ok, ent, 0)
            fr.intensity[ok] = self.intensity_model(ent[ok], inc[ok], distance[ok], self.rng)
            return fr
        for (b0, b1), g, tm in zip(self.chunks, self.graphs, self.chunk_mid_times()):
            t_abs = t_start + tm
            if scene_update is not None:
                scene_update(t_abs)
            rgl.set_scene_time(int(round(t_abs * 1e9)))
            out = g.run(T_ws)
            idx = out[rgl.RAY_IDX_U32].astype(np.int64)
            if len(idx) == 0:
                continue
            dist = out[rgl.DISTANCE_F32]
            ent = out[rgl.ENTITY_ID_I32]
            inc = out[rgl.INCIDENT_ANGLE_F32]
            n_beams = (b1 - b0) * N_RINGS
            if self.n_sub > 1:
                bidx, dist, ent, inc, wgt = self._select_returns(idx, dist, ent, inc, n_beams)
            else:
                bidx = idx
                wgt = np.ones(len(idx), dtype=np.float32)
            blk = b0 + bidx // N_RINGS
            ring = bidx % N_RINGS
            ok = self.valid[blk, ring]
            # 경사 입사 드롭아웃 (임시: 입사각이 한계보다 크면 미반환)
            ok &= np.cos(inc) > self.dropout_cos
            if not ok.any():
                continue
            blk, ring, dist, ent, inc, wgt = blk[ok], ring[ok], dist[ok], ent[ok], inc[ok], wgt[ok]
            if self.range_noise_sd > 0:
                dist = dist + self.rng.normal(0, self.range_noise_sd, len(dist)).astype(np.float32)
            fr.distance[blk, ring] = dist
            fr.entity[blk, ring] = ent
            fr.intensity[blk, ring] = self.intensity_model(ent, inc, dist, self.rng)
        fr.xyz[:], distance, ok = sdk_points(fr.distance, self.p.azimuth_units, self.p.calibration)
        fr.distance[:] = np.where(ok, distance, np.nan)
        fr.entity[~ok] = 0
        fr.intensity[~ok] = np.nan
        return fr

    def destroy(self):
        for g in self.graphs:
            g.destroy()
        self.graphs = []
        if self.core is not None:
            self.core.destroy()
            self.core = None


def pose_xyz_rpy(xyz, rpy):
    """x,y,z + roll,pitch,yaw(rad) → 4x4 (ROS 규약: R = Rz(yaw) Ry(pitch) Rx(roll))."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                  [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                  [-sp, cp * sr, cp * cr]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T
