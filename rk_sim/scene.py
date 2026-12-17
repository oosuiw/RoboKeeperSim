"""로보키퍼 씬: 실내 공간(바닥·천장·벽), 골대, 키퍼 몸통, 공. 모두 RGL 개체.

좌표계 = base_link: x 전방(필드 쪽), y 좌, z 위. 기본 바닥은 z=0이고 라이다의 명목 광학 발사 원점은 z=0.05 m.
이는 사용자 지정 물리 배치이며, 과거 bag의 바닥·중력 좌표 등록을 측량한 값은 아니다.
실내 치수는 실기 bag 점유 격자에서 대략 읽은 값(천장 ≈ +3.3, 측벽 y ≈ ±4.5, 전방 벽 x ≈ 12.3).
골대 2.90 x 1.95 m, 몸통 0.56(폭) x 0.035(두께) x 2.290046(길이), 회전축 높이 0.26 m (실기 문서값).
"""
import numpy as np

from .ball import _cross3
from .keeper_shape import KeeperShape

# 개체 ID (정답 라벨)
FLOOR, CEILING, WALL, GOAL, BODY, BALL, PROP, KICKER = 1, 2, 3, 4, 5, 6, 7, 8
LABEL_NAMES = {FLOOR: 'floor', CEILING: 'ceiling', WALL: 'wall', GOAL: 'goal', BODY: 'body', BALL: 'ball', PROP: 'prop', KICKER: 'kicker'}

DEFAULT_PARAMS = dict(
    floor_z=0.0, ceiling_z=3.3, wall_y=4.5, wall_front_x=12.3, wall_back_x=-2.5,
    goal_width=2.90, goal_height=1.95, goal_x=-0.10, post_radius=0.04, goal_depth=1.8,
    body_width=0.56, body_depth=0.035, body_length=2.290046, pivot_height=0.26, body_x=0.0825,
    # Keep this numeric: offline room readers load this dictionary without GPU imports.
    ball_radius=0.10981691073340778,  # Approximate measured circumference .69m / (2*pi).
    # 실기 bag 근거리 구조물(정체 미확인, 형상만 복제): 전방 수평 단과 좌우 레일. 링 0 이 단에 막혀 공을 못 보는 현상 재현
    # 실기 lidar1 ring 0 이 1.4~2.3 m, z=0.094 수평면에 막히는 현상을 흉내 내던 단. 그러나 공 방위에서 ring 0(1.14°)과
    # ring 1(1.10°) 고도각 차가 0.04° 뿐이어서 상자로는 ring 1 까지 막혀 실기(ring 1,2 가 공을 봄)와 어긋난다 → 기본 꺼짐.
    # 필요하면 시나리오 scene.platform 에 dict(x=(1.6, 2.3), y=(-1.5, 1.5), z_top=0.094, thickness=0.03, ignored_by_sensor=2) 지정.
    platform=None,
    # 골대 깊이 프레임: 기둥에서 뒤(−x)로 goal_depth 만큼 뻗는 바닥 측면 바 2개 + 뒤쪽 바닥 가로 바 + 뒤 기둥 2개
    goal_frame=dict(bar=0.05, back_post_height=1.2),
    # bag 에서 x 0~1.8, y ±1.5, z 0.08~0.17 에 보이던 고반사 바. 골대 앞으로 튀어나온 모양이 실물과 다르다는 지적으로 기본 꺼짐.
    rails=None,
)


def box_mesh(size, center=(0, 0, 0)):
    sx, sy, sz = np.asarray(size, float) / 2
    c = np.asarray(center, float)
    v = np.array([[-sx, -sy, -sz], [sx, -sy, -sz], [sx, sy, -sz], [-sx, sy, -sz],
                  [-sx, -sy, sz], [sx, -sy, sz], [sx, sy, sz], [-sx, sy, sz]]) + c
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return v, f


def capsule_mesh(radius, n_seg=10, n_cap=3):
    """z 축 0~1 단위 길이 캡슐(길이는 엔티티 변환의 z 스케일로). 반지름은 고정."""
    ring = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, n_seg, endpoint=False)])
    rows = []                                  # 각 행: (z, 반지름 배율)
    for k in range(n_cap, 0, -1):
        th = np.pi / 2 * k / n_cap
        rows.append((-np.sin(th) * radius, np.cos(th)))
    rows.append((0.0, 1.0))
    rows.append((1.0, 1.0))
    for k in range(1, n_cap + 1):
        th = np.pi / 2 * k / n_cap
        rows.append((1.0 + np.sin(th) * radius, np.cos(th)))
    v = []
    for z, m in rows:
        for x, y in ring:
            v.append([x * radius * m, y * radius * m, z])
    f = []
    nr = len(rows)
    for r in range(nr - 1):
        for i in range(n_seg):
            a, b = r * n_seg + i, r * n_seg + (i + 1) % n_seg
            c, d = a + n_seg, b + n_seg
            f += [[a, b, d], [a, d, c]]
    return np.array(v, float), np.array(f, int)


def icosphere_mesh(radius=1.0, subdiv=3):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t],
                  [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(subdiv):
        cache = {}
        verts = list(v)

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[k] = len(verts) - 1
            return cache[k]
        nf = []
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        v, f = np.array(verts), np.array(nf)
    return v * radius, f


def cylinder_mesh(radius, length, n=24, axis='z'):
    """원점 중심, 축 방향 length 의 원기둥."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([np.cos(ang) * radius, np.sin(ang) * radius], 1)
    lo = np.c_[ring, np.full(n, -length / 2)]
    hi = np.c_[ring, np.full(n, length / 2)]
    v = np.r_[lo, hi, [[0, 0, -length / 2]], [[0, 0, length / 2]]]
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    v = np.array(v)
    if axis == 'x':
        v = v[:, [2, 0, 1]]
    elif axis == 'y':
        v = v[:, [1, 2, 0]]
    return v, np.array(f)


def merge(*meshes):
    vs, fs, off = [], [], 0
    for v, f in meshes:
        vs.append(v)
        fs.append(np.asarray(f) + off)
        off += len(v)
    return np.vstack(vs), np.vstack(fs)


def transform_pts(T, v):
    return v @ T[:3, :3].T + T[:3, 3]


class Scene:
    def __init__(self, params=None):
        p = dict(DEFAULT_PARAMS)
        p.update(params or {})
        self.p = p
        self.meshes, self.entities = [], {}
        self._mesh_of = {}                   # name → rgl.Mesh (지울 때)
        self._kicker_sets = {}               # 반지름 조합 → 캡슐 이름들 (최근 사용 순, 최대 KICKER_SETS 개)
        self.geoms = {}                      # name → (v, f) 원 메시 (뷰어 내보내기용; body·ball 은 로컬 프레임)
        fz, cz, wy, fx, bx = p['floor_z'], p['ceiling_z'], p['wall_y'], p['wall_front_x'], p['wall_back_x']
        self._add('floor', FLOOR, box_mesh((fx - bx, 2 * wy, 0.02), ((fx + bx) / 2, 0, fz - 0.01)))
        self._add('ceiling', CEILING, box_mesh((fx - bx, 2 * wy, 0.02), ((fx + bx) / 2, 0, cz + 0.01)))
        walls = merge(box_mesh((0.02, 2 * wy, cz - fz), (fx + 0.01, 0, (cz + fz) / 2)),
                      box_mesh((0.02, 2 * wy, cz - fz), (bx - 0.01, 0, (cz + fz) / 2)),
                      box_mesh((fx - bx, 0.02, cz - fz), ((fx + bx) / 2, wy + 0.01, (cz + fz) / 2)),
                      box_mesh((fx - bx, 0.02, cz - fz), ((fx + bx) / 2, -wy - 0.01, (cz + fz) / 2)))
        self._add('walls', WALL, walls)
        # 골대: 기둥 2 + 크로스바 (바닥 기준 높이)
        gw, gh, gx, pr = p['goal_width'], p['goal_height'], p['goal_x'], p['post_radius']
        posts = merge(self._place(cylinder_mesh(pr, gh, axis='z'), (gx, gw / 2, fz + gh / 2)),
                      self._place(cylinder_mesh(pr, gh, axis='z'), (gx, -gw / 2, fz + gh / 2)),
                      self._place(cylinder_mesh(pr, gw + 2 * pr, axis='y'), (gx, 0, fz + gh + pr)))
        gf = p.get('goal_frame')
        if gf:
            gd, bar, bph = p['goal_depth'], gf['bar'], gf['back_post_height']
            frame = merge(box_mesh((gd, bar, bar), (gx - gd / 2, gw / 2, fz + bar / 2)),
                          box_mesh((gd, bar, bar), (gx - gd / 2, -gw / 2, fz + bar / 2)),
                          box_mesh((bar, gw + bar, bar), (gx - gd, 0, fz + bar / 2)),
                          box_mesh((bar, bar, bph), (gx - gd, gw / 2, fz + bph / 2)),
                          box_mesh((bar, bar, bph), (gx - gd, -gw / 2, fz + bph / 2)))
            posts = merge(posts, frame)
        self._add('goal', GOAL, posts)
        # 키퍼 몸통: 회전축(x축 방향)이 원점, 몸통은 축 위로 (length - pivot) 아래로 pivot 만큼
        self.keeper_shape = KeeperShape(p)
        self._add('body', BODY, self.keeper_shape.mesh(mounted=True))
        self.pivot = np.array([p['body_x'], 0.0, fz + p['pivot_height']])
        self.set_keeper_angle(0.0)
        # 근거리 구조물
        pf = p.get('platform')
        if pf:
            (x0, x1), (y0, y1) = pf['x'], pf['y']
            self._add('platform', PROP, box_mesh((x1 - x0, y1 - y0, pf['thickness']),
                                                 ((x0 + x1) / 2, (y0 + y1) / 2, pf['z_top'] - pf['thickness'] / 2)),
                      ignored_by_sensor=pf.get('ignored_by_sensor'))
        rl = p.get('rails')
        if rl:
            (x0, x1), (z0, z1) = rl['x'], rl['z']
            rails = merge(box_mesh((x1 - x0, rl['width'], z1 - z0), ((x0 + x1) / 2, rl['y_abs'], (z0 + z1) / 2)),
                          box_mesh((x1 - x0, rl['width'], z1 - z0), ((x0 + x1) / 2, -rl['y_abs'], (z0 + z1) / 2)))
            self._add('rails', PROP, rails)
        # 공
        self._add('ball', BALL, icosphere_mesh(p['ball_radius'], 3))
        self.ball_center = np.array([5.0, 0.0, fz + p['ball_radius']])
        self.set_ball(self.ball_center)

    @staticmethod
    def _place(mesh, center):
        v, f = mesh
        return v + np.asarray(center, float), f

    def _add(self, name, eid, mesh, T=None, ignored_by_sensor=None):
        # Offline analysis can read the scene defaults without loading the GPU library.
        from . import rgl
        v, f = mesh
        self.geoms[name] = (np.asarray(v, float), np.asarray(f, int))
        m = rgl.Mesh(v, f)
        e = rgl.Entity(m, entity_id=eid, ignored_by_sensor=ignored_by_sensor)
        e.set_transform(np.eye(4) if T is None else T)
        self.meshes.append(m)
        self._mesh_of[name] = m
        self.entities[name] = e
        return e

    def _remove(self, name):
        e = self.entities.pop(name, None)
        if e is not None:
            e.destroy()
        m = self._mesh_of.pop(name, None)
        if m is not None:
            m.destroy()
            self.meshes = [x for x in self.meshes if x is not m]
        self.geoms.pop(name, None)

    def set_ball(self, center):
        self.ball_center = np.asarray(center, dtype=float)
        T = np.eye(4)
        T[:3, 3] = self.ball_center
        self.entities['ball'].set_transform(T)

    def set_keeper_angle(self, angle_deg):
        """몸통 회전각(도) = 실기 '화면각' 규약. 0 = 수직, + = 몸통 끝이 +y(골문 x=2.95 쪽, 구역 1~6), - = -y(구역 7~12).
        (실기 angle_layout: 구역 k 의 각은 피벗(골문 중앙, 높이 0.26)에서 본 공 통과점의 수직 기준 각.
        MLP 가 토픽으로 내는 값은 모터각 = -화면각 이므로 브리지에서 부호를 뒤집어 넣는다.)"""
        a = np.radians(-angle_deg)                 # R_x(-θ): z축이 (0, sinθ, cosθ) 로 → +θ 가 +y 쪽
        self.keeper_angle = float(angle_deg)
        T = np.eye(4)
        T[:3, :3] = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        T[:3, 3] = self.pivot
        self.T_body = T
        self.entities['body'].set_transform(T)

    # ---- 키커(모션캡처 캡슐 뼈대) ----
    KICKER_SETS = 2      # 지금 키커 + 직전 키커 (겹치는 스캔이 과거 시각을 샘플할 때 직전 슛의 키커가 필요)

    def ensure_kicker(self, radii):
        """뼈 반지름 배열(m)로 캡슐 엔티티 n개 준비. 다른 반지름 조합이면 새로 만든다(이전 것은 숨김).
        키커 키가 슛마다 랜덤이라 반지름 조합도 슛마다 다르다 → 오래된 세트는 지운다
        (안 지우면 숨긴 캡슐이 슛마다 수십 개씩 RGL 장면에 쌓여 레이캐스트가 계속 느려짐)."""
        key = tuple(np.round(np.asarray(radii, float), 4))
        if getattr(self, '_kicker_key', None) == key:
            return
        self.hide_kicker()
        self._kicker_key = key
        names = self._kicker_sets.pop(key, None)
        if names is None:
            names = [f'kicker_{key}_{i}' for i in range(len(key))]
            for name, r in zip(names, key):
                self._add(name, KICKER, capsule_mesh(float(r)))
        self._kicker_sets[key] = names                  # 최근 사용을 끝으로
        while len(self._kicker_sets) > self.KICKER_SETS:
            old = next(iter(self._kicker_sets))
            for name in self._kicker_sets.pop(old):
                self._remove(name)
        self._kicker = [self.entities[n] for n in names]
        self.hide_kicker()

    def set_kicker_pose(self, seg):
        """seg (n, 2, 3): 각 뼈 시작·끝 월드 좌표. 캡슐 z축을 뼈 방향으로, 길이는 z 스케일."""
        ents = getattr(self, '_kicker', None)
        if not ents:
            return
        seg = np.asarray(seg, float)
        d = seg[:, 1] - seg[:, 0]
        L = np.linalg.norm(d, axis=1)
        for i, e in enumerate(ents):
            T = np.eye(4)
            if L[i] < 1e-6:
                z = np.array([0.0, 0.0, 1.0])
            else:
                z = d[i] / L[i]
            tmp = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            x = _cross3(tmp, z); x /= np.linalg.norm(x)
            y = _cross3(z, x)
            T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z * max(L[i], 1e-3)
            T[:3, 3] = seg[i, 0]
            e.set_transform(T)
        self.kicker_seg = seg

    def hide_kicker(self):
        self.kicker_seg = None
        for e in getattr(self, '_kicker', []) or []:
            T = np.eye(4)
            T[:3, 3] = [0, 0, -100]
            e.set_transform(T)

    def hide_ball(self):
        T = np.eye(4)
        T[:3, 3] = [0, 0, -100]
        self.entities['ball'].set_transform(T)

    def destroy(self):
        for e in self.entities.values():
            e.destroy()
        for m in self.meshes:
            m.destroy()
        self.entities, self.meshes = {}, []
        self._mesh_of, self._kicker_sets, self._kicker = {}, {}, []
