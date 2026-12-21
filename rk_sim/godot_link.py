"""Godot 4 뷰어 연동 (BeaconSim 의 TCP 프로토콜·glb 작성기를 간추려 재사용).

프로토콜 (TCP 127.0.0.1): 프레임 = <u32 json 길이><u32 바이너리 길이><json><바이너리>
  json['arrays'] = {이름: [오프셋, 바이트수, dtype, shape]} → 바이너리 안의 numpy 배열
  파이썬 → Godot: hello, world(장면 glb + 파라미터), pc(점군), state(공·몸통·HUD), log
  Godot → 파이썬: cmd {action: place|kick|reset|pause|rtf|keeper|quit, ...}
좌표: ROS base_link(x 전방, y 좌, z 상) → Godot(x=X, y=Z, z=-Y). 모두 파이썬에서 바꿔 보낸다.
"""
import json
import os
import socket
import struct
import subprocess
import time

import numpy as np

from .result_paths import results_root

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GODOT_DIR = os.path.join(ROOT, 'godot')
C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)      # ROS → Godot 기저

STATIC_NAMES = ('floor', 'ceiling', 'walls', 'goal', 'platform', 'rails')
DYNAMIC_NAMES = ('body', 'ball')
COLORS = dict(floor=(0.42, 0.42, 0.40), ceiling=(0.6, 0.6, 0.62), walls=(0.72, 0.74, 0.78), goal=(0.95, 0.95, 0.95),
              platform=(0.35, 0.3, 0.25), rails=(0.5, 0.45, 0.2), body=(0.94, 0.94, 0.95), ball=(1.0, 0.55, 0.1))


def godot_bin():
    for p in (os.environ.get('RKSIM_GODOT', ''), os.path.join(ROOT, 'third_party', 'godot')):
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
        if os.path.isdir(p):
            for f in sorted(os.listdir(p), reverse=True):
                if f.startswith('Godot_v4') and f.endswith('x86_64'):
                    return os.path.join(p, f)
    raise FileNotFoundError('Godot 4 실행 파일 없음: third_party/godot/Godot_v4.x_linux.x86_64 또는 RKSIM_GODOT')


def to_g(p):
    return np.asarray(p, float) @ C.T


def xform_g(T):
    """ROS 4x4 → Godot Transform3D (행 우선 3x4, 12개 실수)."""
    R = C @ T[:3, :3] @ C.T
    o = C @ T[:3, 3]
    return [round(float(x), 6) for x in np.c_[R, o].ravel()]


def pack(msg, arrays=None):
    bin_ = bytearray()
    if arrays:
        desc = {}
        for k, a in arrays.items():
            a = np.ascontiguousarray(a)
            while len(bin_) % 4:
                bin_.append(0)
            desc[k] = [len(bin_), a.nbytes, a.dtype.str, list(a.shape)]
            bin_ += a.tobytes()
        msg = dict(msg, arrays=desc)
    js = json.dumps(msg, separators=(',', ':'), default=float).encode()
    return struct.pack('<II', len(js), len(bin_)) + js + bytes(bin_)


# ---------------------------------------------------------------- glb 쓰기 (외부 라이브러리 없이)
def _flat_normals(v, f):
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return tri.reshape(-1, 3), np.repeat(n, 3, 0), np.arange(len(f) * 3, dtype=np.uint32).reshape(-1, 3)


class Glb:
    def __init__(self):
        self.bin = bytearray()
        self.views, self.acc, self.meshes, self.nodes, self.mats = [], [], [], [], []
        self.mat_idx = {}

    def _view(self, arr, target):
        while len(self.bin) % 4:
            self.bin.append(0)
        off = len(self.bin)
        b = arr.tobytes()
        self.bin += b
        self.views.append({'buffer': 0, 'byteOffset': off, 'byteLength': len(b), 'target': target})
        return len(self.views) - 1

    def material(self, name, color):
        if name not in self.mat_idx:
            self.mat_idx[name] = len(self.mats)
            self.mats.append({'name': name, 'pbrMetallicRoughness': {
                'baseColorFactor': [float(c) ** 2.2 for c in color[:3]] + [1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.8},
                'doubleSided': True})
        return self.mat_idx[name]

    def mesh(self, name, v, f, color):
        v, n, idx = _flat_normals(np.asarray(v, np.float32), np.asarray(f, np.int64))
        v, n = v.astype(np.float32), n.astype(np.float32)
        a0 = len(self.acc)
        self.acc.append({'bufferView': self._view(v, 34962), 'componentType': 5126, 'count': len(v), 'type': 'VEC3',
                         'min': v.min(0).tolist(), 'max': v.max(0).tolist()})
        self.acc.append({'bufferView': self._view(n, 34962), 'componentType': 5126, 'count': len(n), 'type': 'VEC3'})
        self.acc.append({'bufferView': self._view(idx.ravel().astype(np.uint32), 34963), 'componentType': 5125,
                         'count': int(idx.size), 'type': 'SCALAR'})
        self.meshes.append({'name': name, 'primitives': [{'attributes': {'POSITION': a0, 'NORMAL': a0 + 1},
                                                           'indices': a0 + 2, 'material': self.material(name, color)}]})
        return len(self.meshes) - 1

    def node(self, name, mesh):
        self.nodes.append({'name': name, 'mesh': mesh})
        return len(self.nodes) - 1

    def write(self, path):
        while len(self.bin) % 4:
            self.bin.append(0)
        doc = {'asset': {'version': '2.0', 'generator': 'RoboKeeperSim'}, 'scene': 0,
               'scenes': [{'nodes': list(range(len(self.nodes)))}], 'nodes': self.nodes, 'meshes': self.meshes,
               'materials': self.mats, 'accessors': self.acc, 'bufferViews': self.views, 'buffers': [{'byteLength': len(self.bin)}]}
        js = json.dumps(doc, separators=(',', ':')).encode()
        js += b' ' * ((4 - len(js) % 4) % 4)
        with open(path, 'wb') as fh:
            fh.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(self.bin)))
            fh.write(struct.pack('<II', len(js), 0x4E4F534A) + js)
            fh.write(struct.pack('<II', len(self.bin), 0x004E4942) + bytes(self.bin))


def export_scene(scene, mounts, out_dir):
    """Scene 의 메시 → out_dir/scene.glb (정적: static_<이름> 월드 좌표, 동적: dyn_body/dyn_ball 로컬 좌표) + scene.json"""
    os.makedirs(out_dir, exist_ok=True)
    g = Glb()
    for name in STATIC_NAMES + DYNAMIC_NAMES:
        if name not in scene.geoms:
            continue
        v, f = scene.geoms[name]
        prefix = 'dyn_' if name in DYNAMIC_NAMES else 'static_'
        g.node(prefix + name, g.mesh(prefix + name, to_g(v), f, COLORS.get(name, (0.5, 0.5, 0.5))))
    glb = os.path.join(out_dir, 'scene.glb')
    g.write(glb)
    p = scene.p
    info = dict(glb=glb, floor_z=p['floor_z'], goal_x=p['goal_x'], goal_width=p['goal_width'], goal_height=p['goal_height'],
                pivot=to_g(scene.pivot).tolist(), ball_radius=p['ball_radius'],
                lidars={k: dict(T=xform_g(m), frame=k) for k, m in mounts.items()})
    js = os.path.join(out_dir, 'scene.json')
    json.dump(info, open(js, 'w'))
    return js


def _free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


def intensity_colors(inten, base):
    """세기(0~255 가정) → 색. base 색을 밝기로 변조."""
    v = np.clip(np.nan_to_num(inten, nan=20.0) / 120.0, 0.15, 1.0).astype(np.float32)
    col = np.empty((len(v), 4), np.float32)
    col[:, :3] = np.asarray(base, np.float32)[None, :] * v[:, None] + 0.1 * (1 - v[:, None])
    col[:, 3] = 1.0
    return col


class GodotViewer:
    """Godot 창을 띄우고 엔진 상태·점군을 보낸다. 엔진 루프에서 on_frame()·state()·poll() 을 부른다."""

    LIDAR_BASE = {'lidar1': (0.35, 0.85, 1.0), 'lidar2': (1.0, 0.75, 0.3)}

    def __init__(self, engine, port=None, window=(1500, 900), out_dir=None, log=print, extra_args=()):
        self.engine, self.log = engine, log
        out_dir = out_dir or str(results_root() / 'experiments/기구/godot_scene')
        self.scene_json = export_scene(engine.scene, {k: s.T_bs for k, s in engine.sensors.items()}, out_dir)
        self.port = port or _free_port()
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(('127.0.0.1', self.port))
        self.srv.listen(1)
        fd = os.path.join(GODOT_DIR, 'fonts')
        cmd = [godot_bin(), '--path', GODOT_DIR, '--resolution', f'{window[0]}x{window[1]}', '--',
               f'--port={self.port}', f'--font-medium={os.path.join(fd, "Pretendard-Medium.otf")}',
               f'--font-bold={os.path.join(fd, "Pretendard-Bold.otf")}', f'--font-icons={os.path.join(fd, "Font_Awesome_6_Free-Solid-900.otf")}',
               *extra_args]
        self.godot_log = open(os.path.join(out_dir, 'godot_stdout.log'), 'w')
        self.proc = subprocess.Popen(cmd, stdout=self.godot_log, stderr=subprocess.STDOUT)
        self.srv.settimeout(60)
        try:
            self.conn, _ = self.srv.accept()
        except socket.timeout:
            self.proc.kill()
            raise RuntimeError('Godot 뷰어가 60 s 안에 접속하지 않음')
        self.conn.setblocking(True)                  # 송신은 막힘(큰 점군도 끊기지 않게), 수신은 MSG_DONTWAIT
        self.rx = bytearray()
        self.alive = True
        self.send({'type': 'hello', 'version': 'viewer', 'ros_domain': os.environ.get('ROS_DOMAIN_ID', '0'),
                   'fonts': {'Medium': os.path.join(fd, 'Pretendard-Medium.otf'), 'Bold': os.path.join(fd, 'Pretendard-Bold.otf')},
                   'icons': os.path.join(fd, 'Font_Awesome_6_Free-Solid-900.otf')})
        self.send({'type': 'ui', 'tabs': [], 'start_tabs': []})
        self.send({'type': 'world', 'scene': self.scene_json, 'seq': 1})
        self.t_wall0 = None
        self.t_sim0 = None
        self.rtf = 1.0
        self.paused = False

    # ---- 송신
    def send(self, msg, arrays=None):
        if not self.alive:
            return
        try:
            self.conn.sendall(pack(msg, arrays))
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.alive = False

    def on_frame(self, key, fr):
        s = self.engine.sensors[key]
        hit = fr.hit
        if not hit.any():
            self.send({'type': 'pc', 'name': key, 'n': 0, 't': fr.t_start})
            return
        xyz_s = fr.xyz[hit]
        xyz_b = xyz_s @ s.T_bs[:3, :3].T + s.T_bs[:3, 3]
        xyz_g = to_g(xyz_b).astype(np.float32)
        inten = np.clip(np.nan_to_num(fr.intensity[hit], nan=20.0), 0, 255).astype(np.uint8)
        lab = fr.entity[hit].astype(np.uint8)
        self.send({'type': 'pc', 'name': key, 'n': int(len(xyz_g)), 't': fr.t_start, 'ball_pts': int((lab == 6).sum())},
                  {'xyz': xyz_g, 'inten': inten, 'lab': lab})

    def state(self, extra=None):
        eng = self.engine
        sc = eng.scene
        st = {'type': 'state', 't': eng.t, 'keeper_deg': sc.keeper_angle, 'T_body': xform_g(sc.T_body),
              'ball_visible': eng.ball is not None, 'rtf': self.rtf, 'paused': self.paused, 'mode': 'dev',
              'keeper_target': getattr(eng.keeper, 'target', 0.0) or 0.0, 'shot': {'phase_ko': ''}}
        if eng.ball is not None:
            st['ball'] = to_g(eng.ball.pos_at(eng.t)).tolist()
            st['ball_speed'] = float(np.linalg.norm(eng.ball.vel))
            st['ball_ros'] = [float(x) for x in eng.ball.pos_at(eng.t)]
        if extra:
            if isinstance(extra.get('shot'), str):          # 예전 호출: 슛 설명 문자열
                extra = dict(extra, shot={'phase_ko': extra['shot']})
            st.update(extra)
        self.send(st)

    def log_msg(self, text):
        self.send({'type': 'log', 'lines': [time.strftime('%H:%M:%S ') + str(text)]})

    # 새 클라이언트(client.gd) 메시지 → 예전 cmd 형식
    def _to_cmd(self, m):
        t = m.get('type')
        if t == 'cmd':
            return m
        if t == 'action':
            a = m.get('name')
            if a in ('place', 'kick', 'abort', 'reset', 'restart'):
                return {'type': 'cmd', 'action': 'reset' if a in ('abort', 'restart') else a}
            return None
        if t == 'pause':
            return {'type': 'cmd', 'action': 'pause'}
        if t == 'rtf':
            return {'type': 'cmd', 'action': 'rtf', 'value': float(m.get('value', 1.0)) / max(self.rtf, 1e-6)}
        if t == 'keeper':
            return {'type': 'cmd', 'action': 'keeper', **{k: m[k] for k in ('value', 'delta') if k in m}}
        if t == 'quit':
            return {'type': 'cmd', 'action': 'quit'}
        return None

    # ---- 수신
    def poll(self):
        """Godot 가 보낸 cmd 목록. 창이 닫히면 alive=False."""
        out = []
        if not self.alive:
            return out
        try:
            while True:
                data = self.conn.recv(1 << 16, socket.MSG_DONTWAIT)
                if not data:
                    self.alive = False
                    break
                self.rx += data
        except BlockingIOError:
            pass
        except (ConnectionResetError, OSError):
            self.alive = False
        off = 0
        while len(self.rx) - off >= 8:
            jl, bl = struct.unpack_from('<II', self.rx, off)
            if len(self.rx) - off < 8 + jl + bl:
                break
            try:
                m = self._to_cmd(json.loads(self.rx[off + 8:off + 8 + jl].decode()))
                if m is not None:
                    out.append(m)
            except ValueError:
                pass
            off += 8 + jl + bl
        if off:
            del self.rx[:off]
        if self.proc.poll() is not None:
            self.alive = False
        return out

    # ---- 실시간 페이싱 (ROS 브리지 없이 돌릴 때)
    def pace(self, t_sim):
        """시뮬 시각 t_sim 에 해당하는 벽시계까지 기다리면서 명령을 받는다. 반환: 받은 cmd 목록."""
        cmds = []
        if self.t_wall0 is None:
            self.t_wall0, self.t_sim0 = time.time(), t_sim
        while True:
            cmds += self.poll()
            dt = self.t_wall0 + (t_sim - self.t_sim0) / self.rtf - time.time()
            if dt <= 0 or not self.alive:
                break
            time.sleep(min(dt, 0.005))
        return cmds

    def reset_pace(self, t_sim):
        self.t_wall0, self.t_sim0 = time.time(), t_sim

    def close(self):
        try:
            self.send({'type': 'bye'})
            self.conn.close()
            self.srv.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
