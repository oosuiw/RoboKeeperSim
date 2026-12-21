"""Godot 앱 백엔드: 시작 화면(모드·조건) ↔ 개발/시험 실행 ↔ 회귀. 단일 스레드 루프.

Godot(client.gd) ↔ 파이썬 메시지 (프레임 = <u32 json><u32 bin><json><bin>):
  → Godot: hello, ui{tabs,start_tabs}, values, mode, info, world{scene}, pc, state, log{lines}, toast{text,kind,undo}, bye
  ← Godot: set{k,v}, action{name,arg}, pause{value}, rtf{value}, keeper{value|delta}, perf{fps}, quit
"""
import copy
import json
import os
import socket
import struct
import subprocess
import time

import numpy as np
import yaml

from . import ui_schema as US
from .godot_link import GODOT_DIR, ROOT, export_scene, godot_bin, pack, to_g, xform_g, _free_port
from .runner import DEFAULT_COND, ShotSequencer, make_engine, merge_cond
from .result_paths import model_dir
from .session import PRESETS, RESULTS, USER_DIR, RegressRun, TestSession, default_test, save_regression, scenario_dirs

__version__ = '0.5.0'
FONT_DIR = os.path.join(GODOT_DIR, 'fonts')
LIVE_GROUPS, LIVE_KEYS = US.LIVE_GROUPS, US.LIVE_KEYS


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(a)))
        except (TypeError, ValueError):
            return False
    return a == b


class GodotLink:
    """Godot 창 실행 + TCP 송수신 + (ROS 없을 때) 실시간 페이싱."""

    def __init__(self, window=(1500, 900), extra_args=(), log=print):
        self.log = log
        self.port = _free_port()
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(('127.0.0.1', self.port))
        self.srv.listen(1)
        out_dir = os.path.join(RESULTS, 'experiments', '기구', 'godot_scene')
        os.makedirs(out_dir, exist_ok=True)
        cmd = [godot_bin(), '--path', GODOT_DIR, '--resolution', f'{window[0]}x{window[1]}', '--', f'--port={self.port}',
               f'--font-medium={os.path.join(FONT_DIR, "Pretendard-Medium.otf")}', f'--font-bold={os.path.join(FONT_DIR, "Pretendard-Bold.otf")}',
               f'--font-icons={os.path.join(FONT_DIR, "Font_Awesome_6_Free-Solid-900.otf")}', *extra_args]
        self.godot_log = open(os.path.join(out_dir, 'godot_stdout.log'), 'w')
        self.t_launch = time.time()
        self.proc = subprocess.Popen(cmd, stdout=self.godot_log, stderr=subprocess.STDOUT)
        self.srv.settimeout(60)
        try:
            self.conn, _ = self.srv.accept()
            self.log(f'Godot 창 연결 (실행 후 {time.time() - self.t_launch:.1f} s)')
        except socket.timeout:
            self.proc.kill()
            raise RuntimeError('Godot 가 60 s 안에 접속하지 않음')
        self.conn.setblocking(True)                  # 송신은 막힘(큰 점군도 끊기지 않게), 수신은 MSG_DONTWAIT
        self.rx = bytearray()
        self.alive = True
        self.t_wall0 = self.t_sim0 = None
        self.rtf = 1.0

    def send(self, msg, arrays=None):
        if not self.alive:
            return
        try:
            self.conn.sendall(pack(msg, arrays))
        except (BrokenPipeError, ConnectionResetError, OSError) as e:
            self.log(f'Godot 송신 실패 ({msg.get("type")}): {e}')
            self.alive = False

    def poll(self):
        out = []
        if not self.alive:
            return out
        try:
            while True:
                data = self.conn.recv(1 << 16, socket.MSG_DONTWAIT)
                if not data:
                    self.log('Godot 연결 끊김')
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
                out.append(json.loads(self.rx[off + 8:off + 8 + jl].decode()))
            except ValueError:
                pass
            off += 8 + jl + bl
        if off:
            del self.rx[:off]
        if self.proc.poll() is not None:
            if self.alive:
                self.log(f'Godot 종료 (코드 {self.proc.returncode})')
            self.alive = False
        return out

    def pace(self, t_sim):
        """시뮬 시각 t_sim 의 벽시계까지 기다리며 메시지를 모은다."""
        msgs = []
        if self.t_wall0 is None:
            self.t_wall0, self.t_sim0 = time.time(), t_sim
        while True:
            msgs += self.poll()
            dt = self.t_wall0 + (t_sim - self.t_sim0) / self.rtf - time.time()
            if dt <= 0 or not self.alive:
                break
            time.sleep(min(dt, 0.004))
        return msgs

    def reset_pace(self):
        self.t_wall0 = None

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


class Backend:
    p2 = None
    _learner = None

    def __init__(self, args):
        self.args = args
        self.cond = copy.deepcopy(DEFAULT_COND)
        self.test = default_test()
        self.view = dict(US.VIEW_DEFAULT)
        self.mode_sel = 'dev'
        self.regress_ros = False
        self._load_settings()
        if args.get('mode') in ('dev', 'test', 'regress'):
            self.mode_sel = args['mode']
        if args.get('no_ros'):
            self.cond['ros']['enabled'] = False
        self.mode = self.prev_mode = None
        self.applied = None
        self.engine = self.seq = self.link = self.stack = self.session = None
        self.test_result = None
        self.result_new = False
        self.regress = None
        self.regress_sel = {}
        self.building = False
        self.build_stage = (0, 5)
        self.paused = False
        self.rtf = 1.0
        self.rtf_meas = 1.0
        self.undo = None
        self.frame_ms = 0.0
        self.fps_godot = 0.0
        self.keeper_manual = 0.0
        self.logs = []
        self.pending_logs = []
        self._sc_cache = {}
        self.ros_domain = os.environ.get('ROS_DOMAIN_ID', '0')
        try:
            import rclpy  # noqa: F401
            self.ros_available = True
        except ImportError:
            self.ros_available = False
        self._rclpy_init = False
        self.dirty = {'values': True, 'mode': True, 'ui': True}
        self._t_mode = self._t_info = self._t_state = 0.0
        self._rtf_t = None
        if args.get('scenario'):
            self.load_scenario_yaml(args['scenario'])
        extra = []
        for k in ('shot', 'shot-delay', 'shot-tab', 'shot-help', 'view', 'selftest', 'max-fps'):
            v = args.get(k.replace('-', '_'))
            if v in (None, False, ''):
                continue
            if k in ('shot', 'selftest'):
                v = os.path.abspath(str(v))
            extra.append(f'--{k}={v}')
        w = tuple(int(v) for v in str(args.get('window', '1500x900')).split('x'))
        self.gl = GodotLink(window=w, extra_args=extra, log=self.log)
        self.gl.send({'type': 'hello', 'version': __version__, 'ros_domain': self.ros_domain,
                      'fonts': {'Medium': os.path.join(FONT_DIR, 'Pretendard-Medium.otf'), 'Bold': os.path.join(FONT_DIR, 'Pretendard-Bold.otf')},
                      'icons': os.path.join(FONT_DIR, 'Font_Awesome_6_Free-Solid-900.otf')})
        if args.get('train_p2') or args.get('eval_p2'):
            self.start_p2(bool(args.get('eval_p2')))
        elif args.get('mode') in ('dev', 'test'):
            self.start_mode(args['mode'])

    # ------------------------------------------------------------ 설정
    def _settings_path(self):
        os.makedirs(USER_DIR, exist_ok=True)
        return os.path.join(USER_DIR, 'app.json')

    def _load_settings(self):
        try:
            d = json.load(open(self._settings_path()))
        except (OSError, ValueError):
            return
        scene = (d.get('cond') or {}).get('scene', {})
        # Only migrate the old rectangular defaults, keeping custom dimensions.
        if 'body_front_x' not in scene and (scene.get('body_width'), scene.get('body_length')) == (.55, 2.30):
            del scene['body_width'], scene['body_length']
        if ('panel_version' not in d and scene.get('body_depth') == .20
                and scene.get('body_front_x') == .10 and scene.get('body_width') == .56
                and scene.get('body_length') == 2.290046):
            scene.pop('body_depth')
        self.cond = merge_cond(DEFAULT_COND, d.get('cond'))
        if isinstance(d.get('test'), dict):
            self.test.update(d['test'])
        if isinstance(d.get('view'), dict):
            self.view.update({k: v for k, v in d['view'].items() if k in US.VIEW_DEFAULT or k in US.VIEW_LISTS})
        self.mode_sel = d.get('mode_sel', self.mode_sel) if d.get('mode_sel') in ('dev', 'test', 'regress') else self.mode_sel
        self.regress_ros = bool(d.get('regress_ros', False))

    def _save_settings(self):
        if self.p2 is not None:
            return
        try:
            json.dump(dict(panel_version=1, cond=self.cond, test=self.test, view=self.view, mode_sel=self.mode_sel, regress_ros=self.regress_ros),
                      open(self._settings_path(), 'w'), ensure_ascii=False, indent=1)
        except OSError:
            pass

    def log(self, msg):
        line = f'{time.strftime("%H:%M:%S")} {msg}'
        print(line, flush=True)
        self.logs.append(line)
        if self.p2 is not None and len(self.logs) > 2000:
            del self.logs[:1000]
        self.pending_logs.append(line)

    def toast(self, text, kind='info', undo=False):
        self.gl.send({'type': 'toast', 'text': text, 'kind': kind, 'undo': undo})

    # ------------------------------------------------------------ 조건 변경
    def changes(self):
        if self.applied is None or self.mode not in ('dev', 'test'):
            return []
        out = []
        for g, d in self.cond.items():
            a = self.applied.get(g, {})
            for k, v in d.items():
                if g in LIVE_GROUPS or (g, k) in LIVE_KEYS:
                    continue
                if not same(a.get(k), v):
                    out.append((g, k))
        return out

    def revert(self):
        for g, k in self.changes():
            self.cond[g][k] = copy.deepcopy(self.applied[g][k])
        self.dirty['values'] = self.dirty['mode'] = True

    def apply_overrides(self, ov, reset=False):
        if reset:
            self.cond = copy.deepcopy(DEFAULT_COND)
        self.cond = merge_cond(self.cond, ov)
        self.dirty['values'] = self.dirty['mode'] = True

    def load_scenario_yaml(self, path):
        d = yaml.safe_load(open(path)) or {}
        self.apply_overrides(d.get('cond') or {})
        if 'criteria' in d:
            self.test['criteria'] = dict(d['criteria'])
        if d.get('shots'):
            self.test['n'] = len(d['shots'])
            self.cond['shot']['n'] = len(d['shots'])
        if d.get('name'):
            self.test['name'] = str(d['name'])
        if d.get('description'):
            self.test['description'] = str(d['description'])
        if 'faults' in d:
            self.test['faults'] = list(d['faults'])
        self.log(f'시나리오 불러옴: {os.path.basename(path)}')
        self.dirty['values'] = self.dirty['mode'] = self.dirty['ui'] = True

    def scenario_info(self, f):
        mt = os.path.getmtime(f)
        if f not in self._sc_cache or self._sc_cache[f][0] != mt:
            try:
                d = yaml.safe_load(open(f)) or {}
            except Exception:       # noqa: BLE001
                d = {}
            n = len(d['shots']) if d.get('shots') else (d.get('cond') or {}).get('shot', {}).get('n')
            self._sc_cache[f] = (mt, dict(name=d.get('name'), description=d.get('description'), n=n))
        return self._sc_cache[f][1]

    # ------------------------------------------------------------ 모드
    def start_p2(self, evaluate):
        if self.regress is not None and self.regress.running:
            self.toast('회귀 실행이 끝나면 시작하세요', 'warn')
            return
        try:
            from rl.p2 import Trainer, condition
            trainer = Trainer(model_dir(), evaluate)
        except Exception as exc:
            self.log(f'연속 지령 시작 실패 · {exc}')
            self.toast(f'연속 지령 시작 실패 · {exc}', 'error')
            return
        if self.session is not None and not self.session.done:
            self.finish_test('연속 지령 모드 전환', show=False)
        self.stack_stop()
        self._normal = (self.cond, self.view, self.mode_sel, self.rtf)
        self.p2 = trainer
        self._learner = None if evaluate else trainer
        self._checks = []
        selected_response = self.cond['sensor'].get('ball_response', 'auto')
        self.cond = condition(trainer.seed)
        self.cond['sensor']['ball_response'] = selected_response
        self.view = dict(self.view, onboarded=True, zones=True, zone_fill=True, body=True, favorites=[])
        self.mode, self.mode_sel, self.prev_mode = 'p2', 'dev', None
        self.paused = False
        self.dirty.update(ui=True, values=True, mode=True)
        self.rebuild()
        self.log(f'연속 지령 {"평가" if evaluate else "학습"} · 누적 {trainer.total}슛 · {trainer.root}')

    def _after_p2_shot(self):
        """Run fixed validation in the viewer without blocking input or duplicating GPU scenes."""
        if self._learner is None:
            return
        from rl.p2 import Trainer, condition
        from tools.train_early import VALIDATION_SEED, store_validation
        from tools.train_monitor import INTERVAL, VALIDATION_SHOTS, history, plateau
        from tools.eval_early import live_row, live_summary

        learner = self._learner
        if self.p2 is learner:
            if learner.total % INTERVAL:
                return
            learner.save()
            self.p2 = Trainer(learner.root, evaluate=True, write_log=False)
            self._checks = []
            self.cond = condition(VALIDATION_SEED)
            self.log(f'가상 모터 고정 검증 시작 · {VALIDATION_SHOTS}슛')
        else:
            self._checks.append(live_row(self.p2, self.seq.rec))
            if len(self._checks) < VALIDATION_SHOTS:
                return
            stats = live_summary(self._checks, VALIDATION_SEED, self._validation_protocol)
            store_validation(learner, stats, self._checks)
            result = plateau(history(learner.root/'validation.jsonl'))
            self.log(f"검증 첫 정답 {stats['accuracy']:.1%} · 보상 {stats['mean_reward']:+.2f} · 개선 정체 {result['stale']}/{result['patience']}회")
            if result['converged']:
                self.stop_p2()
                self.toast('검증 성능이 안정되어 학습을 저장하고 종료했습니다.', 'ok')
                return
            self.p2.close()
            self.p2 = learner
            learner.finished_id = None
            learner.seed = int(np.random.default_rng().integers(1, 2**30))
            self.cond = condition(learner.seed)
        self.dirty['ui'] = True
        self._rtf_t = None
        self.rebuild()

    def stop_p2(self):
        self.p2.close()
        if self._learner is not None and self._learner is not self.p2:
            self._learner.close()
        self._learner = None
        self.p2 = None
        self._teardown_engine()
        self.cond, self.view, self.mode_sel, speed = self._normal
        self.mode = self.prev_mode = self.applied = None
        self._rtf_t = None
        self.set_rtf(speed)
        self.dirty.update(ui=True, values=True, mode=True)

    def start_mode(self, mode):
        if self.session is not None and not self.session.done:
            self.finish_test('모드 변경', show=False)
        prev = self.mode or self.prev_mode
        self.mode = self.mode_sel = mode
        self.prev_mode = None
        self._save_settings()
        self.dirty['ui'] = self.dirty['mode'] = self.dirty['values'] = True
        if mode == 'regress':
            self.set_paused(True)
            return
        need = prev != mode or self.applied is None or bool(self.changes()) or self.engine is None or mode == 'test'
        if need:
            self.set_paused(False)
            self.rebuild()
        else:
            self.set_paused(False)

    def go_home(self):
        self.prev_mode = self.mode
        self.mode = None
        self.set_paused(True)
        self.dirty['mode'] = True

    def _stage(self, i, n=5):
        self.build_stage = (i, n)
        self.gl.send(US.mode_state(self))

    def rebuild(self):
        self.building = True
        self.dirty['mode'] = True
        self._teardown_engine()
        if self.cond['shot']['rand_seed']:
            self.cond['shot']['seed'] = int(np.random.default_rng().integers(1, 2 ** 31 - 1))
        self._stage(0)
        tb = [time.perf_counter()]
        seed = int(self.cond['shot']['seed'])
        self.engine = make_engine(self.cond, seed=seed)
        tb.append(time.perf_counter())
        self._stage(1)
        self.seq = ShotSequencer(self.engine, self.cond, np.random.default_rng(seed), log=self.log,
                                  prediction_only=self.p2 is not None)
        self.keeper_manual = 0.0
        self._stage(2)
        if self.cond['ros']['enabled'] and self.ros_available:
            try:
                import rclpy
                from .roslink import RosLink
                if not self._rclpy_init:
                    rclpy.init()
                    self._rclpy_init = True
                self.link = RosLink(self.engine, self.seq, rate_scale=self.rtf, difop=self.cond['ros']['difop'], log=self.log)
                self.link.node.set_paused(self.paused)
                self.seq.ros_ok = True
                self.seq.met.ros = True
                self.seq.events = self.link.events
                self._sync_disabled()
                if self.cond['ros']['stack'] and (self.stack is None or not self.stack.running):
                    self.stack_start()
            except Exception as e:      # noqa: BLE001
                self.link = None
                self.log(f'ROS 연결 실패: {e}')
                self.toast(f'ROS 연결 실패: {e}', 'error')
        elif self.cond['ros']['enabled'] and not self.ros_available:
            self.log('rclpy 없음 → ROS 발행 없이 실행')
        self._stage(3)
        tb.append(time.perf_counter())
        out_dir = os.path.join(RESULTS, 'experiments', '기구', 'godot_scene')
        scene_json = export_scene(self.engine.scene, {k: s.T_bs for k, s in self.engine.sensors.items()}, out_dir)
        tb.append(time.perf_counter())
        self.log(f'준비 시간: 엔진 {tb[1] - tb[0]:.2f} s · ROS {tb[2] - tb[1]:.2f} s · 장면 내보내기 {tb[3] - tb[2]:.2f} s')
        self._stage(4)
        self.gl.send({'type': 'world', 'scene': scene_json, 'seq': int(time.time() * 1000) % 1000000000})
        self.applied = copy.deepcopy(self.cond)
        self.building = False
        self.gl.reset_pace()
        self.test_result = self.test_result       # 지난 결과는 유지
        if self.mode == 'test':
            self.session = TestSession(self.seq, self.cond, self.test, log=self.log, ros=self.link is not None)
            self.log(f'시험 시작: {self.test.get("name")} · 슛 {self.session.n}회')
        else:
            self.session = None
            if self.cond['shot']['auto']:
                if self.p2 is not None and self._learner is not None and self.p2.evaluate:
                    from tools.eval_early import prepare_validation
                    from tools.train_monitor import VALIDATION_SHOTS
                    self._validation_protocol = prepare_validation(self.seq, seed, VALIDATION_SHOTS)
                    self.seq.start_series(VALIDATION_SHOTS)
                else:
                    self.seq.start_series(None)
        self.dirty['mode'] = self.dirty['values'] = True
        self.log(f'장면·센서 준비 (시드 {seed}, 키퍼 {self.seq.effective_source()}, ROS {"켬" if self.link else "끔"})')

    def _teardown_engine(self):
        if self.link is not None:
            self.link.close()
            self.link = None
        if self.engine is not None:
            self.engine.destroy()
            self.engine = None
        self.seq = None

    def _sync_disabled(self):
        if self.link is not None:
            self.link.disabled = {k for k in ('lidar1', 'lidar2') if not self.cond['sensor'][k]}

    def restart(self):
        if self.mode == 'test' and self.session is not None and not self.session.done:
            self.finish_test('이 조건으로 재시작', show=False)
        self.rebuild()

    def finish_test(self, reason, show=True):
        s = self.session
        if s is None or s.done:
            return
        self.test_result = s.finish(reason)
        self.result_new = show
        self.dirty['mode'] = True
        if show:
            self.set_paused(True)
            self.toast(('PASS' if self.test_result['ok'] else 'FAIL') + ' · ' + reason, 'ok' if self.test_result['ok'] else 'error')

    # ------------------------------------------------------------ 실기 스택
    def stack_start(self):
        from .stack import StackProc
        if self.stack is not None and self.stack.running:
            self.toast('실기 스택이 이미 실행 중', 'warn')
            return
        try:
            self.stack = StackProc(publish_mode=self.cond['ros']['publish_mode'], log=self.log)
            self.toast('실기 스택 시작 (준비까지 10 초쯤)', 'info')
        except Exception as e:      # noqa: BLE001
            self.toast(f'스택 실행 실패: {e}', 'error')

    def stack_stop(self):
        if self.stack is not None:
            self.stack.stop()
            self.stack = None

    def stack_lines(self):
        if self.link is None:
            return ['ROS 발행 꺼짐 (ROS 탭에서 켜고 적용)'] if not self.cond['ros']['enabled'] else ['ROS 연결 없음']
        st = self.link.status
        l1 = f'타이밍 모니터 {st["timing"] or "-"}' + (f' ({", ".join(st["timing_reasons"])})' if st['timing_reasons'] else '')
        l2 = f'인지 {st["perception"] or "-"} {st["perception_track"]} · 목표각 {st["target_n"]}건 · 기록점 {st["record_n"]} · P1 {st["ready_n"]}'
        m = st['mlp']
        l3 = (f'MLP 구역 {m.get("output_section")} · 명령 {m.get("command_angle")} · {m.get("reason", "")}' if m else 'MLP 상태 없음')
        lines = [l1, l2, l3]
        if self.stack is not None:
            s = self.stack.state
            lines.append(f'스택 {"실행 중" if self.stack.running else "종료됨"} · 노드 {s["nodes"]} · MLP {s["mlp"] or "-"} · 레코더 {"준비" if s["recorder"] else "-"}'
                         + (f' · 오류: {s["error"]}' if s['error'] else ''))
        return lines

    def results_lines(self):
        r = self.test_result
        if r is None:
            return ['아직 시험 결과 없음']
        return [f'최근: {r["scenario"]["name"]} — {"PASS" if r["ok"] else "FAIL"}', r['dir']]

    # ------------------------------------------------------------ Godot 메시지
    def handle(self, m):
        t = m.get('type')
        if self.p2 is not None:
            if t == 'keeper' or (t == 'set' and not str(m.get('k', '')).startswith('view.')):
                return
        if t == 'set':
            self.on_set(str(m.get('k', '')), m.get('v'))
        elif t == 'action':
            self.on_action(str(m.get('name', '')), m.get('arg'))
        elif t == 'pause':
            self.set_paused(bool(m.get('value', not self.paused)))
        elif t == 'rtf':
            self.set_rtf(float(m.get('value', 1.0)))
        elif t == 'keeper':
            if self.seq is None:
                return
            if 'value' in m:
                self.keeper_manual = float(m['value'])
            else:
                lim = float(self.cond['keeper']['limit'])
                self.keeper_manual = float(np.clip(self.keeper_manual + float(m.get('delta', 0.0)), -lim, lim))
            self.seq.manual(self.keeper_manual)
        elif t == 'perf':
            self.fps_godot = float(m.get('fps', 0.0))
        elif t == 'cmd':                                  # 예전 뷰어 호환
            a = m.get('action')
            if a in ('place', 'kick', 'reset', 'abort'):
                self.on_action(a)
            elif a == 'pause':
                self.set_paused(not self.paused)
            elif a == 'rtf':
                self.set_rtf(self.rtf * float(m.get('value', 1.0)))
            elif a == 'keeper':
                self.handle(dict(m, type='keeper'))
            elif a == 'quit':
                self.gl.alive = False
        elif t == 'quit':
            self.gl.alive = False

    def set_paused(self, on):
        self.paused = bool(on)
        if self.link is not None:
            self.link.node.set_paused(self.paused)
        self._rtf_t = None
        if not on:
            self.gl.reset_pace()

    def set_rtf(self, v):
        if not np.isfinite(float(v)):
            raise ValueError('rate scale must be finite')
        self.rtf = float(np.clip(v, 0.1, 8.0))
        self.gl.rtf = self.rtf
        self.gl.reset_pace()
        if self.link is not None:
            self.link.node.rate_scale = self.rtf
        if self.session is not None and not self.session.done:
            self.session.rtf_changed(self.rtf)
        self.dirty['mode'] = True

    def on_set(self, k, v):
        kind = US.set_value(self, k, v)
        if kind is None:
            return
        self._save_settings()
        if kind in ('cond', 'live', 'test'):
            self.dirty['mode'] = True
            if k in ('sensor.lidar1', 'sensor.lidar2'):
                self._sync_disabled()
            if k == 'keeper.source' and self.seq is not None:
                self.seq.source = self.cond['keeper']['source']
            if k == 'shot.auto' and self.seq is not None and self.mode == 'dev':
                if self.cond['shot']['auto']:
                    self.seq.start_series(None)
                else:
                    self.seq.auto = False
            if k.startswith('test.faults') or k.startswith('test.crit_on'):
                self.dirty['ui'] = True
                self.dirty['values'] = True

    def on_action(self, name, arg=None):
        self.log(f'동작 {name} {arg if arg is not None else ""}'.rstrip())
        if self.p2 is not None:
            if name == 'home':
                training = self._learner is not None
                self.stop_p2()
                self.toast('완료한 슛까지 학습 저장' if training else '평가 종료', 'ok')
            return
        if name in ('train_p2', 'eval_p2'):
            self.start_p2(name == 'eval_p2')
        elif name == 'home':
            self.go_home()
        elif name == 'select_mode':
            self.mode_sel = str(arg)
            self._save_settings()
            self.dirty['mode'] = self.dirty['ui'] = True
        elif name == 'back':
            if self.prev_mode is not None:
                self.mode, self.prev_mode = self.prev_mode, None
                self.set_paused(False)
                self.dirty['mode'] = True
        elif name == 'start':
            self.start_mode(self.mode_sel)
        elif name == 'restart':
            self.restart()
        elif name == 'revert':
            self.revert()
        elif name == 'defaults':
            self.apply_overrides({}, reset=True)
            self.test = default_test()
            self.toast('기본값으로 되돌림', 'info')
        elif name == 'preset':
            n, d, ov = PRESETS[int(arg)]
            self.undo = copy.deepcopy(self.cond)
            self.apply_overrides(ov)
            self.toast(f'프리셋 적용: {n}', 'ok', undo=True)
        elif name == 'quick':
            n, ov = US.QUICK[int(arg)]
            self.undo = copy.deepcopy(self.cond)
            self.apply_overrides(ov)
            self.toast(f'빠른 프리셋: {n} (다음 슛부터 · 재시작 항목은 적용 필요)', 'ok', undo=True)
        elif name == 'undo':
            if self.undo is not None:
                self.cond = self.undo
                self.undo = None
                self.dirty['values'] = self.dirty['mode'] = True
                self.toast('되돌림', 'info')
        elif name == 'load_yaml':
            try:
                self.load_scenario_yaml(str(arg))
                self.toast(f'불러옴: {os.path.basename(str(arg))}', 'ok')
            except Exception as e:      # noqa: BLE001
                self.toast(f'불러오기 실패: {e}', 'error')
        elif name == 'reset_key':
            g, _, k = str(arg).partition('.')
            if g in DEFAULT_COND and k in DEFAULT_COND[g]:
                self.cond[g][k] = copy.deepcopy(DEFAULT_COND[g][k])
                self.dirty['values'] = self.dirty['mode'] = True
        elif name == 'fav_toggle':
            favs = list(self.view.get('favorites', []))
            if arg in favs:
                favs.remove(arg)
            else:
                favs.append(arg)
            self.view['favorites'] = favs
            self._save_settings()
            self.dirty['values'] = True
        elif name == 'onboarded':
            self.view['onboarded'] = True
            self._save_settings()
            self.dirty['values'] = True
        elif name == 'onboarding':
            self.view['onboarded'] = False
            self.dirty['values'] = True
        elif name == 'finish_test':
            self.finish_test('사용자 종료')
            self.set_paused(True)
        elif name == 'save_regression':
            if self.test_result is not None:
                p = save_regression(self.test_result['scenario'])
                self.toast(f'회귀 시나리오 저장: {os.path.basename(p)}', 'ok')
                self.log(f'회귀 시나리오 저장 → {p}')
        elif name == 'open':
            subprocess.Popen(['xdg-open', str(arg)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif name == 'open_results':
            subprocess.Popen(['xdg-open', RESULTS], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif name == 'open_scenarios':
            subprocess.Popen(['xdg-open', scenario_dirs()[0]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif name == 'regress_toggle':
            self.regress_sel[str(arg)] = not self.regress_sel.get(str(arg), True)
            self.dirty['mode'] = True
        elif name in ('regress_all', 'regress_none'):
            from .session import list_scenarios
            for f in list_scenarios():
                self.regress_sel[f] = name == 'regress_all'
            self.dirty['mode'] = True
        elif name == 'regress_run':
            from .session import list_scenarios, is_regress_yaml
            files = [f for f in list_scenarios() if is_regress_yaml(f) and self.regress_sel.get(f, True)]
            if files:
                self.regress = RegressRun(files, ros=self.regress_ros and self.ros_available, log=self.log)
                self.toast(f'회귀 실행 {len(files)}개', 'info')
            self.dirty['mode'] = True
        elif name == 'regress_stop':
            if self.regress is not None:
                self.regress.stop()
        elif name == 'fault_add':
            self.test.setdefault('faults', []).append({'sensor': 'lidar1', 't0': 2, 't1': 4})
            self.dirty['ui'] = self.dirty['values'] = self.dirty['mode'] = True
        elif name == 'fault_del':
            fl = self.test.get('faults') or []
            if 0 <= int(arg) < len(fl):
                fl.pop(int(arg))
            self.dirty['ui'] = self.dirty['values'] = self.dirty['mode'] = True
        elif name == 'stack_start':
            self.stack_start()
        elif name == 'stack_stop':
            self.stack_stop()
        elif name == 'place':
            if self.seq is not None:
                self.seq.place()
        elif name == 'kick':
            if self.seq is not None:
                self.seq.kick()
        elif name in ('abort', 'reset'):
            if self.seq is not None:
                self.seq.abort()
                self.seq.auto = bool(self.cond['shot']['auto']) and self.mode == 'dev'
                self.keeper_manual = 0.0
                self.log('공 치움 (키퍼는 실기 사이클대로 2 s 뒤 0° 복귀)')
        elif name == 'series':
            if self.seq is not None:
                if self.seq.auto:
                    self.seq.auto = False
                    self.toast('자동 연속 슛 중지', 'info')
                else:
                    self.seq.start_series(None)
                    self.toast('자동 연속 슛 시작', 'ok')
        self._save_settings()

    # ------------------------------------------------------------ 상태 전송
    LABEL_COL = np.array([[.5, .5, .5], [.45, .45, .42], [.6, .6, .65], [.75, .78, .85], [1, 1, 1], [.3, .5, 1], [1, .25, .25],
                          [.8, .6, .2], [1, .45, .9]], np.float32)          # client.gd LABEL_COL 과 같게
    LIDAR_COL = {'lidar1': (0.35, 0.85, 1.0), 'lidar2': (1.0, 0.75, 0.3)}

    def send_pc(self, key, fr):
        """점군 → Godot MultiMesh 버퍼(인스턴스당 12 float 변환 + 4 float 색). 색은 여기서 정해 GDScript 루프를 없앤다."""
        s = self.engine.sensors[key]
        hit = fr.hit
        n = int(hit.sum())
        if n == 0:
            self.gl.send({'type': 'pc', 'name': key, 'n': 0, 'ball_pts': 0})
            return
        xyz_b = fr.xyz[hit] @ s.T_bs[:3, :3].T + s.T_bs[:3, 3]
        xyz_g = to_g(xyz_b).astype(np.float32)
        inten = np.clip(np.nan_to_num(fr.intensity[hit], nan=20.0), 0, 255).astype(np.float32)
        lab = fr.entity[hit].astype(np.int64)
        mode = int(self.view.get('point_color', 0))
        base = np.array(self.LIDAR_COL[key], np.float32)
        if mode == 2:
            col = self.LABEL_COL[np.clip(lab, 0, 8)]
        elif mode == 1:
            col = np.tile(base, (n, 1))
        else:
            v = np.clip(inten / 120.0, 0.15, 1.0)[:, None]
            col = base * v + 0.1 * (1.0 - v)
        if self.view.get('ball_pts', True):
            col = col.copy()
            col[lab == 6] = (1.0, 0.2, 0.2)
        buf = np.zeros((n, 16), np.float32)
        buf[:, 0] = buf[:, 5] = buf[:, 10] = 1.0
        buf[:, 3], buf[:, 7], buf[:, 11] = xyz_g[:, 0], xyz_g[:, 1], xyz_g[:, 2]
        buf[:, 12:15] = col
        buf[:, 15] = 1.0
        self.gl.send({'type': 'pc', 'name': key, 'n': n, 'ball_pts': int((lab == 6).sum()), 't': fr.t_start}, {'buf': buf})

    def send_state(self):
        eng, seq = self.engine, self.seq
        if eng is None:
            return
        sc = eng.scene
        st = {'type': 'state', 't': eng.t, 'paused': self.paused, 'rtf': self.rtf, 'rtf_meas': self.rtf_meas,
              'keeper_deg': float(sc.keeper_angle), 'keeper_target': float(eng.keeper.target), 'T_body': xform_g(sc.T_body),
              'ball_visible': eng.ball is not None or seq.placed is not None, 'ros': self.link is not None,
              'frame_ms': self.frame_ms, 'shot': seq.status(), 'mode': self.mode}
        pos = None
        if eng.ball is not None:
            pos = eng.ball.pos_at(eng.t)
            st['ball_speed'] = float(np.linalg.norm(eng.ball.vel))
        elif seq.placed is not None:
            pos = seq.placed
            st['ball_speed'] = 0.0
        if pos is not None:
            st['ball'] = to_g(pos).tolist()
            st['ball_ros'] = [float(x) for x in pos]
        sh = st['shot'].get('shot')
        if sh and sh.get('cross'):
            st['cross'] = to_g(sh['cross']).tolist()
        if self.p2 is not None:
            status = st['p2'] = self.p2.status()
            status['validating'] = self._learner is not None and self.p2.evaluate
            status['rewards'] = [r['reward'] for r in self.p2.recent]
            if sh:
                # Preserve every command, including repeats, until the next placement.
                if status['last'] and self.p2.finished_id == sh['id']:
                    last = status['last']
                    status.update(current=last['zone'], commands=last['commands'],
                                  current_outcome=last['outcome'], showing_last=True)
                sh['zone_cmd'] = status['current']
        else:
            res = seq.met.result(eng.t)
            st['counts'] = dict(n=res['n_shots'], blocked=res['blocked'], zone_ok=res['zone_ok'], p1=res['p1_ready'], cmd=res['cmd_shots'])
        if self.link is not None:
            ls = self.link.status
            st['stack'] = dict(timing=ls['timing'], perception=ls['perception'], track=ls['perception_track'],
                               mlp=(ls['mlp'] or {}).get('output_section'), mlp_reason=(ls['mlp'] or {}).get('reason'),
                               mlp_age=round(time.time() - ls['mlp_t'], 1) if ls['mlp_t'] else None, target_n=ls['target_n'],
                               ready=seq.ready_seen, record_n=ls['record_n'],
                               proc=(self.stack.running if self.stack is not None else None))
        if self.session is not None:
            st['session'] = dict(n=self.session.n, done=self.session.done, progress=self.session.progress())
        arrays = {}
        if seq.trail:
            arrays['trail'] = to_g(np.array(seq.trail)).astype(np.float32)
        ks = getattr(sc, 'kicker_seg', None)
        if ks is not None and eng.kicker is not None:
            a = np.concatenate([to_g(ks[:, 0]), to_g(ks[:, 1]), eng.kicker.radius[:, None]], axis=1)
            arrays['kicker'] = a.astype(np.float32)
            names = eng.kicker.clip.names
            head = ks[names.index('head'), 1] if 'head' in names else ks[:, 1].max(axis=0)
            st['kicker_head'] = to_g(head).tolist()
            fwd = eng.kicker.R @ np.array([1.0, 0.0, 0.0])
            st['kicker_fwd'] = to_g(fwd).tolist()
        self.gl.send(st, arrays or None)

    def send_periodic(self, force=False):
        now = time.time()
        if self.dirty['ui'] or force:
            self.dirty['ui'] = False
            self.gl.send({'type': 'ui', 'tabs': US.tabs(self, self.mode or self.mode_sel), 'start_tabs': US.tabs(self, self.mode_sel, start=True)})
            self.dirty['values'] = True
        if self.dirty['values'] or force:
            self.dirty['values'] = False
            self.gl.send({'type': 'values', 'values': US.values(self)})
        if self.dirty['mode'] or now - self._t_mode > 0.5 or force:
            self.dirty['mode'] = False
            self._t_mode = now
            self.gl.send(US.mode_state(self))
        if now - self._t_info > 1.0 or force:
            self._t_info = now
            self.gl.send({'type': 'info', 'info': US.info(self)})
        if self.pending_logs:
            self.gl.send({'type': 'log', 'lines': self.pending_logs})
            self.pending_logs = []

    # ------------------------------------------------------------ 루프
    def run(self):
        self.send_periodic(force=True)
        if not self.view.get('onboarded', False):
            pass
        last_state = 0.0
        try:
            while self.gl.alive:
                running = self.mode in ('dev', 'test', 'p2') and self.engine is not None and not self.paused and not self.building
                if running:
                    t0 = time.perf_counter()
                    key, fr = self.engine.step_to_next_frame()
                    self.frame_ms = 0.9 * self.frame_ms + 0.1 * (time.perf_counter() - t0) * 1e3 if self.frame_ms else (time.perf_counter() - t0) * 1e3
                    if self.link is not None:
                        self.link.on_frame(key, fr)
                        msgs = self.gl.poll()
                    else:
                        msgs = self.gl.pace(fr.t_start + self.engine.sensors[key].p.frame_period)
                    self.seq.on_frame(key, fr)
                    if self.p2 is not None:
                        previous_shots = self.p2.count
                        self.p2.frame(self.seq, key, fr)
                    self.seq.tick()
                    if self.view.get('lidar1' if key == 'lidar1' else 'lidar2', True):
                        self.send_pc(key, fr)
                    self.send_state()
                    self._measure_rtf()
                    if self.p2 is not None and self.p2.count != previous_shots:
                        self._after_p2_shot()
                    if self.session is not None and not self.session.done and self.session.complete():
                        self.finish_test('완료')
                else:
                    msgs = self.gl.poll()
                    time.sleep(0.02)
                    if time.time() - last_state > 0.1:
                        last_state = time.time()
                        self.send_state()
                    if self.link is not None:
                        self.link.spin(0.0)
                for m in msgs:
                    self.handle(m)
                self.send_periodic()
        finally:
            self.close()

    def _measure_rtf(self):
        now = time.time()
        if self._rtf_t is None or now - self._rtf_t[0] > 1.0:
            if self._rtf_t is not None:
                self.rtf_meas = (self.engine.t - self._rtf_t[1]) / max(now - self._rtf_t[0], 1e-6)
            self._rtf_t = (now, self.engine.t)

    def close(self):
        if self.p2 is not None:
            self.stop_p2()
        if self.session is not None and not self.session.done:
            self.finish_test('앱 종료', show=False)
        if self.regress is not None:
            self.regress.stop()
        self.stack_stop()
        self._teardown_engine()
        if self._rclpy_init:
            try:
                import rclpy
                rclpy.shutdown()
            except Exception:       # noqa: BLE001
                pass
        self.gl.close()
        self._save_settings()
