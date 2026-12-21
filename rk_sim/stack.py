"""실기 스택(launch/sim_stack.launch.py)을 하위 프로세스로 띄우고 로그를 모은다."""
import os
import subprocess
import threading
import time

from .result_paths import results_root

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.environ.get('RKSIM_WS') or os.path.join(os.path.dirname(ROOT), 'Robokeeper_ws')   # AppImage: RKSIM_WS 로 실기 스택 위치 지정


class StackProc:
    def __init__(self, publish_mode='active', infer=True, log=print, out_dir=None):
        self.log = log
        out_dir = out_dir or str(results_root() / 'experiments/stack')
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, 'stack_gui.log')
        setup = os.path.join(WS, 'install', 'setup.bash')
        cmd = (f'source /opt/ros/humble/setup.bash && source {setup} && exec ros2 launch '
               f'{os.path.join(ROOT, "launch", "sim_stack.launch.py")} rviz:=false infer:={"true" if infer else "false"} '
               f'publish_mode:={publish_mode}')
        self.f = open(self.path, 'w')
        self.proc = subprocess.Popen(['bash', '-c', cmd], stdout=self.f, stderr=subprocess.STDOUT, cwd=ROOT,
                                     start_new_session=True)
        self.t0 = time.time()
        self.lines = []
        self.state = dict(nodes=0, mlp=None, recorder=False, error='')
        threading.Thread(target=self._tail, daemon=True).start()
        self.log(f'실기 스택 시작 (pid {self.proc.pid}, publish_mode {publish_mode}) → {self.path}')

    def _tail(self):
        pos = 0
        while self.proc.poll() is None:
            time.sleep(0.5)
            try:
                with open(self.path) as fh:
                    fh.seek(pos)
                    new = fh.read()
                    pos = fh.tell()
            except OSError:
                continue
            for ln in new.splitlines():
                self.lines.append(ln)
                if 'process started with pid' in ln:
                    self.state['nodes'] += 1
                elif 'Angle MLP C++: mode=' in ln:
                    self.state['mlp'] = ln.split('mode=')[-1].strip()
                elif 'recorder GUI ready' in ln:
                    self.state['recorder'] = True
                elif 'process has died' in ln or 'Traceback' in ln:
                    self.state['error'] = ln[-160:]
            if len(self.lines) > 2000:
                self.lines = self.lines[-1000:]

    @property
    def running(self):
        return self.proc.poll() is None

    def stop(self):
        if self.running:
            import signal
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
                self.proc.wait(timeout=8)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.log('실기 스택 종료')
        self.f.close()
