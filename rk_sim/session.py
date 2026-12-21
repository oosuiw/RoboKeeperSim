"""시험 세션(슛 N회 → 결과 저장), 프리셋, 회귀 시나리오 저장·목록, 회귀 실행기(하위 프로세스)."""
import copy
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time

import yaml

from .evaluate import DEFAULT_CRITERIA, SHOT_COLS, judge
from .runner import ROOT, SOURCE_KO
from .result_paths import new_run, results_root

USER_DIR = os.path.join(os.path.expanduser('~'), '.config', 'robokeepersim')
RESULTS = str(results_root())

# 프리셋: 조건 덮어쓰기 (시나리오 YAML 과 같은 형식)
PRESETS = [
    ('기본 (무작위 슛)', '골문 전체 균일 표적 · 10~18 m/s · 바닥 −0.21',
     {'shot': {'fixed': False, 'speed_min': 10.0, 'speed_max': 18.0, 'y_min': -1.25, 'y_max': 1.25, 'h_min': 0.25, 'h_max': 1.8}}),
    ('빠른 슛', '16~22 m/s 상단 구석',
     {'shot': {'fixed': False, 'speed_min': 16.0, 'speed_max': 22.0, 'h_min': 1.0, 'h_max': 1.85}}),
    ('느린 낮은 슛', '8~12 m/s 바닥 근처 (링 0 가림 검증)',
     {'shot': {'fixed': False, 'speed_min': 8.0, 'speed_max': 12.0, 'h_min': 0.15, 'h_max': 0.6}}),
    ('고정 표적 (왼쪽 위)', 'y −0.9, h 0.8, 15 m/s 반복',
     {'shot': {'fixed': True, 'y': -0.9, 'h': 0.8, 'speed': 15.0}}),
    ('이상 타이밍', 'bag 타이밍 모델 끔 (결손·지터 없음)', {'sensor': {'timing': False}}),
    ('실기 스택 폐루프', 'ROS 발행 + 실기 스택 자동 실행(active)', {'ros': {'enabled': True, 'stack': True, 'publish_mode': 'active'}, 'keeper': {'source': 'ros'}}),
]


def default_test():
    return {'name': '시험', 'description': '', 'n': 10, 'criteria': dict(DEFAULT_CRITERIA), 'faults': []}


def scenario_dirs():
    out = []
    for d in (os.path.join(ROOT, 'scenarios'), os.path.join(USER_DIR, 'scenarios')):
        if os.path.isdir(d) and d not in out:
            out.append(d)
    return out


def list_scenarios():
    files = []
    for d in scenario_dirs():
        files += sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.yaml'))
    seen, out = set(), []
    for f in files:
        k = os.path.realpath(f)
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def is_regress_yaml(path):
    """회귀 형식(conditions/criteria 가 있는 것)만 목록에 넣는다. 예전 run_sim 시나리오는 제외."""
    try:
        d = yaml.safe_load(open(path)) or {}
    except Exception:      # noqa: BLE001
        return False
    return 'cond' in d or 'criteria' in d


def safe_name(s):
    s = re.sub(r'[^\w가-힣.-]+', '_', s.strip()) or 'test'
    return s[:60]


class TestSession:
    """시험 1회 = 조건 1세트 + 슛 N회. finish() 가 결과 폴더(experiments/gui/<실행>_<이름>/)를 만든다."""

    def __init__(self, seq, cond, test, log=print, ros=False):
        self.seq, self.cond, self.test, self.log = seq, copy.deepcopy(cond), copy.deepcopy(test), log
        self.met = seq.met
        self.met.ros = ros
        self.rtf_log = []
        self.interventions = 0
        self.started = time.strftime('%Y-%m-%d %H:%M:%S')
        self.done = False
        self.result = None
        self.n = int(test.get('n', 10))
        seq.start_series(self.n)

    @property
    def duration(self):
        return float(self.n)

    def progress(self):
        return self.seq.n_done

    def complete(self):
        return self.seq.n_done >= self.n and self.seq.phase in ('idle', 'wait')

    def rtf_changed(self, rtf):
        self.rtf_log.append((round(self.seq.e.t, 2), rtf))
        self.log(f'[{self.seq.e.t:.1f}s] 배속 {rtf:g}x (리포트에 기록)')

    def resolved_scenario(self):
        shots = [[r['y'], r['h'], r['speed'], r['spin']] for r in self.met.rows()]
        sc = {'name': self.test.get('name', 'gui_test'), 'description': self.test.get('description', '') or f'GUI 시험 ({self.started})',
              'cond': self.cond, 'shots': shots, 'criteria': self.test.get('criteria', {})}
        if self.test.get('faults'):
            sc['faults'] = self.test['faults']
        return sc

    def finish(self, reason, out_root=None):
        if self.done:
            return self.result
        self.done = True
        self.seq.auto = False
        self.seq.n_target = None
        res = self.met.result(self.seq.e.t)
        res['interventions'] = res.get('manual', 0)
        res['rtf_changes'] = len(self.rtf_log)
        rows, ok = judge(res, self.test.get('criteria'))
        complete = self.seq.n_done >= self.n
        name = safe_name(self.test.get('name', 'gui_test'))
        if out_root:
            d = os.path.join(out_root, f'{time.strftime("%Y%m%d_%H%M%S")}_{name}')
            os.makedirs(d, exist_ok=True)
        else:
            d = str(new_run('experiments', 'gui', suffix='_' + name))
        sc = self.resolved_scenario()
        with open(os.path.join(d, 'scenario.yaml'), 'w') as f:
            f.write('# GUI 시험에서 저장된 조건과 실제 슛 표적. 회귀 테스트(tools/run_regress.py)에 그대로 사용 가능\n')
            yaml.safe_dump(sc, f, allow_unicode=True, sort_keys=False)
        with open(os.path.join(d, 'shots.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=SHOT_COLS)
            w.writeheader()
            w.writerows(self.met.rows())
        entry = {'name': sc['name'], 'pass': ok, 'complete': complete, 'end_reason': reason, 'started': self.started,
                 'keeper_source': self.seq.effective_source(), 'metrics': res, 'rtf_changes': self.rtf_log,
                 'criteria': [dict(zip(['criterion', 'expected', 'actual', 'status'], r)) for r in rows], 'shots': self.met.rows()}
        with open(os.path.join(d, 'result.json'), 'w') as f:
            json.dump(entry, f, ensure_ascii=False, indent=1, default=str)
        md = [f'# 시험 결과 — {sc["name"]}', '',
              f'- 판정: **{"PASS" if ok else "FAIL"}**' + ('' if complete else f'  (슛 {self.seq.n_done}/{self.n} 에서 종료 — 참고용)'),
              f'- 종료: {reason} · 시뮬레이션 {res["sim_time_s"]} s / 실제 {res["wall_s"]} s · 시작 {self.started}',
              f'- 키퍼 명령: {SOURCE_KO.get(self.seq.effective_source(), self.seq.effective_source())} · 수동 개입 {res["manual"]}회 · 배속 변경 {len(self.rtf_log)}회', '',
              '| 기준 | 기대 | 실제 | 판정 |', '|---|---|---|---|']
        md += [f'| {k} | {w_} | {"-" if g is None else g} | {s} |' for k, w_, g, s in rows]
        md += ['', '## 지표', '', '| 지표 | 값 |', '|---|---|']
        md += [f'| {k} | {"-" if v is None else v} |' for k, v in res.items()]
        md += ['', '## 슛', '', '| ' + ' | '.join(SHOT_COLS) + ' |', '|' + '---|' * len(SHOT_COLS)]
        md += ['| ' + ' | '.join('-' if r[c] is None else str(r[c]) for c in SHOT_COLS) + ' |' for r in self.met.rows()]
        with open(os.path.join(d, 'report.md'), 'w') as f:
            f.write('\n'.join(md) + '\n')
        self.result = dict(ok=ok, rows=rows, dir=d, metrics=res, complete=complete, reason=reason, scenario=sc)
        self.log(f'시험 종료 ({reason}): {"PASS" if ok else "FAIL"} → {d}')
        return self.result


def save_regression(sc, name=None):
    sc = copy.deepcopy(sc)
    if name:
        sc['name'] = name
    d = os.path.join(ROOT, 'scenarios')
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, safe_name(sc['name']) + '.yaml')
    k = 2
    while os.path.exists(p):
        p = os.path.join(d, f'{safe_name(sc["name"])}_{k}.yaml')
        k += 1
    with open(p, 'w') as f:
        f.write('# GUI 시험에서 저장한 회귀 시나리오. criteria 값은 팀 기준에 맞게 수정\n')
        yaml.safe_dump(sc, f, allow_unicode=True, sort_keys=False)
    return p


class RegressRun:
    """tools/run_regress.py 를 하위 프로세스로 실행하고 진행 상황을 모은다."""

    def __init__(self, files, ros=False, log=print):
        self.files, self.ros, self.log = list(files), ros, log
        self.out = str(new_run('experiments', 'regress'))
        self.lines, self.rows = [], []
        self.report = None
        self.code = None
        cmd = [sys.executable, '-u', os.path.join(ROOT, 'tools', 'run_regress.py'), *self.files, '--out', self.out]
        if ros:
            cmd.append('--ros')
        env = dict(os.environ, PYTHONUNBUFFERED='1')
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=ROOT, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        self.t0 = time.time()

    def _read(self):
        for ln in self.proc.stdout:
            ln = ln.rstrip()
            self.lines.append(ln)
            if ln.startswith('▶ '):
                self.rows.append([ln[2:].split(':')[0], 'RUN', ''])
            elif ln.strip().startswith(('PASS', 'FAIL')) and self.rows:
                st, _, rest = ln.strip().partition(' ')
                self.rows[-1][1:] = [st, rest.strip()]
            elif ln.startswith('리포트:'):
                self.report = ln.split(':', 1)[1].split('→')[0].strip()
        self.code = self.proc.wait()
        self.log(f'회귀 테스트 종료 (코드 {self.code}): {self.report or self.out}')

    @property
    def running(self):
        return self.code is None

    def stop(self):
        if self.running:
            self.proc.terminate()
