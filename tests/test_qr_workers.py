"""Run without a GPU. Check tuning, replay ordering, reserve, and retries."""
import json
import pytest
pytest.importorskip('torch')
from tools import qr_workers as qr
from tools.train_monitor import render


def test_hardware_limits_and_budget(monkeypatch):
    monkeypatch.setattr(qr.rollouts, 'cpu_slots', lambda: 20)
    monkeypatch.setattr(qr.subprocess, 'check_output', lambda *a, **kw: '3000')
    monkeypatch.setenv('RKSIM_WORKER_MIB', '512')
    monkeypatch.setenv('RKSIM_TESTED_WORKERS', '20')
    monkeypatch.setattr(qr.Path, 'read_text', lambda *a, **kw: 'MemAvailable: 40000000 kB')
    assert qr.max_workers(False)==4 and qr.max_workers(True)==3
    monkeypatch.setattr(qr.subprocess, 'check_output', lambda *a, **kw: '24576')
    assert qr.max_workers(False)==20
    monkeypatch.setattr(qr.subprocess, 'check_output', lambda *a, **kw: '400')
    assert qr.max_workers(True)==1


def simulated(monkeypatch, rates, failures):
    events=[]
    class Pool:
        def __init__(self,n):
            self.n=n
        def close(self):
            events.append(('closed',self.n))
        def run(self,bundle,checkpoint,step,seeds,stop,probe=False,progress=None):
            events.append(('probe' if probe else 'collect', self.n,step,tuple(seeds)))
            if probe:
                result=rates[self.n]
                if isinstance(result,Exception):
                    raise result
                return result
            if failures:
                progress(3)
                raise failures.pop(0)
            return [({'seed':s}, {}) for s in seeds]
    monkeypatch.setattr(qr,'max_workers',lambda validating:max(rates))
    monkeypatch.setattr(qr,'ShotPool',Pool)
    p=qr.ParallelShots('bundle','ckpt',lambda:False,lambda status:None)
    return p,events


def test_auto_tunes_once_per_validation_state(monkeypatch):
    p,events=simulated(monkeypatch,{1:1.,2:2.,3:1.8},[])
    p.configure(0, True)
    assert p.workers==2
    p.configure(1, False)
    p.configure(2, True)
    assert [e[1] for e in events if e[0]=='probe']==[1,2,3]*2
    assert p.batch==8


def test_gpu_failure_reissues_same_batch_without_duplicates(monkeypatch):
    p,events=simulated(monkeypatch,{1:1.,2:2.,3:3.,4:4.},
                       [RuntimeError('CUDA_ERROR_OUT_OF_MEMORY'), qr.rollouts.BrokenProcessPool()])
    p.configure(9,True)
    result=p.collect(9,100)
    assert p.workers==1 and p.reductions==2
    assert [r['seed'] for r,_ in result]==list(range(100,108))
    assert [(n,step,seeds)for k,n,step,seeds in (e for e in events if e[0]=='collect')]==[
        (n,9,tuple(range(100,108))) for n in (4,2,1)]
    assert p.done==0


def test_tuning_failure_and_non_resource_error(monkeypatch):
    p,events=simulated(monkeypatch,{1:1.,2:2.,3:RuntimeError('out of memory')},
                       [RuntimeError('unrelated error')])
    p.configure(0,True)
    assert p.workers==2 and p.limit==2 and p.reductions==1
    with pytest.raises(RuntimeError,match='unrelated'):
        p.collect(0,88)
    assert p.reductions==1


def test_final_worker_exhausted_is_reported(monkeypatch):
    p,_=simulated(monkeypatch,{1:1.},[MemoryError()])
    p.configure(0,False)
    with pytest.raises(MemoryError):
        p.collect(0,101)


def test_monitor_shows_real_counts_and_speed(tmp_path):
    def put(name,data):
        (tmp_path/name).write_text(json.dumps(data))
    put('config.json',dict(source='live_gpu_simulator',batch=8,patience=10,interval=512,validation_shots=240))
    put('status.json',dict(status='training',shots=16,workers=3,validation_at=0,
                           benchmark={'1':.2,'2':.36,'3':.43},reductions=1,
                           shots_per_second=.424,worker_limit=4,collected=4))
    ui=render(tmp_path,120,30)
    assert '학습 3개 + 검증 1개' in ui and '수집 4/8' in ui and '0.424 슛/초' in ui
    assert '병렬 축소 1회' in ui and '최고 3개' in ui
