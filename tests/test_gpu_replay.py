import pytest

from tools import rollouts


def test_new_limit_keeps_cpu_and_vram_checks(monkeypatch):
    monkeypatch.setenv('RKSIM_TESTED_WORKERS', '32')
    monkeypatch.setenv('RKSIM_WORKER_MIB', '704')
    monkeypatch.setattr(rollouts, 'cpu_slots', lambda: 48)
    monkeypatch.setattr(rollouts.subprocess, 'check_output', lambda *a, **kw: '23457')
    assert rollouts.capacity() == 32
    monkeypatch.setattr(rollouts, 'cpu_slots', lambda: 26)
    assert rollouts.capacity() == 26
    monkeypatch.setattr(rollouts.subprocess, 'check_output', lambda *a, **kw: '13272')
    assert rollouts.capacity() == 18


def test_address_classifier():
    assert rollouts.gpu_fault(RuntimeError('CUDA_ERROR_ILLEGAL_ADDRESS'))
    assert rollouts.gpu_fault(RuntimeError('RGL error 2: invalid state - unrecoverable error occurred'))
    assert not rollouts.gpu_fault(RuntimeError('Rollout checkpoint differs'))
    assert not rollouts.gpu_fault(RuntimeError('illegal input'))
    assert not rollouts.gpu_fault(ValueError('CUDA_ERROR_ILLEGAL_ADDRESS'))


@pytest.mark.parametrize('repeated', [False, True])
def test_replay_same_group_once(repeated):
    collectors = rollouts.Collectors.__new__(rollouts.Collectors)
    calls = []

    class FakePool:
        def submit(self, job, *args):
            calls.append(args)
            return args

    def wait(jobs, due):
        if repeated or not collectors.recoveries:
            raise RuntimeError('CUDA_ERROR_ILLEGAL_ADDRESS')
        return jobs

    collectors.pool = FakePool()
    collectors.workers = collectors.parallelism = 32
    collectors.recoveries = 0
    collectors.close = lambda: None
    collectors._open = lambda n: setattr(collectors, 'parallelism', n)
    collectors._wait = wait
    args = [('path', 10, 4, 900), ('path', 11, 4, 900)]
    if repeated:
        with pytest.raises(RuntimeError, match='ILLEGAL_ADDRESS'):
            collectors._gather(None, args, lambda: False)
    else:
        assert collectors._gather(None, args, lambda: False) == args
    assert collectors.recoveries == 1
    assert collectors.parallelism == 16
    assert collectors.workers == 32
    assert calls == args + args
