import os
from pathlib import Path

import pytest

from tools import rollouts, training_gpu as gpu


def test_measured_gpu_bound(monkeypatch):
    monkeypatch.setattr(rollouts, 'cpu_slots', lambda: 32)
    monkeypatch.setenv('RKSIM_WORKER_MIB', '704')
    monkeypatch.setenv('RKSIM_TESTED_WORKERS', '18')
    monkeypatch.setattr(rollouts.subprocess, 'check_output', lambda *a, **k: '23457')
    assert rollouts.capacity() == 18
    monkeypatch.setattr(rollouts.subprocess, 'check_output', lambda *a, **k: '4120')
    assert rollouts.capacity() == 5


def test_private_mps_cleanup_on_error(monkeypatch):
    calls = []
    monkeypatch.setattr(gpu, '_single_4090', lambda: True)
    monkeypatch.setenv('RKSIM_MPS', '1')
    monkeypatch.setenv('RKSIM_TESTED_WORKERS', '5')
    monkeypatch.delenv('CUDA_MPS_PIPE_DIRECTORY', raising=False)

    def run(command, **kwargs):
        pipe = Path(os.environ['CUDA_MPS_PIPE_DIRECTORY'])
        assert pipe.is_dir()
        calls.append((pipe, command[1:], kwargs.get('input')))

    monkeypatch.setattr(gpu.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='training failed'):
        with gpu.training_gpu(None) as workers:
            assert workers == 8
            assert os.environ['RKSIM_TESTED_WORKERS'] == '32'
            raise RuntimeError('training failed')
    pipe = calls[0][0]
    assert calls == [(pipe, ['-d'], None), (pipe, [], 'quit\n')]
    assert not pipe.exists()
    assert 'CUDA_MPS_PIPE_DIRECTORY' not in os.environ
    assert os.environ['RKSIM_TESTED_WORKERS'] == '5'


def test_mps_unavailable_preserves_explicit_tuning(monkeypatch):
    monkeypatch.setattr(gpu, '_single_4090', lambda: True)
    monkeypatch.setenv('RKSIM_MPS', '1')

    def missing(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr(gpu.subprocess, 'run', missing)
    with gpu.training_gpu(0) as workers:
        assert workers == 0
        assert os.environ['RKSIM_TESTED_WORKERS'] == '8'


def test_external_mps_is_untouched(monkeypatch):
    monkeypatch.setenv('CUDA_MPS_PIPE_DIRECTORY', '/external')
    monkeypatch.setattr(gpu.subprocess, 'run', lambda *a, **k: pytest.fail('external MPS'))
    with gpu.training_gpu(None) as workers:
        assert workers == 0
    assert os.environ['CUDA_MPS_PIPE_DIRECTORY'] == '/external'
