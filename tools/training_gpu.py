"""Private CUDA MPS service for the measured single-4090 headless profile."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import tempfile


def _single_4090():
    if os.environ.get('CUDA_VISIBLE_DEVICES', '0') != '0' or 'CUDA_MPS_PIPE_DIRECTORY' in os.environ:
        return False
    try:
        name = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return False
    return name.strip() == 'NVIDIA GeForce RTX 4090'


@contextmanager
def _settings(**values):
    old = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def training_gpu(workers):
    """Keep explicit --workers 0 tuning and never control a user's MPS service."""
    if workers == 1 or not _single_4090():
        yield workers or 0
        return

    default = 8 if workers is None else workers
    if os.environ.get('RKSIM_MPS', '1') != '0':
        with tempfile.TemporaryDirectory(prefix='rksim-', dir='/tmp') as tmp:
            pipe, log = Path(tmp)/'pipe', Path(tmp)/'log'
            pipe.mkdir(mode=0o700)
            log.mkdir(mode=0o700)
            control = ['nvidia-cuda-mps-control']
            with _settings(CUDA_MPS_PIPE_DIRECTORY=str(pipe), CUDA_MPS_LOG_DIRECTORY=str(log)):
                try:
                    subprocess.run(control + ['-d'], check=True, timeout=10,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f'MPS 시작 실패. 일반 CUDA로 전환합니다. {exc}', flush=True)
                else:
                    try:
                        with _settings(CUDA_MPS_ACTIVE_THREAD_PERCENTAGE='25',
                                       RKSIM_WORKER_MIB='704', RKSIM_TESTED_WORKERS='32',
                                       RKSIM_AUTO_LIMIT='18'):
                            print('RTX 4090 · 전용 MPS · 작업자당 활성 스레드 25%', flush=True)
                            yield default
                    finally:
                        try:
                            subprocess.run(control, input='quit\n', text=True, check=True, timeout=15)
                        except (OSError, subprocess.SubprocessError) as exc:
                            print(f'MPS 종료 확인 필요. {exc}', flush=True)
                        if (log/'server.log').is_file():
                            for line in (log/'server.log').read_text(errors='replace').splitlines():
                                if 'fatal GPU error' in line or 'sticky error' in line:
                                    print(line, flush=True)
                    return

    with _settings(RKSIM_WORKER_MIB='2200', RKSIM_TESTED_WORKERS='8'):
        yield default
