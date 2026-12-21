"""Independent RGL scenes, synchronized at every PPO update."""
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import signal
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_EXCEPTION
from concurrent.futures.process import BrokenProcessPool
from threading import BrokenBarrierError

import numpy as np

from rl.p2 import BATCH, Trainer, condition
from rk_sim.runner import make_engine, ShotSequencer


def cpu_slots():
    slots = len(os.sched_getaffinity(0))
    try:
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota != 'max':
            slots = min(slots, int(quota) // int(period))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, slots)


def capacity():
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    try:
        free = int(subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', device],
            text=True, timeout=3).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 1
    # The 4090 headless launcher supplies a conservative budget for its active
    # backend. Standalone callers keep the upstream default on other machines.
    cost = max(1, int(os.environ.get('RKSIM_WORKER_MIB', '1350')))
    slots = cpu_slots()
    limit = int(os.environ.get('RKSIM_TESTED_WORKERS', slots))
    return max(1, min(slots, limit, (free-600)//cost))


def batch_size(workers):
    return max(BATCH, 4 * workers)


def candidates(limit):
    # Always measure the actual ceiling, even on a non-power-of-two machine.
    n = 1
    while n < limit:
        yield n
        n += 1 << max(0, n.bit_length() - 2)
    yield limit


def resource_failure(exc):
    # Some native CUDA failures kill the process without a Python exception.
    if isinstance(exc, (MemoryError, BrokenProcessPool)):
        return True
    msg = str(exc).lower().replace('_', ' ')
    return isinstance(exc, RuntimeError) and any(s in msg for s in (
        'out of memory', 'outofmemory', 'memory allocation', 'memoryallocation',
        'failed to allocate', 'bad alloc', 'cannot allocate memory'))


def gpu_fault(exc):
    # After a fatal MPS error the RGL cleanup error can mask the CUDA call.
    if not isinstance(exc, RuntimeError):
        return False
    message = (str(exc) + ' ' + str(exc.__cause__) + ' ' + str(exc.__context__)).lower()
    return ('cuda_error_illegal_address' in message or
            'an illegal memory access was encountered' in message or
            ('rgl error 2: invalid state' in message and 'unrecoverable error occurred' in message))


def _init(event, barrier):
    global stop, ready
    stop, ready = event, barrier
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, lambda *_: stop.set())


def _collect(root, seed, n, version, probe=False):
    import torch
    actor = Trainer(root, collect_only=True)
    if actor.total != version:
        raise RuntimeError('Rollout checkpoint differs from the active policy')
    actor.seed = seed
    torch.manual_seed(seed)
    c = condition(seed)
    engine = None
    frames = 0
    if probe:
        # A 30 s hold would dominate the one-shot throughput benchmark.
        c['shot']['long_hold_rate'] = 0.
    try:
        engine = make_engine(c, seed=seed)
        seq = ShotSequencer(engine, c, np.random.default_rng(seed), log=lambda _: None, prediction_only=True)
        seq.record_visuals = False
        seq.start_series(n)
        started = None
        while actor.count < n and not stop.is_set():
            key, frame = engine.step_to_next_frame()
            frames += 1
            seq.on_frame(key, frame)
            actor.frame(seq, key, frame)
            seq.tick()
            if probe and started is None:
                # Exclude process startup and the first CUDA frame. Measure the
                # same shot in all scenes, including real LiDAR and inference.
                try:
                    ready.wait(timeout=90)
                except BrokenBarrierError:
                    if stop.is_set():
                        return None
                    raise
                started = time.perf_counter()
        if probe:
            return (started, time.perf_counter()) if actor.count == n else None
        # Copy by value. A sweep contains many small tensors, which would
        # otherwise each occupy an IPC descriptor in the learner.
        return pickle.dumps(actor.rollouts, protocol=5)
    except Exception as exc:
        print(f'collector pid={os.getpid()} seed={seed} version={version} '
              f'frames={frames} shots={actor.count} error={exc}', flush=True)
        raise
    finally:
        try:
            if engine is not None:
                engine.destroy()
        finally:
            actor.close()


def _evaluate(root, seed, n):
    from tools.eval_early import evaluate_live
    evaluator = Trainer(root, evaluate=True, write_log=False)
    evaluator.validation_progress = True
    try:
        return evaluate_live(evaluator, seed, n, stop.is_set)
    finally:
        evaluator.close()


class Collectors:
    def __init__(self, workers):
        self.workers = workers  # logical shards; never change on a GPU retry
        self.recoveries = 0
        self._open(workers)

    def _open(self, workers):
        ctx = mp.get_context('spawn')
        self.stop = ctx.Event()
        self.ready = ctx.Barrier(workers)
        self.parallelism = workers
        self.pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init,
                                        initargs=(self.stop, self.ready))

    def _wait(self, jobs, due):
        while True:
            done, pending = wait(jobs, timeout=.2, return_when=FIRST_EXCEPTION)
            for job in done:
                if job.exception() is not None:
                    job.result()
            if not pending:
                return [job.result() for job in jobs]
            if due():
                self.stop.set()
                self.ready.abort()

    def benchmark(self, trainer, due):
        jobs = [self.pool.submit(_collect, trainer.root, 73331, 1, trainer.total, True)
                for _ in range(self.workers)]
        spans = self._wait(jobs, due)
        if None in spans or due():
            return None
        return self.workers / (max(end for _, end in spans) - min(start for start, _ in spans))

    def _gather(self, job, args, due):
        # Only the collector pool is replaceable. No trainer mutation, logs
        # or optimizer steps until the full ordered group has been returned.
        def run():
            return self._wait([self.pool.submit(job, *a) for a in args], due)
        try:
            return run()
        except RuntimeError as exc:
            if not gpu_fault(exc) or self.parallelism <= 1 or self.recoveries:
                raise
            count = max(1, self.parallelism // 2)
            print(f'GPU 오류로 수집 프로세스 교체 {self.parallelism} → {count}. '
                  f'동일 시드와 배치로 한 번 재시도. {exc}', flush=True)
            self.close()
            if due():
                raise
            self._open(count)
            self.recoveries += 1
        return run()

    def collect(self, trainer, n, due):
        args = []
        for i in range(min(n, self.workers)):
            seed = trainer.seed + trainer.count + i
            size = n // self.workers + int(i < n % self.workers)
            args.append((trainer.root, seed, size, trainer.total))
        batches = self._gather(_collect, args, due)
        for batch in batches:
            for row, episode in pickle.loads(batch):
                trainer.count += 1
                trainer.accept(row, episode, auto_save=False)
        trainer.save()

    def evaluate(self, root, seed, n, due):
        return self._gather(_evaluate, [(root, seed, n)], due)[0]

    def close(self):
        self.stop.set()
        self.ready.abort()
        self.pool.shutdown(wait=True, cancel_futures=True)
