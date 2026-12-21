"""Isolated GPU scenes for the live QR-SAC learner. No updates in workers."""
import os
from pathlib import Path
import pickle
import subprocess
import time
from threading import BrokenBarrierError

import torch

from rl.live_p3 import LivePolicy, simulate
from tools import rollouts


def max_workers(validating):
    """Allow for desktop use, an overlapping validation process and CPU RAM."""
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    try:
        free = int(subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', device],
            text=True, timeout=3).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 1
    slots = rollouts.cpu_slots()
    try:
        kb = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
        slots = min(slots, (kb // 1024 - 2048) // 1024)
    except (OSError, IndexError, ValueError):
        pass
    # The single-scene kick_v2 process here uses ~300 MiB. Use a larger
    # estimate for peak allocations. A new validator can still be starting.
    budget = max(1, int(os.environ.get('RKSIM_WORKER_MIB', '512')))
    reserve = 600 + (budget if validating else 0)
    return max(1, min(slots, (free - reserve) // budget,
                      int(os.environ.get('RKSIM_TESTED_WORKERS', slots))))


def recoverable(exc):
    return rollouts.resource_failure(exc) or rollouts.gpu_fault(exc)


_policy = None
_version = None


def _load(bundle, checkpoint, step):
    global _policy, _version
    if _version == (checkpoint, step):
        return _policy
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if state['p3_qrsac']['step'] != step:
        raise RuntimeError('Collector checkpoint and learner disagree')
    if _policy is None:
        torch.set_num_threads(1)
        _policy = LivePolicy(checkpoint, bundle/'gate.pt', checkpoint)
    else:
        for member, saved in zip(_policy.actor.members, state['members'], strict=True):
            member.residual.load_state_dict(saved['residual'])
        onset = state['onset_model']
        _policy.observer.motion.load_state_dict(onset['motion'])
        _policy.observer.confirm_read = onset['confirm_read']
        _policy.observer.confirm_margin = onset['confirm_margin']
    _version = checkpoint, step
    return _policy


def _shot(bundle, checkpoint, step, seed, probe):
    if rollouts.stop.is_set():
        return None
    try:
        policy = _load(bundle, checkpoint, step)
        policy.generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        if probe:
            # Synchronize after Python/model imports. Time the actual rendering,
            # inference, motor updates and per-shot scene setup/teardown.
            rollouts.ready.wait(timeout=90)
            started = time.monotonic()
        stream = simulate(policy, seed, 1, stopping=rollouts.stop.is_set)
        try:
            result = next(stream, None)
        finally:
            stream.close()
        if result is None:
            return None
        if probe:
            return started, time.monotonic()
        # Send only the small causal trace and executed transitions by value.
        # No shared tensor descriptors or GPU objects cross process boundaries.
        return pickle.dumps(result, protocol=5)
    except Exception:
        if probe:
            rollouts.ready.abort()
        raise


class ShotPool(rollouts.Collectors):
    def run(self, bundle, checkpoint, step, seeds, stopping, probe=False, progress=None):
        jobs = [self.pool.submit(_shot, bundle, checkpoint, step, seed, probe) for seed in seeds]
        completed = 0
        def poll():
            nonlocal completed
            if progress:
                done = sum(f.done() for f in jobs)
                if done != completed:
                    completed = done
                    progress(done)
            return stopping()
        try:
            result = self._wait(jobs, poll)
        except BrokenBarrierError:
            # Find the failing participant instead of treating the other
            # workers' aborted startup barriers as the original error.
            if stopping():
                return None
            for job in jobs:
                exc = job.exception()
                if exc and not isinstance(exc, BrokenBarrierError):
                    raise exc
            raise
        if stopping() or None in result:
            return None
        if probe:
            return len(seeds) / (max(b for _, b in result) - min(a for a, _ in result))
        return [pickle.loads(r) for r in result]


class ParallelShots:
    """One immutable actor snapshot per batch. Retry before committing anything."""
    def __init__(self, bundle, checkpoint, stopping, notify):
        self.bundle, self.checkpoint = bundle, checkpoint
        self.stopping, self.notify = stopping, notify
        self.pool = None
        self.workers = self.limit = 1
        self.reductions = self.done = 0
        self.ceiling = None
        self.rates = {}
        self.profiles = {}
        self.validating = None
        self.speed = None

    @property
    def batch(self):
        return max(8, self.workers)

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool = None

    def _open(self, count):
        if self.pool is None or self.workers != count:
            self.close()
            self.workers = count
            self.pool = ShotPool(count)

    def shrink(self, exc):
        self.close()
        self.done = 0
        if self.workers <= 1:
            raise exc
        self.reductions += 1
        self.ceiling = self.workers - 1
        self.limit = min(self.limit, self.ceiling)
        self.workers = max(1, self.workers // 2)
        self.profiles.clear()
        print('GPU recovery, retry with', self.workers, 'collector(s):', str(exc)[:300], flush=True)

    def configure(self, step, validating):
        if self.validating == validating and self.pool is not None:
            return
        self.close()
        self.validating = validating
        self.limit = max_workers(validating)
        if self.ceiling is not None:
            self.limit = min(self.limit, self.ceiling)
        self.rates = self.profiles.setdefault(validating, {})
        self.done = 0
        self.speed = None
        if not self.rates:
            for n in rollouts.candidates(self.limit):
                if self.stopping():
                    return
                try:
                    self._open(n)
                    self.notify('tuning')
                    rate = self.pool.run(self.bundle, self.checkpoint, step, [73331]*n,
                                         self.stopping, probe=True)
                    if rate is None:
                        return
                    self.rates[n] = rate
                    print('benchmark', n, round(rate, 3), 'shots/s, validating', validating, flush=True)
                    # Stop probing after two larger sizes fail to improve.
                    if len(self.rates) >= 3 and max(self.rates, key=self.rates.get) not in list(self.rates)[-2:]:
                        break
                except Exception as exc:
                    if not recoverable(exc):
                        raise
                    self.shrink(exc)
                    break
        allowed = [n for n in self.rates if n <= self.limit]
        self._open(max(allowed, key=self.rates.get) if allowed else 1)
        self.notify('training')

    def collect(self, step, seed):
        seeds = list(range(seed, seed + self.batch))
        def progress(done):
            self.done = done
            self.notify('training')
        while not self.stopping():
            self.done = 0
            try:
                self._open(self.workers)
                started = time.monotonic()
                rows = self.pool.run(self.bundle, self.checkpoint, step, seeds,
                                     self.stopping, progress=progress)
                if rows is None:
                    return None
                if [r['seed'] for r, _ in rows] != seeds:
                    raise RuntimeError('Collector returned missing or duplicate shots')
                self.speed = len(rows) / (time.monotonic() - started)
                self.done = 0
                return rows
            except Exception as exc:
                if self.stopping():
                    return None
                if not recoverable(exc):
                    raise
                self.shrink(exc)
                self.notify('resizing')
        return None
