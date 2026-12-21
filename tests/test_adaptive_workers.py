"""CPU-only scheduling checks. No GPU starvation or production checkpoints needed."""
import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip('torch')
from tools import rollouts, train_early, train_monitor


def test_capacity_above_eight_and_cpu_bound(monkeypatch):
    monkeypatch.setattr(rollouts, 'cpu_slots', lambda: 32)
    monkeypatch.setattr(rollouts.subprocess, 'check_output', lambda *a, **k: '24576')
    assert rollouts.capacity() == 17
    assert list(rollouts.candidates(17)) == [1, 2, 3, 4, 6, 8, 12, 16, 17]
    assert [rollouts.batch_size(n) for n in (1, 2, 8, 12, 17)] == [8, 8, 32, 48, 68]
    monkeypatch.setattr(rollouts, 'cpu_slots', lambda: 12)
    assert rollouts.capacity() == 12
    def missing(*a, **kw):
        raise FileNotFoundError
    monkeypatch.setattr(rollouts.subprocess, 'check_output', missing)
    assert rollouts.capacity() == 1


def simulated_run(monkeypatch, root, rates, failures, shots=32, workers=0):
    events = []
    learner = NS(count=0, total=11, seed=54, loss=None, close=lambda: None, save=lambda: None)
    learner.status = lambda: dict(shots=learner.total, updates=2, count=learner.count, n=0,
                                  accuracy='—', scan_accuracy='—', early=0, late=0, missing=0, changes=0)

    class Pool:
        def __init__(self, n):
            self.n = n

        def benchmark(self, t, due):
            assert t.total == 11 and t.count == 0
            events.append(('probe', self.n))
            rate = rates[self.n]
            if isinstance(rate, Exception):
                raise rate
            return rate

        def collect(self, t, n, due):
            events.append((self.n, n, t.total))
            if failures:
                raise failures.pop(0)
            t.count += n
            t.total += n

        def close(self):
            events.append(('closed', self.n))

    monkeypatch.setattr(train_early, 'capacity', lambda: max(rates))
    monkeypatch.setattr(train_early, 'Collectors', Pool)
    monkeypatch.setattr(train_early, 'Trainer', lambda _: learner)
    train_early.run(root, workers=workers, shots=shots)
    return events, json.loads((root/'progress.json').read_text())


def test_fastest_not_largest_and_retry_shrinks_batch(monkeypatch, tmp_path):
    rates = {k: k for k in rollouts.candidates(17)}
    rates.update({12: 99, 16: 75, 17: 50})
    events, stats = simulated_run(monkeypatch, tmp_path, rates, [RuntimeError('CUDA_ERROR_OUT_OF_MEMORY')], shots=48)
    assert events[-5:] == [(12, 48, 11), ('closed', 12), (6, 24, 11), (6, 24, 35), ('closed', 6)]
    assert stats['shots'] == 59 and stats['count'] == 48 and stats['reductions'] == 1
    assert stats['batch_size'] == 24 and stats['workers'] == 6
    screen = train_monitor.render(tmp_path)
    assert '최고 12개' in screen and 'PPO 배치 24슛' in screen


def test_oom_during_probe_uses_best_completed_size(monkeypatch, tmp_path):
    rates = {1: 1., 2: 2., 3: 1.9, 4: RuntimeError('cudaErrorMemoryAllocation'), 6: 4.}
    events, stats = simulated_run(monkeypatch, tmp_path, rates, [], shots=9)
    assert ('probe', 6) not in events
    assert stats['workers'] == 2 and stats['reductions'] == 1 and stats['shots'] == 20
    assert events[-3:] == [(2, 8, 11), (2, 1, 19), ('closed', 2)]


def test_manual_skip_and_broken_process(monkeypatch, tmp_path):
    events, stats = simulated_run(monkeypatch, tmp_path, {4: 1}, [rollouts.BrokenProcessPool()], workers=16)
    assert events[0] == (4, 16, 11)
    assert stats['benchmark'] == {} and stats['workers'] == 2


def test_oom_at_one_and_other_errors_are_not_masked(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match='out of memory'):
        simulated_run(monkeypatch, tmp_path, {1: 1., 2: 2.}, [RuntimeError('out of memory')]*2)
    with pytest.raises(RuntimeError, match='checkpoint'):
        simulated_run(monkeypatch, tmp_path, {1: 1., 2: 2.}, [RuntimeError('checkpoint mismatch')])
    assert json.loads((tmp_path/'progress.json').read_text())['state'] == 'error'


def test_plateau_closes_workers_before_independent_test(monkeypatch, tmp_path):
    from tools import eval_early
    learner = NS(count=0, total=4096, seed=54, loss=None, close=lambda: None, save=lambda: None)
    learner.status = lambda: dict(shots=learner.total, updates=512, count=0, n=0,
                                  accuracy='—', scan_accuracy='—', early=0, late=0, missing=0, changes=0)
    events = []
    rows = [dict(simulated_motor=True, trained_shots=512*i, shots=120, correct=60,
                 mean_reward=12., protocol='balanced', seed=91001, reward_version=5) for i in range(9)]
    file = tmp_path/'validation.jsonl'
    file.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    before = file.read_bytes()
    monkeypatch.setattr(train_early, 'Trainer', lambda _: learner)
    monkeypatch.setattr(train_early, 'validate', lambda *a: None)
    monkeypatch.setattr(train_early, 'capacity', lambda: 2)
    monkeypatch.setattr(train_early, 'Collectors', lambda n: NS(close=lambda: events.append('closed')))

    def heldout(root, *, stop):
        assert not stop() and root == tmp_path and events == ['closed']
        assert json.loads((root/'progress.json').read_text())['state'] == 'holdout'
        events.append('holdout')

    monkeypatch.setattr(eval_early, 'evaluate_holdout', heldout)
    train_early.run(tmp_path, workers=2, validation_shots=120, holdout=True)
    assert events == ['closed', 'holdout'] and file.read_bytes() == before
    assert json.loads((tmp_path/'progress.json').read_text())['state'] == 'converged'


def test_startup_validation_reuse_checks_checkpoint_and_complete_report(tmp_path):
    t = NS(total=0, path=tmp_path/'latest.pt', initial_path=tmp_path/'warm.pt', root=tmp_path)
    t.initial_path.write_bytes(b'warm')
    assert not train_early.already_validated(t, 120)
    stats = dict(seed=91001, shots=120, protocol='balanced', correct=5, accuracy=5/120, mean_reward=0)
    train_early.store_validation(t, stats, [{'truth':i%12+1} for i in range(120)])
    assert train_early.already_validated(t, 120)
    assert not train_early.already_validated(t, 24)
    t.path.write_bytes(b'new')
    assert not train_early.already_validated(t, 120)
    t.path.unlink()
    (tmp_path/'validation_shots.json').write_text('{"shots":[]}')
    assert not train_early.already_validated(t, 120)


def test_promotion_requires_first_commands_and_respects_timing(tmp_path):
    t = NS(total=0, path=tmp_path/'latest.pt', initial_path=tmp_path/'warm.pt', root=tmp_path)

    def check(name, hits, early=0, late=0, missing=0, reward=10.):
        t.total += 512
        t.path.write_bytes(name.encode())
        stats = dict(seed=91001, shots=120, protocol='balanced', correct=hits, accuracy=hits/120,
                     early=early, late=late, missing=missing, on_time=120-early-late-missing,
                     emitted=(120-missing)*6, mean_reward=reward)
        train_early.store_validation(t, stats)
        best = tmp_path/'best.pt'
        return best.read_text() if best.exists() else None

    assert check('silent', 0, missing=120) is None
    assert check('always early', 0, early=120) is None
    assert check('base', 40, late=1) == 'base'
    assert check('early', 41, early=1, late=1, reward=14.) == 'base'
    assert check('late', 41, late=2, reward=14.) == 'base'
    assert check('missing', 41, missing=1, late=1, reward=14.) == 'base'
    assert check('on time', 40) == 'on time'
    assert check('more correct', 42, late=1) == 'more correct'
    assert check('tied', 42, late=1, reward=11.) == 'tied'
