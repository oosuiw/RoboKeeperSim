"""CPU checks for continuous commands, GT isolation and graceful headless stop."""
import json
import signal
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from tools import eval_early, train_early


def shot(times, *, label=6):
    rec = NS(id=1, gt_zone=12, t_launch=1., t_cross=1.4)
    frames = []
    for t in times:
        f = NS(xyz=np.array([[7., 0., .3]]), timestamp=np.array([t-.01]), t_emit=t,
               entity=np.array([label]), hit=np.ones(1, bool), ring=np.zeros(1))
        frames.append((t, 'lidar1', np.eye(4), f))
    return rec, frames


def replay(monkeypatch, actions, records):
    def scripted(net, points, hidden, started, *, interval):
        assert not net.training and not torch.is_grad_enabled()
        index = 0 if hidden is None else hidden
        assert interval == pytest.approx(.05) if not index else interval >= 0
        assert started == any(actions[:index])
        return actions[index], index + 1

    monkeypatch.setattr(eval_early, 'predict_command', scripted)
    policy = torch.nn.Module()
    result = eval_early.evaluate(policy, records)
    assert policy.training
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


def test_first_scan_and_each_following_command_count(monkeypatch):
    report = replay(monkeypatch, [0, 12, 2, 12], [shot([.9, 1.07, 1.15, 1.26, 1.4]), shot([])])
    row = report['shots'][0]['learned']
    assert row['actions'] == [0, 12, 2, 12] and row['changes'] == 2
    assert row['first'] == 1 and row['first_zone'] == 12 and row['first_correct']
    s = report['summary']['learned']
    assert s['accuracy'] == .5 and s['missing'] == 1
    assert s['command_ms'] == 70 and s['latency_ms'] == 0
    assert s['scan_count'] == 3 and s['scan_accuracy'] == pytest.approx(2/3)
    assert s['command_rate'] == 1 and s['change_rate'] == 1


def test_label_changes_cannot_trigger_or_suppress_commands(monkeypatch):
    report = replay(monkeypatch, [0, 12, 12], [shot([.9, 1.1, 1.2]), shot([.9, 1.1, 1.2], label=8)])
    first, second = [s['learned'] for s in report['shots']]
    assert first['actions'] == second['actions']
    assert first['first_correct'] and second['outcome'] == 'early'
    assert second['first'] is None and second['latency_ms'] is None
    assert report['summary']['learned']['accuracy'] == .5


def test_onset_uses_only_roi_returns_and_silence_counts_in_denominator(monkeypatch):
    rec, frames = shot([1.03, 1.1, 1.2, 1.3])
    frames[0][-1].xyz[0, 0] = 9.2  # true return, outside input ROI
    report = replay(monkeypatch, [0, 0, 10, 12], [(rec, frames)])
    s = report['summary']['learned']
    assert s['late'] == 1 and s['delay_scans'] == 1 and s['latency_ms'] == 100
    assert s['accuracy'] == 0 and s['first_error'] == 2
    assert s['scan_accuracy'] == pytest.approx(1/3)
    assert s['command_rate'] == pytest.approx(2/3)


def test_unsorted_input_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match='chronological'):
        replay(monkeypatch, [0, 0], [shot([1.1, 1.05])])


def test_headless_sigterm_flushes_without_validation(tmp_path, monkeypatch):
    events = []

    class Resume:
        seed, count, total, loss = 1, 0, 80, None

        def status(self):
            return dict(shots=self.total, updates=10, n=self.count, accuracy='—', scan_accuracy='—',
                        early=0, late=0, missing=0, changes=0)

        def frame(self, *args):
            self.total += 1
            self.count += 1
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

        def save(self):
            events.append(('save', self.total))

        def close(self):
            events.append('close')

    simulator = NS(step_to_next_frame=lambda: ('lidar1', None), destroy=lambda: events.append('destroy'))
    seq = NS(start_series=lambda n: None, on_frame=lambda *_: None, tick=lambda: None)
    monkeypatch.setattr(train_early, 'Trainer', lambda root: Resume())
    monkeypatch.setattr(train_early, 'make_engine', lambda *a, **kw: simulator)
    monkeypatch.setattr(train_early, 'ShotSequencer', lambda *a, **kw: seq)
    monkeypatch.setattr(train_early, 'validate', lambda *a: pytest.fail('validation disabled'))
    original = signal.getsignal(signal.SIGTERM)
    train_early.run(tmp_path, shots=8, validation_shots=0, interval=1)
    assert signal.getsignal(signal.SIGTERM) == original
    assert events == [('save', 81), 'close', 'destroy']
    assert json.loads((tmp_path/'progress.json').read_text())['state'] == 'stopped'


def test_validation_uses_packaged_warm_then_latest_and_preserves_best(tmp_path, monkeypatch):
    trainer = NS(net=torch.nn.Module(), root=tmp_path, path=tmp_path/'latest.pt', total=0,
                 initial_path=tmp_path/'continuous_warm.pt')
    trainer.initial_path.write_bytes(b'warm')
    stats = dict(shots=10, correct=2, accuracy=.2, mean_reward=1.)
    monkeypatch.setattr(train_early, 'Trainer', lambda *a, **kw: NS(close=lambda: None))
    monkeypatch.setattr(eval_early, 'evaluate_live', lambda *args: {'summary': {'learned': dict(stats)}})
    train_early.validate(trainer, 10)
    best = tmp_path/'best.pt'
    assert best.read_bytes() == b'warm'
    trainer.total = 8
    trainer.path.write_bytes(b'updated')
    stats.update(correct=3, accuracy=.3)
    train_early.validate(trainer, 10)
    assert best.read_bytes() == b'updated'
    trainer.total = 16
    trainer.path.write_bytes(b'worse')
    stats.update(correct=1, accuracy=.1)
    train_early.validate(trainer, 10)
    assert best.read_bytes() == b'updated'
    assert json.loads((tmp_path/'best.json').read_text())['trained_shots'] == 8


def test_plateau_needs_stability_and_distinct_matching_checks():
    from tools.train_monitor import plateau
    rows = [dict(trained_shots=i*128, correct=6, mean_reward=4., shots=24, simulated_motor=True)
            for i in range(9)]
    assert not plateau(rows[:-1]+[rows[-2]])['converged']
    assert plateau(rows)['converged']
    assert not plateau(rows, minimum=1200)['converged']
    for change in (dict(correct=7), dict(mean_reward=4.26), dict(shots=12),
                   dict(simulated_motor=False), dict(emitted=0)):
        assert not plateau(rows[:-1]+[dict(rows[-1], **change)])['converged']
    assert not plateau(rows[:5]+[dict(r, mean_reward=-5.) for r in rows[5:]])['converged']


def test_capacity_reserves_desktop_headroom_and_handles_missing_driver(monkeypatch):
    from tools import rollouts
    monkeypatch.setattr(rollouts.os, 'sched_getaffinity', lambda _: set(range(8)))
    monkeypatch.setattr(rollouts.subprocess, 'check_output', lambda *a, **k: '3350')
    assert rollouts.capacity() == 2
    monkeypatch.setattr(rollouts.subprocess, 'check_output', lambda *a, **k: '2100')
    assert rollouts.capacity() == 1


def test_monitor_without_data_and_partial_line(tmp_path):
    from tools.train_monitor import render
    assert '데이터 대기' in render(tmp_path)
    (tmp_path/'training.jsonl').write_text('{"reward":-10,"first_correct":false,"changes":2}\n{"reward"')
    screen = render(tmp_path)
    assert '평균 보상 -10.00' in screen and '●' in screen


def test_default_unbounded_run_stops_at_validated_plateau(tmp_path, monkeypatch):
    class Learner:
        seed, count, total, loss = 3, 0, 1024, None
        def status(self):
            return dict(shots=self.total, updates=128, n=self.count, accuracy='—', scan_accuracy='—',
                        early=0, late=0, missing=0, changes=0)
        def save(self):
            pass
        def close(self):
            pass

    def validate(learner, *args):
        row = dict(simulated_motor=True, trained_shots=learner.total, shots=24, correct=7, mean_reward=3., emitted=160)
        with (tmp_path/'validation.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')

    seq = NS(start_series=lambda n: None, on_frame=lambda *_: None, tick=lambda: None)
    learner = Learner()
    def step(*args):
        learner.total += 1
        learner.count += 1
        assert learner.count <= 8
    learner.frame = step
    monkeypatch.setattr(train_early, 'validate', validate)
    monkeypatch.setattr(train_early, 'Trainer', lambda _: learner)
    monkeypatch.setattr(train_early, 'ShotSequencer', lambda *a, **kw: seq)
    monkeypatch.setattr(train_early, 'make_engine', lambda *a, **kw: NS(
        step_to_next_frame=lambda: ('lidar2', None), destroy=lambda: None))
    train_early.run(tmp_path, interval=1, validation_shots=24)
    state = json.loads((tmp_path/'progress.json').read_text())
    assert state['state'] == 'converged' and state['stale'] == learner.count == 8


def _planner(seed):
    from rk_sim.runner import ShotSequencer, scene_params
    from rl.p2 import condition
    c = condition(seed)
    engine = NS(scene=NS(p=scene_params(c)), scene_update=None, ball_params=None)
    return ShotSequencer(engine, c, np.random.default_rng(seed), prediction_only=True)


def test_balanced_uses_actual_crossing_and_stratifies_launch_edge(monkeypatch):
    from collections import Counter
    from rk_sim import ball
    calls = []

    def solve(start, target, *args, **kwargs):
        # Simulate a first miss due to knuckle deflection before normal shots.
        cross = target.copy()
        if not calls:
            cross[1] *= -1
        calls.append(cross)
        return dict(ok=True, vel=[-20., 1., 0.], t_cross=.4, cross=cross, aim=target)

    def series(seed):
        calls.clear()
        seq = _planner(seed)
        original = dict(seq.c['shot'])
        assert eval_early.prepare_validation(seq, seed, 120) == 'balanced'
        rows = []
        for i in range(120):
            seq.n_done = i
            plan = seq.plan_shot()
            z = seq.geo.zone_of(seq.geo.screen_angle(*plan['cross'][1:]))
            rows.append((z, plan['pos'][1], plan['speed'], plan['h']))
            seq.rng.random(4)  # simulate kicker selection
        assert len(calls) == 121
        assert seq.c['shot'] == dict(original, long_hold_rate=0.)
        assert Counter(r[0] for r in rows) == {z: 10 for z in range(1, 13)}
        assert Counter(r[0] for r in rows if r[1] < -.065) == {z: 2 for z in range(1, 13)}
        return rows

    monkeypatch.setattr(ball, 'solve_shot', solve)
    assert series(91001) == series(91001) != series(91002)


def test_custom_and_heldout_protocol_do_not_balance_or_reuse_training_rng():
    seq = _planner(91001)
    original = seq.plan_shot
    assert eval_early.prepare_validation(seq, 91001, 24) == 'random'
    assert seq.plan_shot == original
    with pytest.raises(ValueError, match='multiple'):
        eval_early.prepare_validation(seq, 91001, 25, 'balanced')
    seed = eval_early.HOLDOUT_SEED
    assert eval_early.prepare_validation(seq, seed, 1000, 'heldout') == 'heldout'
    assert seq.plan_shot == original
    assert seq.rng.random() != np.random.default_rng(seed).random()


def test_live_diagnostics_measure_actual_sparse_onset_and_status():
    rows = []
    for i, actions in enumerate(([0, 0, 5], [0, 5, 5], [5, 5, 5])):
        rec = NS(id=i, gt_zone=5, t_launch=1., t_cross=1.4,
                 plan=dict(pos=[8.5, -.08, .11], speed=18., spin_type='curve', cross=[0., .3, 1.2]))
        trainer = NS(last_sequence=(actions, [.95, 1.05, 1.1], 1),
                     recent=[dict(scans=[dict(kept=0), dict(kept=1, sensor='lidar1', acquired_ms=.23),
                                         dict(kept=6, sensor='lidar2')])])
        row = eval_early.live_row(trainer, rec)
        assert row['onset_sensor'] == 'lidar1' and row['onset_points'] == 1
        rows.append(row)
    stats = eval_early.live_summary(rows, 42, 'random')
    assert stats['sparse_shots'] == 3 and stats['sparse_late'] == 1
    assert stats['onset_acquired_ms'] == stats['sparse_acquired_ms'] == .23
    assert json.loads(json.dumps([stats, rows], allow_nan=False)) == [stats, rows]
    assert stats['sparse_on_time'] == stats['sparse_correct'] == stats['stable_correct'] == 1
    assert stats['zone_counts'][4] == 3
    with pytest.raises(ValueError, match='unequal'):
        eval_early.live_summary(rows, 42, 'balanced')
    dense = eval_early.live_summary(
        [dict(rows[0], truth=i % 12 + 1, onset_points=3) for i in range(120)], 42, 'balanced')
    assert dense['sparse_shots'] == 0 and dense['sparse_acquired_ms'] is None


def test_heldout_is_read_only_and_only_publishes_complete_report(monkeypatch, tmp_path):
    events = []
    best = tmp_path / 'best.pt'
    with pytest.raises(FileNotFoundError, match='best.pt'):
        eval_early.evaluate_holdout(tmp_path)
    best.write_bytes(b'best')
    with pytest.raises(ValueError, match='separate JSON'):
        eval_early.evaluate_holdout(tmp_path, out=tmp_path / 'best.json')
    (tmp_path / 'validation.jsonl').write_text('unchanged')
    (tmp_path / 'holdout.json').write_text('previous')

    def trainer(root, **kwargs):
        assert root == tmp_path
        assert kwargs == dict(evaluate=True, write_log=False, checkpoint=best)
        return NS(close=lambda: events.append('close'))

    def run(model, seed, shots, stop, protocol):
        assert seed == eval_early.HOLDOUT_SEED and shots == 1000 and protocol == 'heldout'
        return None if stop() else dict(shots=[dict(learned=dict(first_correct=True))])

    monkeypatch.setattr(eval_early, 'Trainer', trainer)
    monkeypatch.setattr(eval_early, 'evaluate_live', run)
    assert eval_early.evaluate_holdout(tmp_path, stop=lambda: True) is None
    assert (tmp_path / 'holdout.json').read_text() == 'previous'
    result = eval_early.evaluate_holdout(tmp_path)
    assert result == json.loads((tmp_path / 'holdout.json').read_text())
    assert result['checkpoint'] == 'best.pt' and len(result['checkpoint_sha256']) == 64
    assert json.loads((tmp_path / 'holdout_progress.json').read_text())['shots'] == 1000
    assert (tmp_path / 'validation.jsonl').read_text() == 'unchanged'
    assert best.read_bytes() == b'best' and events == ['close', 'close']


def test_stationary_schedule_alternates_feint_and_solo_without_mutating_training():
    seq = _planner(eval_early.STATIONARY_SEED)
    original = seq.c
    seq.plan_shot = lambda: {}
    seq.e.t = .2
    assert eval_early.prepare_validation(seq, 3, 2, 'stationary') == 'stationary'
    for i, case in enumerate(('feint', 'solo', 'feint')):
        seq.n_done = i
        plan = seq.plan_shot()
        assert plan == dict(stationary_case=case, placed_at=.2)
        config = seq.c['shot']
        assert config['hold'] == 30. and config['long_hold_rate'] == 0.
        assert config['solo_rate'] == float(i % 2) and config['feint_rate'] == 1.
    assert original['shot']['hold'] < 30. and original['shot']['long_hold_rate'] > 0.


def test_stationary_splits_pre_kick_and_unobservable_scans_and_counts_silence():
    rec = NS(id=0, gt_zone=7, t_launch=30., plan=dict(
        pos=[8.5, 0., .11], speed=18., spin_type='curve', cross=[0., .3, 1.2],
        stationary_case='feint', placed_at=0., kicker={}))
    times = [i/20 for i in range(600)] + [30.01, 30.06, 30.11, 30.16, 30.21]
    actions = [0]*599 + [6, 6, 7, 6, 7, 7]
    trainer = NS(last_sequence=(actions, times, 601), recent=[dict(scans=[dict(kept=4)]*5)])
    early = eval_early.live_row(trainer, rec)
    trainer.last_sequence = ([0]*602 + [7, 7, 7], times, 601)
    late = eval_early.live_row(trainer, rec)
    stats = eval_early.live_summary([early, late], 42, 'stationary')
    assert stats['stationary_scans'] == 1200 and stats['stationary_commands'] == 1
    assert stats['stationary_false_starts'] == 1
    assert stats['pre_motion_scans'] == 1202 and stats['pre_motion_commands'] == 2
    assert stats['early'] == stats['late'] == 1 and stats['correct'] == 0
    assert [r['accuracy'] for r in stats['first_four']] == [.5, .5, 1., 1.]
    assert stats['cases'][1]['latency_ms'] == 50. and stats['cases'][1]['seconds'] == 30.
    del rec.plan['kicker']
    with pytest.raises(RuntimeError, match='kicker'):
        eval_early.live_row(trainer, rec)


def test_stationary_cli_is_read_only_and_uses_independent_defaults(tmp_path, monkeypatch):
    import sys
    calls = []
    def evaluate(trainer, seed, shots, *, protocol):
        calls.append((seed, shots, protocol))
        return dict(summary={}, shots=[])
    def trainer(path, *, evaluate, write_log):
        assert evaluate and not write_log and path == tmp_path/'continuous_v7'
        return NS(close=lambda: None)
    monkeypatch.setenv('RKSIM_RESULTS', str(tmp_path))
    monkeypatch.setattr(eval_early, 'Trainer', trainer)
    monkeypatch.setattr(eval_early, 'evaluate_live', evaluate)
    monkeypatch.setattr(sys, 'argv', ['eval_early.py', '--stationary'])
    eval_early.main()
    assert calls == [(eval_early.STATIONARY_SEED, 2, 'stationary')]
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(sys, 'argv', ['eval_early.py', '--stationary', '--heldout'])
    with pytest.raises(SystemExit):
        eval_early.main()
