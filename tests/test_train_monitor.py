"""The terminal dashboard must remain read-only and fit a resized terminal."""
import json
import os

import pytest

from tools.train_monitor import SGR, cells, render


@pytest.fixture
def run(tmp_path):
    stats = dict(state='validating', pid=os.getpid(), time='2026-12-16T15:00:11',
                 shots=200, count=100, workers=2, batch_size=8, updates=25,
                 patience=8, stale=2, minimum=128, stable=False,
                 benchmark={'1': .35, '2': .55}, worker_limit=2, reductions=0)
    (tmp_path/'progress.json').write_text(json.dumps(stats))
    (tmp_path/'validation_progress.json').write_text('{"done": 3, "shots": 24}')
    train = [dict(total=i+1, first_correct=i>=100, scan_count=4, scan_correct=3,
                  changes=2, reward=4 if i>=168 else -2) for i in range(200)]
    checks = [dict(trained_shots=i, simulated_motor=True, shots=24, correct=hits,
                   changes_per_shot=1., scan_accuracy=.5, mean_reward=value)
              for i, hits, value in [(32, 12, 3.), (128, 8, 2.), (128, 6, 1.)]]
    for name, rows in [('training',train), ('validation',checks)]:
        (tmp_path/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (tmp_path/'best.json').write_text(json.dumps(checks[0]))
    return tmp_path


@pytest.mark.parametrize('width,height', [(136,34),(100,26),(80,24),(68,20),(60,15),(40,10)])
def test_screen_fits_and_keeps_running_state(run, width, height):
    text = render(run,width,height,color=True)
    assert '검증 중' in text and '3/24슛' in text
    assert len(text.splitlines()) < height
    assert all(cells(line)<width for line in text.splitlines())
    assert SGR.sub('',text) == render(run,width,height)


def test_validation_points_use_full_span_and_latest_result(run):
    before = {p.name:p.read_bytes() for p in run.iterdir()}
    screen = render(run,136,34)
    assert '평균 보상 +4.00' in screen and '평균 보상 +1.00' in screen
    assert '직전 학습' in screen and '최고 검증' in screen
    assert '75.0%' in screen and '25.0%  (6/24)' in screen
    points = [cells(line[:line.index('●')]) for line in screen.splitlines() if '│' in line and '●' in line]
    assert len(points)==2 and max(points)-min(points)>45
    accuracy = render(run,136,34,metric='accuracy')
    assert '첫 정답률 100.0%' in accuracy and '첫 정답률 25.0%' in accuracy
    assert before == {p.name:p.read_bytes() for p in run.iterdir()}


def test_protocols_at_equal_shot_count_are_not_combined():
    from tools.train_monitor import comparable, plateau
    base = dict(simulated_motor=True, shots=120, correct=40, mean_reward=1.,
                seed=91001, protocol='balanced', reward_version=5)
    rows = [dict(base, trained_shots=i*512) for i in range(9)]
    assert plateau(rows)['converged']
    for diff in (dict(seed=3), dict(protocol='random'), dict(reward_version=4)):
        latest = dict(rows[-1], **diff)
        assert not comparable(base, latest)
        assert plateau(rows[:-1]+[latest])['stale'] == 0


def test_monitor_separates_sparse_timing_and_independent_progress(run):
    row = json.loads((run/'best.json').read_text())
    row.update(on_time=21, sparse_shots=4, sparse_on_time=1, late=3, early=0, missing=0)
    (run/'validation.jsonl').write_text(json.dumps(row)+'\n')
    screen = render(run, 110, 30)
    assert '한 점 정시 1/4' in screen and '첫 발행 정시 21/24' in screen
    status = json.loads((run/'progress.json').read_text())
    status['state'] = 'holdout'
    (run/'progress.json').write_text(json.dumps(status))
    (run/'holdout_progress.json').write_text('{"done": 111, "shots": 1000}')
    screen = render(run, 110, 30)
    assert '독립 평가 중' in screen and '111/1000슛' in screen and '3/24슛' not in screen


def test_plateau_tracks_timing_and_tolerates_isolated_delays():
    from tools.train_monitor import plateau
    base = dict(simulated_motor=True, shots=120, correct=40, mean_reward=12.,
                seed=91001, protocol='balanced', reward_version=6, emitted=830)
    rows = [dict(base, trained_shots=i*512, early=0, late=i%2, on_time=120-i%2)
            for i in range(9)]
    assert plateau(rows)['converged']
    # A one-off first hit with more timing errors must not reset patience.
    assert plateau(rows[:-1]+[dict(rows[-1], correct=41, late=1, on_time=119)])['stale'] == 8
    # Less delay is real progress even when reward and first hits are flat.
    delayed = [dict(r, late=3, on_time=117) for r in rows]
    assert plateau(delayed[:-1]+[rows[-1]])['stale'] == 0
    for changes in (dict(early=4, on_time=116), dict(late=8, on_time=112),
                    dict(missing=120, on_time=0, emitted=0)):
        assert not plateau(rows[:5]+[dict(r, **changes) for r in rows[5:]])['stable']
