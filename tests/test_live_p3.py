from types import SimpleNamespace

import pytest
torch = pytest.importorskip('torch')
from rl.live_p3 import Trial, transitions
from tools.train_monitor import render, cells, SGR
from tools.watch_p3 import shot_row
import json


def test_executed_actions_and_terminal_boundaries():
    obs = torch.zeros(3, 65)
    obs[0, -12+8] = obs[1, -12+2] = obs[2, -12+3] = 1.
    row = dict(first=2, start=2, commands=[0, 0, 3, 4, 3], target=3)
    b = transitions(row, list(obs))
    assert b['action'].tolist() == [2, 3, 2]
    assert b['age'].tolist() == [0, 1, 2]
    assert b['reward'].tolist() == [7., 15., -14.]
    assert b['done'].tolist() == [False, False, True]
    torch.testing.assert_close(b['next_obs'][:-1], obs[1:])
    assert not b['next_obs'][-1].any()
    assert transitions(dict(first=2, start=2, commands=[0,0]), []) is None
    with pytest.raises(ValueError):
        transitions(row, list(obs[:2]))
    with pytest.raises(ValueError):
        transitions(row, list(obs.flip(0)))


def test_live_sensor_stamp_and_no_second_suppression():
    calls = []
    def infer(p, stamp):
        calls.append(stamp)
        return p
    s = SimpleNamespace(reset=lambda: None, observer=SimpleNamespace(fired=True), step_stamped=infer)
    trial = Trial(s, first_command='p3')
    assert trial.decide(0, SimpleNamespace(t_header=.05), .11) == 0
    trial.times.append(.11)
    assert trial.decide(4, SimpleNamespace(t_header=.10), .125) == 4
    assert trial.detected == 0 and calls == [50_000_000, 100_000_000]


@pytest.mark.parametrize("width,height", [(136,34),(100,26),(80,24),(68,20),(60,15),(40,10)])
def test_live_monitor_before_and_after_validation(tmp_path, width, height):
    def put(name, data):
        (tmp_path / name).write_text(json.dumps(data) + '\n')
    r = dict(source='live', time='2026-12-21T12:30:00', status='training', shots=8,
             step=1, batch=8, train_reward=10., patience=10, stale=0, dev=None,
             best_step=0, validation_at=0)
    put('config.json', dict(source='live_gpu_simulator', validation_seed=13, reward='p3',
                           batch=8, interval=512, validation_shots=240, patience=10))
    put('status.json', r)
    put('validation.json', dict(done=3, count=240))
    put('shots.jsonl',dict(shot=8, reward=-8, status='early', feint=True, zone=5,
                          commands=[3,5,5,5], motion=4, start=3))
    text = render(tmp_path, width, height)
    if width>=80:
        assert '3/240' in text and 'QR-SAC' in text
        assert '헛발질 조기 반응 1/1건' in text
    m = dict(first_exact=.5, within_one=.85, second_exact=.6, third_exact=.7,
             reward=31., changes=1., n=240, scan_rate=.71, on=238, early=0,
             late=1, miss=1, score=1.25)
    put('progress.jsonl', dict(r, dev=m, shots=200))
    put('status.json', dict(r, best=m, shots=200, validation_at=None))
    text = render(tmp_path, width, height, color=True)
    assert SGR.sub('',text) == render(tmp_path,width,height)
    assert len(text.splitlines()) < height and all(cells(x)<width for x in text.splitlines())
    if width>=80:
        assert '50.0%' in text and '최고 검증' in text and '71.0%' in text
        assert '[2] 첫 정답률' in text and 'PPO' not in text
        assert '첫 정답률 50.0%' in render(tmp_path,width,height,metric='accuracy')


def test_dashboard_counts_scan_timing_without_promoting_early_or_delayed_hits():
    row = dict(shot=1, feint=True, zone=4, motion=9, reward=-5., commands=[4,3,4,4])
    before = shot_row(dict(row,status='early', start=8))
    after = shot_row(dict(row,status='late', start=11))
    assert not before['first_correct'] and not after['first_correct']
    assert before['scan_correct'] == before['scan_count'] == 2
    assert after['scan_correct'] == 3 and after['scan_count'] == 5
    assert after['changes'] == 2
