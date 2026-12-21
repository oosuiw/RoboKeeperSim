"""No GUI, GPU or real training drive is needed for result layout tests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import pytest

from rk_sim.result_paths import model_dir, new_run, output_path, previous_warm, results_root


def test_resume_and_archive_lookup_are_read_only(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('RKSIM_RESULTS', raising=False)
    root = tmp_path / 'RoboKeeperSim_results'
    assert model_dir() == root / 'continuous_v7'
    assert not root.exists()
    monkeypatch.setenv('RKSIM_RESULTS', str(tmp_path / 'custom'))
    root = results_root()
    assert root == tmp_path / 'custom'
    legacy = root / 'continuous_v6/warm.pt'
    legacy.parent.mkdir(parents=True)
    legacy.touch()
    assert previous_warm() == legacy
    archive = root / 'archive/continuous_v6/warm.pt'
    archive.parent.mkdir(parents=True)
    archive.touch()
    assert previous_warm() == archive
    assert model_dir() == root / 'continuous_v7'


def test_parallel_candidates_never_overwrite_each_other_or_active_model(tmp_path, monkeypatch):
    monkeypatch.setenv('RKSIM_RESULTS', str(tmp_path))
    def candidate(_):
        return output_path(None, 'fit_direction', 'warm.pt', group='experiments/학습')
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = set(pool.map(candidate, range(16)))
    assert len(paths) == 16
    assert all(p.parent.is_dir() and p.parent.parent == tmp_path/'experiments/학습/fit_direction'
               for p in paths)
    assert not model_dir().exists()
    assert output_path('chosen.pt', 'fit_direction', 'warm.pt') == Path('chosen.pt')
    for name in ('..', 'x/y', '/tmp', ''):
        with pytest.raises(ValueError):
            new_run('experiments', name)


def test_default_reports_and_explicit_output(tmp_path, monkeypatch):
    from tools import fit_timing_profile, run_regress
    monkeypatch.setenv('RKSIM_RESULTS', str(tmp_path))
    csv = Path(__file__).parent/'data/recent_frame_info.csv'
    monkeypatch.setattr(sys, 'argv', ['fit_timing_profile.py', str(csv)])
    fit_timing_profile.main()
    assert len(list(tmp_path.glob('sim2real/timing_profile/*/profile.json'))) == 1
    empty = tmp_path / 'no-scenarios'
    empty.mkdir()
    for extra in ([], ['--out', str(tmp_path/'explicit')]):
        monkeypatch.setattr(sys, 'argv', ['run_regress.py', str(empty), *extra])
        with pytest.raises(SystemExit) as done:
            run_regress.main()
        assert done.value.code == 0
    assert (tmp_path/'explicit/report.json').is_file()
    assert len(list(tmp_path.glob('experiments/regress/*/report.json'))) == 1
