from tools.check_layout import misplaced


def test_layout_detects_files_and_skips_compatibility_links(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    (src / "tools").mkdir(parents=True)
    out.mkdir()
    (src / "tools/experiment.py").touch()
    (out / "old.py").symlink_to(src / "tools/experiment.py")
    (src / "results").symlink_to(out, target_is_directory=True)
    (out / "samples.npz").touch()
    (out / "check.py").touch()
    (src / "tools/metrics.npz").touch()
    (src / "warm.pt").touch()
    assert set(misplaced(src, out)) == {out / "check.py", src / "tools/metrics.npz", src / "warm.pt"}


def test_default_file_stays_inside_new_run(tmp_path, monkeypatch):
    import pytest
    from rk_sim.result_paths import output_path

    monkeypatch.setenv("RKSIM_RESULTS", str(tmp_path))
    for filename in ("../model.pt", "/tmp/model.pt", "..", ""):
        with pytest.raises(ValueError):
            output_path(None, "test", filename)
    assert not list(tmp_path.iterdir())
