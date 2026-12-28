import os
import tempfile
from pathlib import Path

import pytest

from kukkiri import portable

VARS = ("LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "TEMP", "TMP", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "KUKKIRI_PORTABLE")


@pytest.fixture
def env(monkeypatch):
    for k in VARS:
        monkeypatch.setenv(k, "unchanged")
    monkeypatch.setenv("TMPDIR", "unchanged")
    monkeypatch.delenv("KUKKIRI_TEMP", raising=False)
    yield
    tempfile.tempdir = None


def test_without_a_data_folder_nothing_changes(tmp_path, env):
    assert portable.setup(tmp_path) is None
    assert all(os.environ[k] == "unchanged" for k in VARS)


def test_with_a_data_folder_everything_goes_there(tmp_path, env):
    (tmp_path / "data").mkdir()
    assert portable.setup(tmp_path) == tmp_path / "data"
    for k in VARS:
        assert Path(os.environ[k]).is_relative_to(tmp_path / "data") and Path(os.environ[k]).is_dir(), k
    assert Path(tempfile.gettempdir()) == tmp_path / "data" / "temp"
    assert portable.settings_file() == tmp_path / "data" / "kukkiri.ini"


def test_kukkiri_temp_moves_temporary_files(tmp_path, env, monkeypatch):
    monkeypatch.setenv("KUKKIRI_TEMP", str(tmp_path / "big drive" / "tmp"))
    assert portable.setup(tmp_path) is None
    assert Path(tempfile.gettempdir()) == tmp_path / "big drive" / "tmp"
    assert os.environ["TEMP"] == os.environ["TMP"] == os.environ["TMPDIR"] == str(tmp_path / "big drive" / "tmp")


def test_kukkiri_temp_wins_over_the_portable_folder(tmp_path, env, monkeypatch):
    (tmp_path / "data").mkdir()
    monkeypatch.setenv("KUKKIRI_TEMP", str(tmp_path / "other"))
    portable.setup(tmp_path)
    assert Path(tempfile.gettempdir()) == tmp_path / "other"
    assert Path(os.environ["LOCALAPPDATA"]) == tmp_path / "data" / "local"


def test_kukkiri_temp_that_cannot_be_made_is_left_out(tmp_path, env, monkeypatch):
    (tmp_path / "a file").write_text("")
    monkeypatch.setenv("KUKKIRI_TEMP", str(tmp_path / "a file" / "tmp"))
    assert portable.setup(tmp_path) is None
    assert os.environ["TEMP"] == "unchanged"
