import os
import types

import pytest

torch = pytest.importorskip("torch")

from kukkiri import remaster


@pytest.fixture
def card(monkeypatch):
    for k in ("KUKKIRI_LTX_STAGED", "KUKKIRI_LTX_RESIDENT_BLOCKS", "KUKKIRI_LTX_MAP", "KUKKIRI_GPU_MEMORY_GB", "KUKKIRI_FRAME_BUDGET_GB", "KUKKIRI_PRIMARY_BATCH"):
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)

    def set_card(gb: float, windows_ram: float | None = None) -> None:
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(total_memory=int(gb * 2**30)))
        monkeypatch.setattr(remaster, "_windows_ram_gb", lambda: windows_ram)

    return set_card


@pytest.mark.parametrize("gb, big, ram, staged", [
    (11.0, False, None, True), (11.9, False, None, False), (15.5, False, None, False),
    (11.9, True, None, True), (15.5, True, None, False), (19.5, True, None, False),
    (11.9, False, 32, True), (15.5, True, 32, True), (15.5, False, 32, False), (15.5, True, 64, False)])
def test_one_pass_where_it_fits(card, gb, big, ram, staged):
    card(gb, ram)
    assert remaster._ltx_staged(big) is staged


def test_one_pass_on_a_12_gb_card_holds_1_gb_of_frames(card):
    card(11.9)
    remaster._ltx_resident_blocks()
    assert os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "1"


def _restore(fails: int):
    calls = []

    def restore():
        calls.append(os.environ.get("KUKKIRI_LTX_STAGED"))
        if len(calls) <= fails:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 384.00 MiB")
        return "done"

    return restore, calls


def test_one_pass_out_of_memory_restores_in_passes(card, monkeypatch, tmp_path):
    monkeypatch.setattr(remaster, "_ONE_PASS", [True])
    monkeypatch.setattr(remaster, "_free_previous_models", lambda: None)
    live = tmp_path / "live"
    live.mkdir()
    for name in ("index.m3u8", "init.mp4", "seg_00001.m4s", "my_video.mp4"):
        (live / name).write_bytes(b"x")
    restore, calls = _restore(1)
    assert remaster._passes_after_oom(restore, live) == "done"
    assert calls == [None, "1"] and os.environ["KUKKIRI_LTX_RESIDENT_BLOCKS"] == "0"
    assert sorted(p.name for p in live.iterdir()) == ["my_video.mp4"]


@pytest.mark.parametrize("one_pass, forced", [(False, None), (True, "0")])
def test_no_second_try_in_passes_already_or_when_one_pass_was_asked_for(card, monkeypatch, one_pass, forced):
    monkeypatch.setattr(remaster, "_ONE_PASS", [one_pass])
    if forced:
        monkeypatch.setenv("KUKKIRI_LTX_STAGED", forced)
    restore, calls = _restore(1)
    with pytest.raises(torch.OutOfMemoryError):
        remaster._passes_after_oom(restore)
    assert len(calls) == 1


def test_other_failures_are_not_retried(card, monkeypatch):
    monkeypatch.setattr(remaster, "_ONE_PASS", [True])

    def restore():
        raise RuntimeError("the source cannot be read")

    with pytest.raises(RuntimeError):
        remaster._passes_after_oom(restore)
    assert "KUKKIRI_LTX_STAGED" not in os.environ


@pytest.mark.parametrize("cfg, staged, one_pass", [
    (dict(ltx=True), False, True), (dict(ltx=True), True, False), (dict(ltx=False), False, False),
    (dict(ltx=True, full_frame=True), False, False)])
def test_the_mode_is_decided_for_each_restore(card, monkeypatch, cfg, staged, one_pass):
    monkeypatch.setattr(remaster, "_ONE_PASS", [not one_pass])
    monkeypatch.setattr(remaster, "torch_cuda", lambda: True)
    monkeypatch.setattr(remaster, "_ltx_staged", lambda big=False: staged)
    monkeypatch.setattr(remaster, "_build_models", lambda *a, **k: ("detector", "restorer"))
    remaster._load_models("w", remaster.RemasterConfig(**cfg), 0.35, 8)
    assert remaster._ONE_PASS[0] is one_pass
