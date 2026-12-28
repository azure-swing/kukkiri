import os
import types

import pytest

torch = pytest.importorskip("torch")

from kukkiri import cli, remaster


@pytest.mark.parametrize("gpu, ram, staged", [(22.5, 15.9, True), (22.5, 32, False), (48, 15.9, False), (11, 64, True), (12, 64, False), (22.5, None, False)])
def test_staged_when_ram_is_short(monkeypatch, gpu, ram, staged):
    monkeypatch.delenv("KUKKIRI_LTX_STAGED", raising=False)
    monkeypatch.setenv("KUKKIRI_FRAME_BUDGET_GB", "1")
    monkeypatch.setattr(remaster, "_windows_ram_gb", lambda: ram)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=gpu * 2**30))
    assert remaster._ltx_staged() is staged


def test_out_of_ram_is_told_from_out_of_gpu_memory(monkeypatch):
    monkeypatch.delenv("KUKKIRI_GPU_MEMORY_GB", raising=False)
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (8 * 2**30, 24 * 2**30))
    assert cli._out_of_ram(torch.OutOfMemoryError("x"))
    assert cli._out_of_ram(RuntimeError("Returning 2 from cuMemHostAlloc"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2**28, 24 * 2**30))
    assert not cli._out_of_ram(torch.OutOfMemoryError("x"))
    assert not cli._out_of_ram(RuntimeError("other"))


def _oom(asked, free, allowed=None, allocated="3.00 GiB", reserved="0 bytes"):
    cap = f" {allowed} allowed;" if allowed else ""
    return torch.OutOfMemoryError(
        f"CUDA out of memory. Tried to allocate {asked}. GPU 0 has a total capacity of 16.00 GiB of which {free} is "
        f"free. Including non-PyTorch memory, this process has 3.54 GiB memory in use.{cap} Of the allocated memory "
        f"{allocated} is allocated by PyTorch, and {reserved} is reserved by PyTorch but unallocated.")


def test_under_a_gpu_memory_limit_it_is_the_limit(monkeypatch):
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (9 * 2**30, 16 * 2**30))
    monkeypatch.setenv("KUKKIRI_GPU_MEMORY_GB", "8")
    assert not cli._out_of_ram(_oom("2.00 GiB", "9.10 GiB", "6.50 GiB", "5.00 GiB"))
    assert "within the 8 GB limit" in cli._explain(_oom("2.00 GiB", "9.10 GiB", "6.50 GiB", "5.00 GiB"))
    assert cli._out_of_ram(_oom("196.00 MiB", "9.10 GiB", "6.50 GiB", "5.00 GiB"))
    assert not cli._out_of_ram(_oom("196.00 MiB", "100.00 MiB", "6.50 GiB", "5.00 GiB"))
    assert not cli._out_of_ram(torch.OutOfMemoryError("x"))
    assert cli._out_of_ram(RuntimeError("Returning 2 from cuMemHostAlloc"))


def test_not_on_other_systems():
    if os.name != "nt":
        assert remaster._windows_ram_gb() is None
        assert not cli._out_of_ram(RuntimeError("cuMemHostAlloc"))
