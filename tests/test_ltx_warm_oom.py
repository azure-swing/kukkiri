import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ltx_core")

from kukkiri import ltx


@pytest.mark.parametrize("err", ["Returning 2 (CUDA_ERROR_OUT_OF_MEMORY) from cuMemHostAlloc",
                                 "CUDA error: out of memory"])
def test_out_of_memory_is_raised(err):
    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r.compiled, r.device = True, torch.device("cpu")

    def boom(n):
        raise RuntimeError(err)

    r._warm_clips = boom
    with pytest.raises(RuntimeError, match="(?i)out.of.memory"):
        r.warm(8)


@pytest.mark.parametrize("version", [None, "ltx-v1", "ltx-v1.1"])
def test_other_errors_reload_uncompiled_with_the_same_settings(monkeypatch, version):
    r = ltx.LtxRestorer.__new__(ltx.LtxRestorer)
    r.compiled, r.weights_dir, r.device, r.resident_blocks = True, "w", torch.device("cpu"), 0
    r.strength, r.adapter, r.map_blocks, r.version, r.low_memory = 0.7, "a", True, version, True
    calls, inits = [], []

    def warm_clips(n):
        calls.append(n)
        if len(calls) == 1:
            raise RuntimeError("triton: no C compiler")

    r._warm_clips = warm_clips
    monkeypatch.setattr(ltx.LtxRestorer, "__init__", lambda self, *a, **k: inits.append((a, k)))
    monkeypatch.setattr(torch._dynamo, "reset", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch._C, "_host_emptyCache", lambda: None)
    r.warm(8)
    assert calls == [8, 8]
    assert inits == [(("w", "cpu"), {"compile": False, "resident_blocks": 0, "strength": 0.7, "adapter": "a",
                                     "map_blocks": True, "version": version, "low_memory": True})]

