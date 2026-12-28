import pytest
import torch

from kukkiri import ltx


@pytest.mark.parametrize("env, sm, kitchen, on", [
    ("1", 12, True, True), ("1", 10, True, True), ("0", 12, True, False), (None, 12, True, False),
    ("1", 8, True, False), ("1", 9, True, False), ("1", 12, False, False)])
def test_only_when_asked_on_a_gpu_that_has_it(monkeypatch, env, sm, kitchen, on):
    import sys
    import types

    ck = types.ModuleType("comfy_kitchen")
    if kitchen:
        ck.quantize_nvfp4 = ck.scaled_mm_nvfp4 = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "comfy_kitchen", ck)
    monkeypatch.setattr(ltx, "rocm", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (sm, 0))
    monkeypatch.delenv("KUKKIRI_LTX_NVFP4", raising=False)
    if env is not None:
        monkeypatch.setenv("KUKKIRI_LTX_NVFP4", env)
    assert ltx._nvfp4(torch.device("cuda")) is on


@pytest.mark.parametrize("rows", [32, 5])
def test_a_layer_in_nvfp4_is_close_to_int8(rows):
    pytest.importorskip("comfy_kitchen")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 12):
        pytest.skip("needs an RTX 50 GPU")
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(0)
    full = torch.randn(256, 128, generator=g) * 0.02
    scale = full.abs().amax(1) / 127
    name = "transformer_blocks.0.attn1.to_q"
    other = "transformer_blocks.0.attn2.to_k"
    state = {}
    for n in (name, other):
        state[f"{n}.weight"] = (full / scale[:, None]).round().to(torch.int8).to(dev)
        state[f"{n}.weight_scale"] = scale.to(dev)
    ltx._to_nvfp4(state, dev)
    assert state[f"{other}.weight"].dtype == torch.int8 and f"{other}.weight_block_scale" not in state
    lin = ltx.NvFp4Linear(128, 256, True)
    bias = torch.randn(256, generator=g).bfloat16().to(dev)
    lin.load_state_dict({**{k.removeprefix(name + "."): v for k, v in state.items() if k.startswith(name)}, "bias": bias}, assign=True)
    x = torch.randn(1, rows, 128, generator=g).bfloat16().to(dev)
    want = x.float() @ full.to(dev).t() + bias.float()
    got = lin(x)
    assert got.shape == want.shape and got.dtype == x.dtype
    assert (got.float() - want).norm() / (want - bias.float()).norm() < 0.2
