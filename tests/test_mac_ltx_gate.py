from types import SimpleNamespace

import pytest

from kukkiri import cli
from kukkiri.device import Device


class _Past(Exception):
    pass


def _run(monkeypatch, capsys, gb, full_frame=False):
    monkeypatch.setattr(cli, "pick", lambda: Device.MPS)
    monkeypatch.setattr(cli, "_ram_gb", lambda: gb)

    def past(args):
        raise _Past

    monkeypatch.setattr(cli, "_live_problem", past)
    args = SimpleNamespace(model="kiyo-ltx-v1.2", vr=None, full_frame=full_frame)
    try:
        code = cli._restore(args)
    except _Past:
        code = "past"
    return code, capsys.readouterr().err


@pytest.mark.parametrize("gb", [16, 24, 32, 35.9])
def test_a_mac_under_36_gb_is_refused(monkeypatch, capsys, gb):
    code, err = _run(monkeypatch, capsys, gb)
    assert code == 1 and "needs 36 GB" in err and "kiyo-v4" in err


@pytest.mark.parametrize("gb", [36, 48, 64, 96, None, -1e-6])
def test_a_36_gb_mac_passes_with_the_experimental_note(monkeypatch, capsys, gb):
    code, err = _run(monkeypatch, capsys, gb)
    assert code == "past" and "experimental" in err


def test_full_frame_is_refused_on_a_mac(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, 96, full_frame=True)
    assert code == 1 and "--full-frame" in err


def test_a_mac_skips_the_warm_up_clips():
    import torch

    from kukkiri.ltx import LtxRestorer

    ltx = LtxRestorer.__new__(LtxRestorer)
    ran = []
    ltx._warm_clips = lambda n: ran.append(n)
    ltx.device = torch.device("mps")
    ltx.warm(96)
    assert ran == []
    ltx.device, ltx.compiled = torch.device("cpu"), False
    ltx.warm(96)
    assert ran == [96]


def _int8_layer(device="cpu"):
    import torch

    from kukkiri import ltx

    g = torch.Generator().manual_seed(1)
    lin = ltx.Int8Linear(64, 32, True)
    lin.weight = torch.randint(-127, 128, (32, 64), generator=g, dtype=torch.int8)
    lin.weight_scale = torch.rand(32, generator=g) * 0.01
    lin.bias.data = torch.randn(32, generator=g).bfloat16()
    return lin.to(device), (torch.randn(2, 135, 64, generator=g) * 5).bfloat16().to(device)


def test_the_mac_product_is_the_dequantized_weights_product():
    import torch

    lin, x = _int8_layer()
    rows = x.reshape(-1, 64).float()
    mac = torch._weight_int8pack_mm(rows, lin.weight, lin.weight_scale)
    assert torch.allclose(mac, rows @ (lin.weight.float() * lin.weight_scale[:, None]).t(), rtol=1e-4, atol=1e-4)


def test_an_int8_layer_on_an_apple_gpu_keeps_its_weights_and_matches_the_cpu():
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("needs an Apple GPU")
    lin, x = _int8_layer("mps")
    y = lin(x)
    want = x.float().cpu() @ (lin.weight.float() * lin.weight_scale[:, None]).t().cpu() + lin.bias.float().cpu()
    assert lin.weight.dtype == torch.int8 and y.shape == (2, 135, 32) and y.dtype == x.dtype
    assert (y.float().cpu() - want).norm() / want.norm() < 0.02
