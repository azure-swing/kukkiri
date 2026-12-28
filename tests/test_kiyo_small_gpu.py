import os

import pytest
import torch

from kukkiri import remaster
from kukkiri.device import Device

AUTO = ("KUKKIRI_PRIMARY_BATCH", "KUKKIRI_FRAME_BUDGET_GB")


class _Card:
    def __init__(self, gb: float):
        self.total_memory = int(gb * 2**30)


@pytest.fixture
def card(monkeypatch):
    def set_gb(gb: float) -> None:
        monkeypatch.setattr(remaster.device, "pick", lambda: Device.CUDA)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: _Card(gb))

    for k in (*AUTO, "KUKKIRI_GPU_MEMORY_GB"):
        monkeypatch.setenv(k, "x")
        monkeypatch.delenv(k)
    return set_gb


@pytest.mark.parametrize("gb", [11.0, 11.99, 15.44])
def test_kiyo_on_a_gpu_under_20_gb_restores_one_clip_at_a_time(card, gb):
    card(gb)
    remaster._kiyo_small_gpu(remaster.RemasterConfig())
    assert os.environ["KUKKIRI_PRIMARY_BATCH"] == "1" and os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "2"


def test_a_24_gb_gpu_keeps_the_defaults(card):
    card(23.99)
    remaster._kiyo_small_gpu(remaster.RemasterConfig())
    assert not any(k in os.environ for k in AUTO)


def test_set_values_win(card, monkeypatch):
    card(15.44)
    monkeypatch.setenv("KUKKIRI_PRIMARY_BATCH", "4")
    monkeypatch.setenv("KUKKIRI_FRAME_BUDGET_GB", "3")
    remaster._kiyo_small_gpu(remaster.RemasterConfig())
    assert os.environ["KUKKIRI_PRIMARY_BATCH"] == "4" and os.environ["KUKKIRI_FRAME_BUDGET_GB"] == "3"


def test_kiyo_ltx_picks_its_own(card):
    card(15.44)
    remaster._kiyo_small_gpu(remaster.RemasterConfig(ltx=True))
    assert not any(k in os.environ for k in AUTO)


@pytest.mark.parametrize("gb", [6.0, 8.0])
def test_a_card_under_10_5_gb_is_left_to_its_own_settings(card, gb):
    card(gb)
    remaster._kiyo_small_gpu(remaster.RemasterConfig())
    assert not any(k in os.environ for k in AUTO)


def test_a_gpu_memory_limit_counts_as_the_card(card, monkeypatch):
    card(31.5)
    monkeypatch.setenv("KUKKIRI_GPU_MEMORY_GB", "16")
    remaster._kiyo_small_gpu(remaster.RemasterConfig())
    assert os.environ["KUKKIRI_PRIMARY_BATCH"] == "1"
