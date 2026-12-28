import numpy as np
import pytest
import torch

from kukkiri import cli, ltx, remaster, staged
from kukkiri.device import Device
from kukkiri.geometry import CLIP, SEAM


def _card(monkeypatch, gb, amd=False):
    class Props:
        total_memory = int(gb * 2**30)

    monkeypatch.setattr(remaster.device, "pick", lambda: Device.CUDA)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: Props())
    if amd:
        monkeypatch.setenv("KUKKIRI_ROCM", "1")
    else:
        monkeypatch.delenv("KUKKIRI_ROCM", raising=False)
        monkeypatch.setattr(torch.version, "hip", None)


@pytest.mark.parametrize(("gb", "amd", "small"), [(6.0, False, True), (5.93, False, True), (7.6, False, False),
                                                  (8.0, False, False), (24.0, False, False), (6.0, True, False)])
def test_only_nvidia_cards_under_8_gb_run_small(monkeypatch, gb, amd, small):
    _card(monkeypatch, gb, amd)
    assert remaster._ltx_low_memory() is small


@pytest.mark.parametrize(("sm", "amd", "least"), [((8, 6), False, 5.5), ((12, 0), False, 5.5), ((7, 5), False, 7.5),
                                                  ((8, 6), True, 7.5)])
def test_the_least_memory_is_6_gb_on_rtx_30_and_newer_only(monkeypatch, sm, amd, least):
    _card(monkeypatch, 6.0, amd)
    monkeypatch.setattr(cli, "pick", lambda: Device.CUDA)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: sm)
    assert cli.ltx_min_vram_gb() == least


def test_the_app_still_starts_on_kiyo_ltx_from_8_gb(monkeypatch):
    gui = pytest.importorskip("kukkiri.gui")
    if gui.APP_DEFAULT_MODEL not in gui.MODELS:
        pytest.skip("kiyo-ltx is not offered here")
    assert gui._default_model(False, [(0, "GPU", 6.0)], 0) == gui.MODELS[0]
    assert gui._default_model(False, [(0, "GPU", 8.0)], 0) == gui.APP_DEFAULT_MODEL


def test_a_small_card_tiles_the_vae_in_time(monkeypatch):
    pytest.importorskip("ltx_core")
    _card(monkeypatch, 6.0)
    monkeypatch.delenv("KUKKIRI_LTX_VAE_TILES", raising=False)
    assert ltx._vae_tiles() is None
    t = ltx._vae_tiles(low_memory=True)
    assert (t.frames.tile_size, t.frames.overlap) == (40, 16)
    t = ltx._vae_tiles(low_memory=True, frames=ltx.VAE_TILE_FRAMES_WHOLE)
    assert (t.frames.tile_size, t.frames.overlap) == (32, 16)
    monkeypatch.setenv("KUKKIRI_LTX_VAE_TILES", "0")
    assert ltx._vae_tiles(low_memory=True) is None


def test_a_parked_module_is_on_the_device_only_inside_with():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = torch.nn.Linear(4, 3).to(dev)
    x = torch.ones(2, 4, device=dev)
    want = m(x).cpu()
    parked = ltx._Parked(m, dev)
    host = [cpu for _, cpu in parked.tensors]
    assert len(host) == 2 and all(t.device.type == "cpu" for t in m.parameters())
    with parked:
        assert all(t.device == x.device for t in m.parameters())
        assert torch.equal(m(x).cpu(), want)
    assert all(t.data_ptr() == cpu.data_ptr() for t, cpu in zip(m.parameters(), host))
    with pytest.raises(ValueError), parked:
        raise ValueError
    assert all(t.device.type == "cpu" for t in m.parameters())


class _Store:
    def __init__(self, n):
        g = torch.Generator().manual_seed(0)
        self.frames = [torch.randint(0, 256, (100, 100, 3), generator=g, dtype=torch.uint8) for _ in range(n)]
        self.hw, self.released = (100, 100), []

    def __getitem__(self, i):
        assert i not in self.released
        return self.frames[i]

    def iter_batches(self):
        for i in range(0, len(self.frames), 8):
            yield self.frames[i : i + 8]

    def release(self, i):
        self.released.append(i)


class _Track:
    def __init__(self, tid, n):
        self.track_id, self.boxes = tid, {i: (20, 20, 80, 80) for i in range(n)}


@pytest.mark.parametrize("early", [False, True])
def test_frames_are_released_before_a_clip_is_restored_only_when_asked(tmp_path, early):
    n = 2 * CLIP - SEAM
    a, b = list(range(CLIP)), list(range(CLIP - SEAM, n))
    tr, other = _Track(1, n), _Track(2, n)
    events = [("job", (CLIP - 1, tr, a, {})), ("job", (n - 1, tr, b, {})), ("job", (n - 1, other, b, {}))]
    store, seen = _Store(n), []

    class Ltx:
        canvas = 64

        def restore_canvas(self, crops, lead=None):
            seen.append((len(crops), lead is not None, len(store.released)))
            return np.zeros((len(crops), 64, 64, 3), np.uint8)

    out = staged.ltx_pass(events, store, Ltx(), 0.1, tmp_path, release_early=early)
    assert seen == [(CLIP, False, CLIP - SEAM if early else 0), (len(b), True, CLIP - SEAM),
                    (len(b), False, n if early else CLIP - SEAM)]
    assert sorted(out) == [(1, 0), (1, CLIP - SEAM), (2, CLIP - SEAM)]
    assert store.released == list(range(n))
