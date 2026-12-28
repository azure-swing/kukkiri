from types import SimpleNamespace

import numpy as np
import torch

from kukkiri import streaming
from kukkiri.geometry import blend_alpha, blend_mask
from kukkiri.streaming import AlphasAhead, _alpha_on, _blend_frame_gpu

HW = (1080, 1920)
RECT = (832, 412, 1088, 668)


def _mask():
    m = np.zeros((96, 96), bool)
    m[44:52, 46:50] = True
    return m


class _Made:
    def __init__(self, value):
        self.value, self.asked = value, 0

    def result(self):
        self.asked += 1
        return self.value


def test_alpha_on_the_cpu_is_blend_mask():
    m = _mask()
    a = _alpha_on(m, RECT, HW, torch.device("cpu")).numpy()
    assert np.array_equal(a, blend_mask(m, RECT, HW).transpose(2, 0, 1))
    assert _alpha_on(None, (0, 0, 4, 3), HW, torch.device("cpu")).shape == (1, 3, 4)


def test_an_alpha_made_ahead_is_used_only_for_its_mask_and_window():
    m, cpu = _mask(), torch.device("cpu")
    ready = _Made(np.full_like(blend_alpha(m, RECT, HW), 0.25))
    assert float(_alpha_on(m, RECT, HW, cpu, (m, RECT, ready)).max()) == 0.25 and ready.asked == 1
    replaced = m.copy()
    assert float(_alpha_on(replaced, RECT, HW, cpu, (m, RECT, ready)).max()) == 1.0
    moved = (RECT[0] + 3, RECT[1], RECT[2] + 3, RECT[3])
    assert float(_alpha_on(m, moved, HW, cpu, (m, RECT, ready)).max()) == 1.0 and ready.asked == 1


def _track(tid, masks):
    return SimpleNamespace(track_id=tid, start=0, masks=masks, fade={}, ltx_frames=set())


def test_the_blend_takes_the_alpha_made_ahead():
    frame = torch.zeros((*HW, 3), dtype=torch.uint8)
    m = _mask()
    track = _track(3, {5: m, 6: m})
    side = RECT[2] - RECT[0]
    part = (1.0, torch.full((side, side, 3), 200, dtype=torch.uint8), (0, 0), (side, side), RECT, None, None, 1)
    ahead = AlphasAhead(HW)
    ahead._made = {(3, 5): (m, RECT, _Made(np.full_like(blend_alpha(m, RECT, HW), 0.5)), 0), (3, 6): (m, RECT, _Made(None), 0)}
    assert _blend_frame_gpu(5, [track], {(3, 5): [part]}, frame, HW, None, ahead)
    assert frame[RECT[1] + 2, RECT[0] + 2, 0] == 100 and (3, 5) not in ahead._made
    assert not _blend_frame_gpu(6, [track], {}, frame, HW, None, ahead) and not ahead._made
    ahead.close()


def test_alphas_are_started_for_a_clip_and_only_as_many_wait_as_fit(monkeypatch):
    m = _mask()
    track = _track(1, {fi: m for fi in range(6)})
    cc = SimpleNamespace(rects=[RECT] * 6)
    one = blend_alpha(m, RECT, HW).nbytes
    monkeypatch.setattr(streaming, "ALPHAS_AHEAD_MB", 2.5 * one / 2**20)
    ahead = AlphasAhead(HW)
    ahead.put(track, list(range(6)), {fi: 1.0 for fi in range(1, 6)}, cc)
    assert sorted(ahead._made) == [(1, 1), (1, 2)] and list(ahead._waiting) == [(1, 3), (1, 4), (1, 5)]
    ahead.put(track, list(range(6)), {fi: 1.0 for fi in range(1, 6)}, cc)
    assert len(ahead._made) == 2 and len(ahead._waiting) == 3
    made = ahead.take((1, 1))
    assert made[0] is m and made[1] == RECT and np.array_equal(made[2].result(), blend_alpha(m, RECT, HW))
    assert sorted(ahead._made) == [(1, 2), (1, 3)]
    assert ahead.take((1, 5)) is None and (1, 5) not in ahead._waiting
    assert ahead.take((9, 9)) is None
    monkeypatch.setattr(streaming, "ALPHAS_AHEAD_MB", 0.001)
    big = AlphasAhead((540, 960))
    big.put(_track(2, {0: m, 1: m}), [0, 1], {0: 1.0, 1: 1.0}, SimpleNamespace(rects=[(0, 0, 960, 540)] * 2))
    assert list(big._made) == [(2, 0)] and big._made[(2, 0)][3] == 4 * 540 * 960
    ahead.close(cancel=True)
    big.close(cancel=True)
