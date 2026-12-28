from types import SimpleNamespace

import numpy as np
import torch

from kukkiri.geometry import blend_mask
from kukkiri.streaming import _blend_frame_gpu, _crop, _sum_crops

HW = (1080, 1920)
RECT = (832, 412, 1088, 668)


def _mask():
    m = np.zeros((96, 96), bool)
    m[44:52, 46:50] = True
    return m


def test_one_clip_on_a_frame_is_its_window_as_it_is():
    g = torch.Generator().manual_seed(0)
    canvas = torch.randint(0, 256, (64, 64, 3), generator=g, dtype=torch.uint8)
    part = (0.4, canvas, (2, 3), (50, 40), (100, 200, 180, 300), None, None, 1)
    s, tot, rect = _sum_crops([part])
    assert tot is None and rect == part[4] and torch.equal(s, _crop(*part[1:]))
    s2, tot2, _ = _sum_crops([part, (0.6, canvas, (2, 3), (50, 40), (100, 200, 180, 300), None, None, 1)])
    assert abs(tot2 - 1.0) < 1e-6 and (s2 / tot2 - s).abs().max() < 1e-3


def test_a_blended_frame_is_within_a_level_of_the_weighted_sum():
    g = torch.Generator().manual_seed(1)
    frame = torch.randint(0, 256, (*HW, 3), generator=g, dtype=torch.uint8)
    before = frame.clone()
    m = _mask()
    track = SimpleNamespace(track_id=0, start=0, masks={0: m}, fade={}, ltx_frames=set())
    side = RECT[2] - RECT[0]
    canvas = torch.randint(0, 256, (side, side, 3), generator=g, dtype=torch.uint8)
    assert _blend_frame_gpu(0, [track], {(0, 0): [(1.0, canvas, (0, 0), (side, side), RECT, None, None, 1)]}, frame, HW)
    a = torch.from_numpy(blend_mask(m, RECT, HW))
    x0, y0, x1, y1 = RECT
    want = before[y0:y1, x0:x1].float() * (1 - a) + canvas.float() * a
    assert (frame[y0:y1, x0:x1].float() - want).abs().max() <= 0.5 + 1e-3
    out = torch.ones(HW, dtype=torch.bool)
    out[y0:y1, x0:x1] = False
    assert torch.equal(frame[out], before[out])
