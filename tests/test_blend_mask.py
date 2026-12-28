from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from kukkiri.geometry import BLEND_GRID, _region_under, blend_mask, mosaic_block


def _by_scaling(mask_full, rect, frame_hw):
    x0, y0, x1, y1 = rect
    b = mosaic_block(frame_hw[0])
    f = max(1, b // BLEND_GRID)
    h, w = y1 - y0, x1 - x0
    m = _region_under(mask_full, rect, frame_hw)
    if f > 1:
        m = cv2.resize(m, (max(1, -(-w // f)), max(1, -(-h // f))), interpolation=cv2.INTER_AREA)
    m = (m > (0.0 if f > 1 else 0.5)).astype(np.uint8)
    r = max(1, round(b / f))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    alpha = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) / (b / f), 0.0, 1.0).astype(np.float32)
    if f > 1:
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    return alpha[..., None]


def _detected():
    z = np.load(Path(__file__).parent / "data" / "blend_masks.npz")
    for bits, rect, hw in zip(z["bits"], z["rect"], z["hw"]):
        yield np.unpackbits(bits)[: 96 * 96].reshape(96, 96).astype(bool), tuple(int(v) for v in rect), tuple(int(v) for v in hw)


def _drawn(seed: int, n: int):
    rng = np.random.default_rng(seed)
    frames = ((1080, 1920), (720, 1280), (2160, 3840), (1088, 1920), (2048, 4096), (540, 960))
    for k in range(n):
        fh, fw = frames[k % len(frames)]
        gh, gw = ((96, 96), (144, 144), (108, 192))[k % 3]
        yy, xx = np.ogrid[:gh, :gw]
        m = np.zeros((gh, gw), bool)
        for _ in range(int(rng.integers(1, 4))):
            cy, cx, ry, rx = rng.uniform(0, gh), rng.uniform(0, gw), rng.uniform(0.5, gh / 4), rng.uniform(0.5, gw / 4)
            m |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < 1
        if k % 5 == 0:
            m[int(rng.integers(0, gh)), int(rng.integers(0, gw))] = True
        side = int(rng.choice([16, 40, 97, 256, 300, 511, 640, 1000, 5000]))
        w, h = min(side, fw), max(4, min(side + int(rng.integers(-5, 6)), fh))
        x0, y0 = int(rng.integers(0, fw - w + 1)), int(rng.integers(0, fh - h + 1))
        if k % 3 == 0:
            x0, y0 = int(rng.choice([0, fw - w])), int(rng.choice([0, fh - h]))
        yield m, (x0, y0, x0 + w, y0 + h), (fh, fw)


@pytest.mark.parametrize("cases", [list(_detected()), list(_drawn(1, 240))], ids=["detected", "drawn"])
def test_alpha_is_the_one_scaling_gave(cases):
    assert len(cases) >= 40
    same = 0
    for mask, rect, hw in cases:
        a, b = blend_mask(mask, rect, hw), _by_scaling(mask, rect, hw)
        assert a.shape == b.shape and a.dtype == b.dtype
        d = np.abs(a - b)
        assert d.max() <= 0.15 and d.mean() < 2e-3, (rect, hw, float(d.max()), float(d.mean()))
        same += int(d.max() == 0)
    assert same >= 0.95 * len(cases)


def test_a_single_grid_cell_keeps_its_blend():
    mask = np.zeros((96, 96), bool)
    mask[48, 48] = True
    a = blend_mask(mask, (832, 412, 1088, 668), (1080, 1920))
    assert a.shape == (256, 256, 1) and a[133, 138, 0] > 0.9 and a[0, 0, 0] == 0


def test_an_empty_mask_blends_nothing():
    assert not blend_mask(np.zeros((96, 96), bool), (100, 100, 400, 400), (1080, 1920)).any()


def test_a_mask_at_frame_size_is_read_as_before():
    mask = np.zeros((1080, 1920), bool)
    mask[500:560, 900:1000] = True
    rect = (760, 380, 1140, 680)
    assert np.array_equal(blend_mask(mask, rect, (1080, 1920)), _by_scaling(mask, rect, (1080, 1920)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_alpha_scaled_up_on_the_gpu_is_the_same():
    from kukkiri.streaming import _alpha_on

    for mask, rect, hw in list(_detected())[::4] + list(_drawn(2, 30)):
        a = _alpha_on(mask, rect, hw, torch.device("cuda")).cpu().numpy()
        b = blend_mask(mask, rect, hw).transpose(2, 0, 1)
        assert a.shape == b.shape and np.abs(a - b).max() < 1e-3
    assert _alpha_on(None, (0, 0, 4, 3), (1080, 1920), torch.device("cuda")).shape == (1, 3, 4)


def test_opencv_threads_are_put_back():
    from kukkiri.remaster import _one_opencv_thread

    before = cv2.getNumThreads()
    with _one_opencv_thread(True):
        assert cv2.getNumThreads() == 1
    assert cv2.getNumThreads() == before
    with _one_opencv_thread(False):
        assert cv2.getNumThreads() == before
