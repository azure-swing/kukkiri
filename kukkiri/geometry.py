from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from kukkiri.device import Device, pick

Box = tuple[int, int, int, int]

MARGIN_BLOCKS = 2
SMOOTH = 3
CLIP = 96
SEAM = 12
LEAD = 8 * ((SEAM - 1) // 8) + 1
LOOKBACK = 12
BLOCK_FRAC = 1 / 36


@dataclass
class ClipCanvas:
    frames: list[int]
    rects: list[Box]
    scale_hw: tuple[float, float]
    sizes: list[tuple[int, int]]
    pads: list[tuple[int, int]]
    crops: np.ndarray
    fish: list | None = None
    eye: int = 0


def mosaic_block(frame_h: int) -> int:
    return max(2, int(round(frame_h * BLOCK_FRAC)))


def frame_window(track, i: int, frame_hw: tuple[int, int], canvas: int) -> Box:
    fh, fw = frame_hw
    lo, hi = getattr(track, "bounds", None) or (0, fw)
    hist = [track.boxes[j] for j in range(max(track.start, i - LOOKBACK), i + 1) if j in track.boxes]
    big = max(max(b[2] - b[0], b[3] - b[1]) for b in hist)
    side = int(min(max(big + 2 * MARGIN_BLOCKS * mosaic_block(fh), canvas), max(fh, hi - lo)))
    sx, sy = min(side, hi - lo), min(side, fh)
    near = hist[-SMOOTH:]
    cx = sum((b[0] + b[2]) / 2 for b in near) / len(near)
    cy = sum((b[1] + b[3]) / 2 for b in near) / len(near)
    x0 = min(max(int(round(cx - sx / 2)), lo), hi - sx)
    y0 = min(max(int(round(cy - sy / 2)), 0), fh - sy)
    return (x0, y0, x0 + sx, y0 + sy)


def _fit(rect: Box, s: float, size: int):
    x0, y0, x1, y1 = rect
    th, tw = min(size, max(1, int(round((y1 - y0) * s)))), min(size, max(1, int(round((x1 - x0) * s))))
    return (th, tw), ((size - th) // 2, (size - tw) // 2)


def _windows_and_scale(track, frames_idx, frame_hw, size):
    rects = [frame_window(track, i, frame_hw, size) for i in frames_idx]
    return rects, size / max(max(r[2] - r[0], r[3] - r[1]) for r in rects)


def build_clip_canvas(track, frames_idx: list[int], frames, size: int) -> ClipCanvas:
    hw = getattr(frames, "hw", None) or frames[0].shape[:2]
    rects, s = _windows_and_scale(track, frames_idx, hw, size)
    sizes, pads, crops = [], [], []
    for i, (x0, y0, x1, y1) in zip(frames_idx, rects):
        (th, tw), (top, left) = _fit((x0, y0, x1, y1), s, size)
        crop = cv2.resize(frames[i][y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        crops.append(cv2.copyMakeBorder(crop, top, size - th - top, left, size - tw - left, cv2.BORDER_REPLICATE))
        sizes.append((th, tw))
        pads.append((top, left))
    return ClipCanvas(list(frames_idx), rects, (s, s), sizes, pads, np.stack(crops))


def build_clip_canvas_gpu(track, frames_idx: list[int], frames, size: int) -> ClipCanvas:
    hw = getattr(frames, "hw", None) or tuple(frames[0].shape[:2])
    rects, s = _windows_and_scale(track, frames_idx, hw, size)
    return _canvas_gpu(frames_idx, frames, size, rects, s, getattr(track, "fisheye", None))


def clip_window(track, frames_idx: list[int], frame_hw: tuple[int, int]) -> Box:
    fh, fw = frame_hw
    lo, hi = getattr(track, "bounds", None) or (0, fw)
    boxes = [track.boxes[i] for i in frames_idx if i in track.boxes] or [track.boxes[max(track.boxes)]]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    side = max(x1 - x0, y1 - y0) + 2 * MARGIN_BLOCKS * mosaic_block(fh)
    sx, sy = min(side, hi - lo), min(side, fh)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    wx = min(max(int(round(cx - sx / 2)), lo), hi - sx)
    wy = min(max(int(round(cy - sy / 2)), 0), fh - sy)
    return (wx, wy, wx + sx, wy + sy)


def build_fixed_canvas_gpu(track, frames_idx: list[int], frames, size: int) -> ClipCanvas:
    hw = getattr(frames, "hw", None) or tuple(frames[0].shape[:2])
    rect = clip_window(track, frames_idx, hw)
    s = size / max(rect[2] - rect[0], rect[3] - rect[1])
    return _canvas_gpu(frames_idx, frames, size, [rect] * len(frames_idx), s, getattr(track, "fisheye", None))


def fixed_canvas_layout(track, frames_idx: list[int], frame_hw: tuple[int, int], size: int) -> ClipCanvas:
    rect = clip_window(track, frames_idx, frame_hw)
    s = size / max(rect[2] - rect[0], rect[3] - rect[1])
    th_tw, pad = _fit(rect, s, size)
    n = len(frames_idx)
    return ClipCanvas(list(frames_idx), [rect] * n, (s, s), [th_tw] * n, [pad] * n, None)


def _canvas_gpu(frames_idx: list[int], frames, size: int, rects: list[Box], s: float, fisheye: int | None = None):
    import torch
    import torch.nn.functional as F

    if fisheye:
        from kukkiri.vr import to_canvas

        crops, boxes = [], []
        for i, rect in zip(frames_idx, rects):
            f = frames[i]
            f = f if isinstance(f, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(f)).cuda()
            c, box = to_canvas(f, rect, size, fisheye)
            crops.append(c)
            boxes.append(box)
        n = len(rects)
        return ClipCanvas(list(frames_idx), rects, (s, s), [(size, size)] * n, [(0, 0)] * n, torch.stack(crops), boxes,
                          fisheye)
    sizes, pads, crops = [], [], []
    for i, (x0, y0, x1, y1) in zip(frames_idx, rects):
        (th, tw), (top, left) = _fit((x0, y0, x1, y1), s, size)
        f = frames[i]
        if not isinstance(f, torch.Tensor):
            f = torch.from_numpy(np.ascontiguousarray(f))
            f = f.cuda() if pick() is Device.CUDA else f
        crop = f[y0:y1, x0:x1].permute(2, 0, 1)[None].float()
        if s < 1:
            crop = F.interpolate(crop, size=(th, tw), mode="area")
        else:
            crop = F.interpolate(crop, size=(th, tw), mode="bicubic", align_corners=False)
        crop = F.pad(crop, (left, size - tw - left, top, size - th - top), mode="replicate")
        crops.append(crop[0].round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0))
        sizes.append((th, tw))
        pads.append((top, left))
    return ClipCanvas(list(frames_idx), rects, (s, s), sizes, pads, torch.stack(crops))


def keep_lead(cc: ClipCanvas, restored) -> dict:
    first = len(cc.frames) - SEAM
    return {cc.frames[j]: (cc.rects[j], cc.pads[j], cc.sizes[j], np.array(restored[j]) if isinstance(restored, np.ndarray)
                           else restored[j].clone()) for j in range(first, first + LEAD)}


def lead_canvas(prev: dict, cc: ClipCanvas, frames, size: int):
    import torch
    import torch.nn.functional as F

    idx = cc.frames[:LEAD]
    if len(idx) < LEAD or any(i not in prev for i in idx):
        return None
    dev = cc.crops.device if isinstance(cc.crops, torch.Tensor) else torch.device("cpu")
    out = []
    for i, (nx0, ny0, nx1, ny1) in zip(idx, cc.rects):
        (x0, y0, x1, y1), (top, left), (th, tw), r = prev[i]
        f = frames[i]
        f = f if isinstance(f, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(f))
        win = f[ny0:ny1, nx0:nx1].to(dev).clone()
        ax0, ay0, ax1, ay1 = max(x0, nx0), max(y0, ny0), min(x1, nx1), min(y1, ny1)
        if ax1 > ax0 and ay1 > ay0:
            crop = torch.as_tensor(r).to(dev)[top : top + th, left : left + tw].permute(2, 0, 1)[None].float()
            mode = dict(mode="bicubic", align_corners=False) if x1 - x0 > tw else dict(mode="area")
            crop = F.interpolate(crop, size=(y1 - y0, x1 - x0), **mode)[0].round().clamp(0, 255).to(torch.uint8)
            win[ay0 - ny0 : ay1 - ny0, ax0 - nx0 : ax1 - nx0] = crop.permute(1, 2, 0)[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0]
        out.append(_canvas_gpu([0], [win], size, [(0, 0, nx1 - nx0, ny1 - ny0)], cc.scale_hw[0]).crops[0])
    return torch.stack(out)


def uncanvas_frame(cc: ClipCanvas, k: int, restored: np.ndarray, scale: int = 1) -> np.ndarray:
    top, left = cc.pads[k]
    th, tw = cc.sizes[k]
    x0, y0, x1, y1 = cc.rects[k]
    crop = restored[top * scale : (top + th) * scale, left * scale : (left + tw) * scale]
    up = (x1 - x0) > crop.shape[1]
    return cv2.resize(crop, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC if up else cv2.INTER_AREA)


def clip_spans(start: int, end: int, clip: int = CLIP, seam: int = SEAM) -> list[list[int]]:
    spans, s = [], start
    while True:
        e = min(s + clip - 1, end)
        spans.append(list(range(s, e + 1)))
        if e == end:
            return spans
        s = e + 1 - seam


def _ramp(n: int) -> list[float]:
    return [0.5 - 0.5 * float(np.cos(np.pi * (j + 0.5) / n)) for j in range(n)]


def seam_weights(sp: list[int], has_parent: bool, has_child: bool, seam: int = SEAM) -> dict[int, float]:
    w = {f: 1.0 for f in sp}
    r = _ramp(seam)
    if has_parent:
        for j, f in enumerate(sp[:seam]):
            w[f] *= r[j]
    if has_child:
        for j, f in enumerate(sp[-seam:]):
            w[f] *= 1.0 - r[j]
    return w


def clip_weights(spans: list[list[int]], seam: int = SEAM) -> list[dict[int, float]]:
    return [seam_weights(sp, k > 0, k < len(spans) - 1, seam) for k, sp in enumerate(spans)]


def _region_under(mask_full: np.ndarray, rect: Box, frame_hw: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = rect
    fh, fw = frame_hw
    gh, gw = mask_full.shape[:2]
    if (gh, gw) == (fh, fw):
        return mask_full[y0:y1, x0:x1].astype(np.float32)
    sx, sy = gw / fw, gh / fh
    gx0, gy0 = max(0, int(np.floor(x0 * sx)) - 1), max(0, int(np.floor(y0 * sy)) - 1)
    gx1, gy1 = min(gw, int(np.ceil(x1 * sx)) + 1), min(gh, int(np.ceil(y1 * sy)) + 1)
    sub = mask_full[gy0:gy1, gx0:gx1].astype(np.float32)
    size = (max(1, int(round((gx1 - gx0) / sx))), max(1, int(round((gy1 - gy0) / sy))))
    up = cv2.resize(sub, size, interpolation=cv2.INTER_LINEAR)
    ox, oy = int(round(x0 - gx0 / sx)), int(round(y0 - gy0 / sy))
    out = np.zeros((y1 - y0, x1 - x0), np.float32)
    part = up[oy : oy + (y1 - y0), ox : ox + (x1 - x0)]
    out[: part.shape[0], : part.shape[1]] = part
    return out


MOSAIC_EDGE_RATIO = 3.0
MOSAIC_EDGE_REPEAT = 0.3


def looks_mosaic(frame, grid_mask: np.ndarray) -> bool:
    import torch

    if frame is None or not grid_mask.any():
        return False
    ys, xs = np.nonzero(grid_mask)
    gh, gw = grid_mask.shape
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = ys.min() * h // gh, (ys.max() + 1) * h // gh, xs.min() * w // gw, (xs.max() + 1) * w // gw
    b = mosaic_block(h)
    if y1 - y0 < 3 * b or x1 - x0 < 3 * b:
        return False
    crop = frame[y0:y1, x0:x1]
    crop = crop if isinstance(crop, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(crop))
    g = crop.float().mean(-1).cpu().numpy()
    rows = (np.arange(y0, y1) * gh // h)[:, None]
    cols = (np.arange(x0, x1) * gw // w)[None, :]
    sel = grid_mask[rows, cols]
    ratios, repeats, hits = [], [], []
    for ax in (1, 0):
        d = np.abs(np.diff(g, axis=ax))
        s = sel[:, 1:] & sel[:, :-1] if ax == 1 else sel[1:] & sel[:-1]
        cnt = s.sum(axis=1 - ax)
        prof = (d * s).sum(axis=1 - ax) / np.maximum(cnt, 1)
        prof = prof[cnt > 0]
        best_ratio = best_repeat = 0.0
        best_hits = 0
        for p in (b - 1, b, b + 1):
            n = len(prof) // p
            if n < 3:
                continue
            ch = prof[: n * p].reshape(n, p)
            mean = ch.mean(0)
            ph = int(np.argmax(mean))
            best_ratio = max(best_ratio, float(mean[ph] / (np.median(mean) + 1e-3)))
            near = ch[:, max(ph - 1, 0) : ph + 2].max(1)
            step = near >= 3 * np.median(ch, axis=1) + 1
            best_repeat, best_hits = max(best_repeat, float(step.mean())), max(best_hits, int(step.sum()))
        ratios.append(best_ratio)
        repeats.append(best_repeat)
        hits.append(best_hits)
    return (sum(ratios) / 2 >= MOSAIC_EDGE_RATIO and sum(repeats) / 2 >= MOSAIC_EDGE_REPEAT
            and min(hits) >= 1 and sum(hits) >= 3)


BLEND_GRID = 8


def blend_alpha(mask_full: np.ndarray, rect: Box, frame_hw: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = rect
    b = mosaic_block(frame_hw[0])
    f = max(1, b // BLEND_GRID)
    h, w = y1 - y0, x1 - x0
    m = _region_under(mask_full, rect, frame_hw)
    if f > 1:
        m = cv2.resize(m, (max(1, -(-w // f)), max(1, -(-h // f))), interpolation=cv2.INTER_AREA)
    m = (m > (0.0 if f > 1 else 0.5)).astype(np.uint8)
    alpha = np.zeros(m.shape, np.float32)
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    if not len(ys):
        return alpha
    r = max(1, round(b / f))
    ya, yb, xa, xb = max(0, ys[0] - r - 2), ys[-1] + r + 3, max(0, xs[0] - r - 2), xs[-1] + r + 3
    m = cv2.dilate(np.ascontiguousarray(m[ya:yb, xa:xb]), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    alpha[ya:yb, xa:xb] = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) / (b / f), 0.0, 1.0)
    return alpha


def blend_mask(mask_full: np.ndarray | None, rect: Box, frame_hw: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = rect
    if mask_full is None:
        return np.ones((y1 - y0, x1 - x0, 1), np.float32)
    alpha = blend_alpha(mask_full, rect, frame_hw)
    if alpha.shape != (y1 - y0, x1 - x0):
        alpha = cv2.resize(alpha, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return alpha[..., None]
