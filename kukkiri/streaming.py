from __future__ import annotations

import os
import queue
import threading
import time

import numpy as np

from kukkiri import limits
from kukkiri.constants import RESTORE_CROP_SIZE
from kukkiri.device import cuda_record, cuda_stream, gpu_lock, on_stream
from kukkiri.geometry import (
    BLEND_GRID,
    CLIP,
    SEAM,
    ClipCanvas,
    blend_alpha,
    blend_mask,
    build_clip_canvas,
    build_clip_canvas_gpu,
    build_fixed_canvas_gpu,
    fixed_canvas_layout,
    keep_lead,
    lead_canvas,
    mosaic_block,
    seam_weights,
    uncanvas_frame,
)
from kukkiri.tracker import Track

CANVAS_SIZE = RESTORE_CROP_SIZE

__all__ = ["CANVAS_SIZE", "ClipCanvas", "JobSource", "SpanEmitter", "restore_stream", "uncanvas_frame"]


class SpanEmitter:

    def __init__(self, clip: int = CLIP, seam: int = SEAM, min_length: int = 1):
        self.clip, self.seam, self.min_length = clip, seam, min_length
        self._next: dict[int, int] = {}

    def next_start(self, tr: Track) -> int:
        return self._next.get(tr.track_id, tr.start)

    def poll(self, tr: Track, confirmed: int) -> list[tuple]:
        jobs = []
        if confirmed - tr.start + 1 < self.min_length:
            return jobs
        while True:
            s = self.next_start(tr)
            e = s + self.clip - 1
            if confirmed <= e:
                return jobs
            sp = list(range(s, e + 1))
            jobs.append((e, tr, sp, seam_weights(sp, tr.track_id in self._next, True, self.seam)))
            self._next[tr.track_id] = e + 1 - self.seam

    def close(self, tr: Track) -> list[tuple]:
        s = self.next_start(tr)
        has_parent = tr.track_id in self._next
        self._next.pop(tr.track_id, None)
        e = min(s + self.clip - 1, tr.end)
        sp = list(range(s, e + 1))
        return [(e, tr, sp, seam_weights(sp, has_parent, False, self.seam))]


def _accumulate_job_gpu(track: Track, sp, wts, cc, restored, scale, acc: dict) -> None:
    for k, fi in enumerate(sp):
        w = wts.get(fi, 0.0)
        if w <= 0:
            continue
        canvas = restored[k].clone()
        part = (w, canvas, cc.pads[k], cc.sizes[k], cc.rects[k], (cc.fish[k],) if cc.fish else None, cc.eye, scale)
        acc.setdefault((track.track_id, fi), []).append(part)


def _crop(canvas, pads, sizes, rect, fish, eye, scale):
    import torch.nn.functional as F

    top, left = pads
    th, tw = sizes
    x0, y0, x1, y1 = rect
    if fish is not None:
        from kukkiri.vr import from_canvas

        return from_canvas(canvas, rect, fish[0], eye)
    crop = canvas[top * scale : (top + th) * scale, left * scale : (left + tw) * scale]
    crop = crop.permute(2, 0, 1)[None].float()
    if x1 - x0 > crop.shape[-1]:
        return F.interpolate(crop, size=(y1 - y0, x1 - x0), mode="bicubic", align_corners=False)[0]
    return F.interpolate(crop, size=(y1 - y0, x1 - x0), mode="area")[0]


def _sum_crops(parts):
    if len(parts) == 1:
        _, canvas, pads, sizes, rect, fish, eye, scale = parts[0]
        return _crop(canvas, pads, sizes, rect, fish, eye, scale), None, rect
    s = tot = old = None
    for w, canvas, pads, sizes, rect, fish, eye, scale in parts:
        crop = _crop(canvas, pads, sizes, rect, fish, eye, scale)
        if s is None:
            s, tot, old = w * crop, w, rect
            continue
        if old == rect:
            s, tot = s + w * crop, tot + w
            continue
        u = (min(old[0], rect[0]), min(old[1], rect[1]), max(old[2], rect[2]), max(old[3], rect[3]))
        s2 = crop.new_zeros((3, u[3] - u[1], u[2] - u[0]))
        t2 = crop.new_zeros((1, u[3] - u[1], u[2] - u[0]))
        for r, add, wt in ((old, s, tot), (rect, w * crop, w)):
            ys, xs = slice(r[1] - u[1], r[3] - u[1]), slice(r[0] - u[0], r[2] - u[0])
            s2[:, ys, xs] += add
            t2[:, ys, xs] += wt
        s, tot, old = s2, t2, u
    return s, tot, old


MATCH_MEAN_CAP = 5.0
MATCH_MEAN_BLOCKS = 5.0


def _gauss(x, sigma: float):
    import torch
    import torch.nn.functional as F

    r = max(1, int(3 * sigma + 0.5))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def _match_local_mean(crop, region, valid, sigma: float):
    import torch
    import torch.nn.functional as F

    h, w = crop.shape[-2:]
    step = max(1, int(round(sigma / 4)))
    small = (max(1, -(-h // step)), max(1, -(-w // step)))
    wgt = torch.ones_like(crop[:1]) if valid is None else valid.to(crop.dtype)
    diff = F.interpolate(((crop - region) * wgt)[None], size=small, mode="area")
    den = F.interpolate(wgt[None], size=small, mode="area")
    field = _gauss(diff, sigma / step) / _gauss(den, sigma / step).clamp_min(1e-3)
    field = field.clamp(-MATCH_MEAN_CAP, MATCH_MEAN_CAP)
    return crop - F.interpolate(field, size=(h, w), mode="bilinear", align_corners=False)[0]


def _match_mean_blocks() -> float:
    try:
        return max(0.0, float(os.environ.get("KUKKIRI_MATCH_MEAN", MATCH_MEAN_BLOCKS)))
    except ValueError:
        return MATCH_MEAN_BLOCKS


def _alpha_on(mask, rect, frame_hw, device, made=None):
    import cv2
    import torch
    import torch.nn.functional as F

    if mask is None:
        return torch.from_numpy(blend_mask(mask, rect, frame_hw)).to(device).permute(2, 0, 1)
    a = made[2].result() if made is not None and made[0] is mask and made[1] == rect else blend_alpha(mask, rect, frame_hw)
    hw = (rect[3] - rect[1], rect[2] - rect[0])
    if device.type != "cuda":
        if a.shape != hw:
            a = cv2.resize(a, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(a).to(device)[None]
    a = torch.from_numpy(a).to(device)[None]
    return a if a.shape[1:] == hw else F.interpolate(a[None], size=hw, mode="bilinear", align_corners=False)[0]


ALPHAS_AHEAD_MB = 256


class AlphasAhead:

    def __init__(self, frame_hw: tuple[int, int]):
        from concurrent.futures import ThreadPoolExecutor

        self.frame_hw = frame_hw
        self._f = max(1, mosaic_block(frame_hw[0]) // BLEND_GRID)
        self._room = ALPHAS_AHEAD_MB * 2**20
        self._made: dict = {}
        self._waiting: dict = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="kukkiri-mask")

    def put(self, tr, sp, wts, cc) -> None:
        with self._lock:
            for k, fi in enumerate(sp):
                mask = tr.masks.get(fi)
                if mask is None or wts.get(fi, 0.0) <= 0:
                    continue
                key, rect = (tr.track_id, fi), cc.rects[k]
                got = self._made.get(key) or self._waiting.get(key)
                if got is not None and got[0] is mask and got[1] == rect:
                    continue
                self._drop(key)
                x0, y0, x1, y1 = rect
                self._waiting[key] = (mask, rect, 4 * -(-(y1 - y0) // self._f) * -(-(x1 - x0) // self._f))
            self._start()

    def take(self, key):
        with self._lock:
            made = self._drop(key)
            self._start()
        return made

    def close(self, cancel: bool = False) -> None:
        self._pool.shutdown(wait=False, cancel_futures=cancel)

    def _drop(self, key):
        self._waiting.pop(key, None)
        made = self._made.pop(key, None)
        if made is not None:
            self._room += made[3]
        return made

    def _start(self) -> None:
        while self._waiting:
            key = next(iter(self._waiting))
            mask, rect, size = self._waiting[key]
            if size > self._room and self._made:
                return
            del self._waiting[key]
            self._room -= size
            self._made[key] = (mask, rect, self._pool.submit(blend_alpha, mask, rect, self.frame_hw), size)


def _layer_over(layer: dict, rect, crop, m, frame_hw) -> None:
    import torch

    if not layer:
        layer["color"] = torch.zeros((3, *frame_hw), device=crop.device)
        layer["alpha"] = torch.zeros((1, *frame_hw), device=crop.device)
    x0, y0, x1, y1 = rect
    layer.setdefault("rects", []).append(rect)
    for name, over in (("color", crop), ("alpha", 1.0)):
        layer[name][:, y0:y1, x0:x1] = layer[name][:, y0:y1, x0:x1] * (1.0 - m) + over * m


def _blend_frame_gpu(fi: int, tracks: "list[Track]", acc: dict, frame: np.ndarray, frame_hw, layer: dict | None = None,
                     ahead: AlphasAhead | None = None) -> bool:
    import torch

    touched = False
    block = mosaic_block(frame_hw[0])
    sigma = _match_mean_blocks() * block
    cover = None
    for tr in tracks:
        key = (tr.track_id, fi)
        made = ahead.take(key) if ahead is not None else None
        if key not in acc:
            continue
        s, tot, rect = _sum_crops(acc.pop(key))
        x0, y0, x1, y1 = rect
        fix = fi in tr.ltx_frames
        m = _alpha_on(tr.masks.get(fi), rect, frame_hw, s.device, made)
        valid = None
        if isinstance(tot, torch.Tensor):
            crop = s / tot.clamp_min(1e-6)
            valid = tot > 0
            m = m * valid
        else:
            crop = s if tot is None else s / max(tot, 1e-6)
        w = tr.fade.get(fi)
        if w is not None:
            c = cover[:, y0:y1, x0:x1] if cover is not None else torch.zeros_like(m[:1])
            m = m * (w + (1.0 - w) * (1.0 - c))
        elif any(fi in t.fade for t in tracks):
            if cover is None:
                cover = torch.zeros((1, *frame_hw), device=s.device)
            cover[:, y0:y1, x0:x1] = torch.maximum(cover[:, y0:y1, x0:x1], m[:1])
        if isinstance(frame, torch.Tensor):
            region = frame[y0:y1, x0:x1].permute(2, 0, 1).float()
            if fix and sigma > 0:
                crop = _match_local_mean(crop, region, valid, sigma)
            if layer is not None:
                _layer_over(layer, rect, crop, m, frame_hw)
            frame[y0:y1, x0:x1] = torch.lerp(region, crop, m).round_().clamp_(0, 255).to(torch.uint8).permute(1, 2, 0)
            touched = True
            continue
        region = torch.from_numpy(np.ascontiguousarray(frame[y0:y1, x0:x1])).to(crop.device).permute(2, 0, 1).float()
        if fix and sigma > 0:
            crop = _match_local_mean(crop, region, valid, sigma)
        if layer is not None:
            _layer_over(layer, rect, crop, m, frame_hw)
        out = (region * (1.0 - m) + crop * m).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).contiguous()
        frame[y0:y1, x0:x1] = out.cpu().numpy()
        touched = True
    return touched


class JobSource:

    def __init__(self, n_frames: int, maxsize: int = 0):
        import queue
        import threading

        self.q: queue.Queue = queue.Queue(maxsize)
        self.lock = threading.Lock()
        self.pending = np.zeros(n_frames, np.int32)
        self.by_frame: dict[int, list[Track]] = {}
        self.frontier = 0
        self.n_jobs = 0
        self.aborted = False

    def put(self, job: tuple) -> None:
        _, tr, sp, _ = job
        with self.lock:
            for fi in sp:
                self.pending[fi] += 1
                lst = self.by_frame.setdefault(fi, [])
                if tr not in lst:
                    lst.append(tr)
        self.n_jobs += 1
        if not self._put(job):
            raise RuntimeError("the restore stopped")

    def advance(self, frontier: int) -> None:
        self.frontier = max(self.frontier, frontier)

    def close(self, n_frames: int) -> None:
        self.frontier = n_frames
        self._put(None)

    def abort(self) -> None:
        self.aborted = True

    def _put(self, item) -> bool:
        while not self.aborted:
            try:
                self.q.put(item, timeout=0.5)
                return True
            except queue.Full:
                pass
        return False


def routes_to_ltx(tr, sp, min_size: float, frame_h: int) -> bool:
    sides = [max(b[2] - b[0], b[3] - b[1]) for b in (tr.boxes.get(i) for i in sp) if b is not None]
    return bool(sides) and max(sides) >= min_size * frame_h


class StreamStalled(RuntimeError):
    pass


IDLE_GB = 3
IDLE_TIGHT = 0.8
IDLE_EVERY_S = 30.0
IDLE_CHECK_S = 5.0
_idle_last = [0.0, 0.0]


def _hand_back_idle() -> None:
    import torch

    if not torch.cuda.is_available() or torch.cuda.memory_reserved() - torch.cuda.memory_allocated() <= IDLE_GB * 2**30:
        return
    now = time.monotonic()
    if now - _idle_last[0] < IDLE_EVERY_S or now - _idle_last[1] < IDLE_CHECK_S:
        return
    _idle_last[1] = now
    share = limits.torch_share(limits.gpu_memory_cap()) * 2**30
    if 0 < share < torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory:
        used, budget = torch.cuda.memory_reserved(), share
    else:
        free, total = torch.cuda.mem_get_info()
        used, budget = total - free, total
    if used < IDLE_TIGHT * budget:
        return
    _idle_last[0] = now
    torch.cuda.empty_cache()

def restore_stream(source: JobSource, frames, restorer, sink, min_ahead: int = 2 * CLIP, layer_sink=None) -> set[int]:
    pending, by_frame = source.pending, source.by_frame
    frame_hw = getattr(frames, "hw", None) or frames[0].shape[:2]
    acc: dict = {}
    ahead = AlphasAhead(frame_hw)
    touched: set[int] = set()
    nxt = 0

    import time as _time

    tstats: dict = {
        "q2_wait": 0.0,
        "accumulate": 0.0,
        "flush": 0.0,
        "blend": 0.0,
        "sink": 0.0,
        "frames": 0,
        "groups": {},
    }
    release = getattr(frames, "release", None)

    import torch

    def flush() -> None:
        nonlocal nxt
        while nxt < source.frontier and pending[nxt] == 0:
            f = frames[nxt]
            if isinstance(f, torch.Tensor):
                cuda_record(f)
            t0 = _time.time()
            with source.lock:
                trs = by_frame.pop(nxt, ())
            layer = {} if layer_sink else None
            if trs and _blend_frame_gpu(nxt, sorted(trs, key=lambda t: (nxt in t.fade, t.start, t.track_id)), acc, f, frame_hw,
                                        layer, ahead):
                touched.add(nxt)
            if layer_sink:
                layer_sink(nxt, layer)
            t1 = _time.time()
            sink(nxt, f)
            tstats["blend"] += t1 - t0
            tstats["sink"] += _time.time() - t1
            tstats["frames"] += 1
            if release is not None:
                release(nxt)
            nxt += 1

    import queue
    import threading

    refiner = getattr(restorer, "refiner", None)
    device = getattr(frames, "device", None) or getattr(restorer, "device", "cuda")
    q1: queue.Queue = queue.Queue(maxsize=2)
    q2: queue.Queue = queue.Queue(maxsize=2)
    err: list[BaseException] = []

    def refine_stage() -> None:
        try:
            stream = torch.cuda.Stream() if torch.cuda.is_available() else None
            while not err:
                try:
                    item = q1.get(timeout=1)
                except queue.Empty:
                    continue
                if item is None:
                    while not err:
                        try:
                            q2.put(None, timeout=5)
                            return
                        except queue.Full:
                            continue
                    return
                tr, sp, wts, cc, restored = item
                scale = 1
                if refiner is not None:
                    with torch.cuda.stream(stream):
                        restored = refiner.refine_clip(restored, to_numpy=False)
                        stream.synchronize()
                    scale = refiner.scale
                else:
                    with on_stream(stream):
                        restored = torch.from_numpy(restored).to(device)
                        if stream is not None:
                            stream.synchronize()
                while not err:
                    try:
                        q2.put((tr, sp, wts, cc, restored, scale), timeout=5)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            err.append(e)
            try:
                q2.put(None, timeout=1)
            except queue.Full:
                pass

    def tail_stage() -> None:
        try:
            with cuda_stream(priority=-1):
                while True:
                    t0 = _time.time()
                    try:
                        item = q2.get(timeout=0.2)
                    except queue.Empty:
                        tstats["q2_wait"] += _time.time() - t0
                        if err:
                            return
                        flush()
                        continue
                    tstats["q2_wait"] += _time.time() - t0
                    if item is None or err:
                        if torch.cuda.is_available():
                            torch.cuda.current_stream().synchronize()
                        return
                    tr, sp, wts, cc, restored, scale = item
                    cuda_record(restored)
                    t0 = _time.time()
                    _accumulate_job_gpu(tr, sp, wts, cc, restored, scale, acc)
                    tstats["accumulate"] += _time.time() - t0
                    with source.lock:
                        for fi in sp:
                            pending[fi] -= 1
                    t0 = _time.time()
                    flush()
                    tstats["flush"] += _time.time() - t0
        except BaseException as e:
            err.append(e)

    stall_s = float(os.environ.get("KUKKIRI_STALL_S", "900")) / limits.gpu_time()
    stop_watch = threading.Event()

    def watchdog() -> None:
        from kukkiri import health

        last, since = -1, _time.time()
        tick = since
        health.start_heartbeat()
        while not stop_watch.wait(5):
            if err:
                return
            now = _time.time()
            if now - tick > 60:
                since += now - tick
            tick = now
            health.set_progress("restoring frame", nxt, len(frames))
            if nxt != last:
                last, since = nxt, _time.time()
            elif _time.time() - since > stall_s:
                import faulthandler
                import sys

                msg = (
                    f"restore stalled: no frame finished for {stall_s:.0f} s at frame {nxt} (frontier "
                    f"{source.frontier}, decoded {getattr(frames, 'decoded', '?')}, frames {len(frames)})"
                )
                if sys.stderr is not None:
                    print(msg + "; memory: " + health.sample() + "; thread stacks follow", file=sys.stderr, flush=True)
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                err.append(StreamStalled(msg))
                return

    threads = [threading.Thread(target=refine_stage, daemon=True), threading.Thread(target=tail_stage, daemon=True)]
    for th in threads:
        th.start()
    threading.Thread(target=watchdog, daemon=True).start()
    B = max(1, int(os.environ.get("KUKKIRI_PRIMARY_BATCH", "8")))
    if hasattr(restorer, "graph_batch"):
        restorer.graph_batch = B

    max_ahead = max(
        min_ahead, int(float(os.environ.get("KUKKIRI_FRAME_BUDGET_GB", "6")) * 2**30 // (frame_hw[0] * frame_hw[1] * 3))
    )

    ltx = getattr(restorer, "ltx", None)

    leads: dict[tuple, dict] = {}

    def large(tr, sp) -> bool:
        return routes_to_ltx(tr, sp, restorer.ltx_min_size, frame_hw[0])

    def run_group(group) -> None:
        _bcc = (
            build_clip_canvas_gpu
            if getattr(frames, "device", None) is not None or isinstance(frames[group[0][2][0]], torch.Tensor)
            else build_clip_canvas
        )
        to_ltx = [ltx is not None and large(tr, sp) for _, tr, sp, _ in group]
        ccs, outs = [None] * len(group), [None] * len(group)
        small = [k for k, t in enumerate(to_ltx) if not t]
        if small:
            for k in small:
                _, tr, sp, _ = group[k]
                ccs[k] = _bcc(tr, sp, frames, CANVAS_SIZE)
                ahead.put(tr, sp, group[k][3], ccs[k])
            token = limits.begin()
            try:
                with gpu_lock():
                    if hasattr(restorer, "restore_canvases"):
                        res = restorer.restore_canvases([ccs[k].crops for k in small])
                    else:
                        res = [restorer.restore_canvas(ccs[k].crops) for k in small]
            finally:
                limits.end(token)
            for k, r in zip(small, res):
                outs[k] = r
        for k in (k for k, t in enumerate(to_ltx) if t):
            _, tr, sp, wts = group[k]
            tr.ltx_frames.update(sp)
            prev = leads.pop((tr.track_id, sp[0]), None)
            if getattr(ltx, "needs_pixels", True) or getattr(tr, "fisheye", None):
                ccs[k] = build_fixed_canvas_gpu(tr, sp, frames, ltx.canvas)
            else:
                ccs[k] = fixed_canvas_layout(tr, sp, frame_hw, ltx.canvas)
            ahead.put(tr, sp, wts, ccs[k])
            if getattr(ltx, "needs_pixels", True) and not getattr(tr, "fisheye", None):
                lead = lead_canvas(prev, ccs[k], frames, ltx.canvas) if prev else None
                outs[k] = ltx.restore_clip(tr, sp, ccs[k], lead)
                if wts.get(sp[-1], 1.0) < 1.0:
                    leads[(tr.track_id, sp[-1] - SEAM + 1)] = keep_lead(ccs[k], outs[k])
            else:
                outs[k] = ltx.restore_clip(tr, sp, ccs[k])
        for k in small:
            leads.pop((group[k][1].track_id, group[k][2][0]), None)
        tstats["groups"][len(group)] = tstats["groups"].get(len(group), 0) + 1
        _hand_back_idle()
        for (_, tr, sp, wts), cc, restored in zip(group, ccs, outs):
            while not err:
                try:
                    q1.put((tr, sp, wts, cc, restored), timeout=5)
                    break
                except queue.Full:
                    continue

    full: list = []

    def run_full() -> None:
        nonlocal full
        grp, full = full, []
        while grp[0][0] - nxt > max_ahead and not err:
            _time.sleep(0.02)
        run_group(grp)

    def make_room(end: int) -> None:
        while end - nxt > max_ahead and not err:
            if full:
                run_full()
            else:
                _time.sleep(0.02)

    try:
        while not err:
            try:
                job = source.q.get(timeout=0.5)
            except queue.Empty:
                if full:
                    run_full()
                continue
            if job is None:
                break
            if len(job[2]) == CLIP:
                full.append(job)
                if len(full) == B:
                    run_full()
            else:
                if ltx is not None and any(j[1] is job[1] for j in full):
                    run_full()
                make_room(job[0])
                run_group([job])
        if full and not err:
            run_full()
    except BaseException as e:
        err.append(e)
        ahead.close(cancel=True)
        stop_watch.set()
        for th in threads:
            th.join(timeout=30)
        raise
    while True:
        try:
            q1.put(None, timeout=5)
            break
        except queue.Full:
            if err:
                break
    for th in threads:
        while th.is_alive() and not err:
            th.join(timeout=1)
        th.join(timeout=30 if err else None)
    stop_watch.set()
    if err:
        ahead.close(cancel=True)
        raise err[0]
    flush()
    ahead.close()
    if os.environ.get("KUKKIRI_TIMING"):
        print("tail timing", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in tstats.items()}, flush=True)
    return touched
