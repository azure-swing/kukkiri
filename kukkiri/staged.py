from __future__ import annotations

import gc
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from kukkiri.errors import NotEnoughDisk
from kukkiri.streaming import JobSource, routes_to_ltx


class _Recorder(JobSource):

    def __init__(self, n_frames: int, frames, progress=None):
        super().__init__(n_frames)
        self.frames, self.events, self._seen, self.progress, self._n = frames, [], 0, progress, n_frames

    def put(self, job: tuple) -> None:
        self.events.append(("job", job))
        self.n_jobs += 1

    def advance(self, frontier: int) -> None:
        self.events.append(("advance", frontier))
        self.frames.release(self._seen)
        self._seen += 1
        if self.progress:
            self.progress(self._seen, self._n)

    def close(self, n_frames: int) -> None:
        self.events.append(("close", n_frames))


def plan(produce, frames, n_frames: int, progress=None) -> list:
    rec = _Recorder(n_frames, frames, progress)
    produce(rec)
    return rec.events


CLIP_BYTES = 15 << 20
SAVERS = min(4, max(2, (os.cpu_count() or 2) // 2))


def _save_clip(path: Path, frames: np.ndarray) -> int:
    import cv2

    encoded = []
    for f in frames:
        ok, buf = cv2.imencode(".webp", f, [cv2.IMWRITE_WEBP_QUALITY, 101])
        if not ok:
            raise RuntimeError(f"could not compress a restored clip for {path.name}")
        encoded.append(buf)
    np.savez(path, *encoded)
    return path.stat().st_size


def _load_clip(path: Path) -> np.ndarray:
    import cv2

    with np.load(path) as z:
        frames = [cv2.imdecode(z[f"arr_{i}"], cv2.IMREAD_COLOR) for i in range(len(z.files))]
    if not frames or any(f is None for f in frames):
        raise RuntimeError(f"temporary file {path} is damaged (was the disk full?)")
    return np.stack(frames)


def check_disk(work: Path, n_clips: int, clip_bytes: float = CLIP_BYTES) -> None:
    need = n_clips * clip_bytes + (1 << 30)
    free = shutil.disk_usage(work).free
    if free < need:
        raise NotEnoughDisk(f"kiyo-ltx in passes needs about {need / 2**30:.0f} GB free for temporary files on the drive "
                            f"of {work} ({free / 2**30:.0f} GB free). Free some space, restore a shorter section, "
                            "or set KUKKIRI_TEMP to a folder on a drive with more room.")


def ltx_pass(events: list, frames, ltx, min_size: float, work: Path, progress=None, release_early: bool = False) -> dict:
    from kukkiri.geometry import SEAM, build_fixed_canvas_gpu, keep_lead, lead_canvas

    jobs = sorted(((sp[0], sp[-1], tr, sp) for kind, job in events if kind == "job"
                   for _, tr, sp, _ in [job] if routes_to_ltx(tr, sp, min_size, frames.hw[0])),
                  key=lambda j: (j[0], j[1]))
    out, k, head = {}, 0, 0
    starts, leads = {(j[2].track_id, j[0]) for j in jobs}, {}
    clip_frames, done_frames = sum(len(j[3]) for j in jobs), [0]
    work.mkdir(parents=True, exist_ok=True)
    check_disk(work, len(jobs))
    pool, saving, sizes = ThreadPoolExecutor(SAVERS), [], []

    def saved(future) -> None:
        sizes.append(future.result())
        check_disk(work, len(jobs) - len(sizes), 1.2 * sum(sizes) / len(sizes))

    def release(nxt: int) -> None:
        low = min(jobs[nxt][0], head) if nxt < len(jobs) else head
        for i in range(released[0], low):
            frames.release(i)
        released[0] = max(released[0], low)

    def run_ready(final: bool):
        nonlocal k
        while k < len(jobs) and (final or jobs[k][1] < head):
            _, _, tr, sp = jobs[k]
            cc = build_fixed_canvas_gpu(tr, sp, frames, ltx.canvas)
            p = work / f"ltx_{tr.track_id}_{sp[0]}.npz"
            prev = leads.pop((tr.track_id, sp[0]), None)
            fish = bool(getattr(tr, "fisheye", None))
            lead = lead_canvas(prev, cc, frames, ltx.canvas) if prev and not fish else None
            if release_early:
                release(k + 1)
            restored = ltx.restore_canvas(cc.crops, lead)
            if not fish and (tr.track_id, sp[-1] - SEAM + 1) in starts:
                leads[(tr.track_id, sp[-1] - SEAM + 1)] = keep_lead(cc, restored)
            saving.append(pool.submit(_save_clip, p, restored))
            while len(saving) > SAVERS:
                saved(saving.pop(0))
            out[(tr.track_id, sp[0])] = p
            k += 1
            done_frames[0] += len(sp)
            if progress:
                progress(k, len(jobs), done_frames[0], clip_frames)
        release(k)

    released = [0]
    try:
        if jobs:
            for batch in frames.iter_batches():
                head += len(batch)
                run_ready(False)
                if k == len(jobs):
                    break
            run_ready(True)
        for f in saving:
            saved(f)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return out


class ReplayLtx:

    canvas = 512
    needs_pixels = False

    def __init__(self, results: dict):
        self.results = results

    def warm(self, n_frames: int) -> None:
        pass

    def restore_clip(self, tr, sp, cc):
        path = self.results[(tr.track_id, sp[0])]
        clip = _load_clip(path)
        path.unlink(missing_ok=True)
        return clip


def replay(events: list, frames, source: JobSource) -> None:
    it = iter(events)
    for batch in frames.iter_batches():
        for _ in batch:
            for kind, payload in it:
                if kind == "job":
                    source.put(payload)
                    continue
                if kind == "advance":
                    source.advance(payload)
                    break
                source.close(payload)
                return
    for kind, payload in it:
        if kind == "job":
            source.put(payload)
        elif kind == "close":
            source.close(payload)
            return


def release_gpu() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    torch._C._host_emptyCache()
