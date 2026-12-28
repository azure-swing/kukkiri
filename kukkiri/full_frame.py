from __future__ import annotations

from kukkiri.geometry import CLIP, LEAD, SEAM, seam_weights

SIDE = 32


def _pad(x):
    import torch

    h, w = x.shape[1:3]
    if h % SIDE:
        x = torch.cat([x, x[:, -1:].expand(-1, -h % SIDE, -1, -1)], 1)
    if w % SIDE:
        x = torch.cat([x, x[:, :, -1:].expand(-1, -1, -w % SIDE, -1)], 2)
    return x


def _restore_clip(ltx, clip, lead, hw, device):
    import torch

    h, w = hw
    try:
        out = ltx.restore_canvas(clip, None if lead is None else _pad(lead))
    except torch.OutOfMemoryError as e:
        raise MemoryError(f"not enough GPU memory to restore the full frame at {w}x{h}: use a smaller video (or "
                          "--max-1080p above 1080p), or restore without --full-frame") from e
    return torch.from_numpy(out[:, :h, :w]).to(device)


def restore(frames, ltx, sink) -> int:
    import torch

    held, tail, lead = [], None, None
    start = 0

    def emit(last: bool):
        nonlocal tail, lead, start
        size = min(len(held), CLIP)
        sp = list(range(size))
        w = seam_weights(sp, tail is not None, not last)
        n = size if last else size - SEAM
        x = _pad(torch.stack(held[:size])).cpu()
        hw, device = held[0].shape[:2], held[0].device
        del held[:n]
        for i in range(n):
            frames.release(start + i)
        y = _restore_clip(ltx, x, lead, hw, device)
        lead = None if last else y[n:n + LEAD].clone()

        def weighted(part, idx):
            return part.float() * torch.tensor([w[i] for i in idx], device=y.device).view(-1, 1, 1, 1)

        if tail is not None:
            y[:SEAM] = (weighted(y[:SEAM], sp[:SEAM]) + tail + 0.5).clamp(0, 255).to(torch.uint8)
        tail = None if last else weighted(y[n:], sp[n:])
        for i in range(n):
            sink(start + i, y[i])
        start += n

    for batch in frames.iter_batches():
        held += batch
        while len(held) > CLIP:
            emit(False)
    if held:
        emit(True)
    return start
