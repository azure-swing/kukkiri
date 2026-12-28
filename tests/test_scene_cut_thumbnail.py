import torch
import torch.nn.functional as F

from kukkiri.remaster import _cut_flags


def _every_pixel(batch, prev, cut_tv):
    x = torch.cat([F.interpolate(f.permute(2, 0, 1)[None].float(), size=(36, 64), mode="area") for f in batch])
    q = (x / 32).long().clamp(0, 7)
    idx = (q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]).view(len(batch), -1)
    h = torch.zeros(len(batch), 512).scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float)) / idx.shape[1]
    prevs = torch.cat([h[:1] if prev is None else prev[None], h[:-1]])
    return (0.5 * (h - prevs).abs().sum(1) > cut_tv).tolist(), h[-1]


def test_scene_cuts_are_the_ones_every_pixel_gave():
    g = torch.Generator().manual_seed(2)
    for h, w in ((1080, 1920), (720, 1280), (2160, 3840), (240, 320)):
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        shots = [torch.stack([(xx * a + yy * b) % 256 for a, b in ((1, 2), (3, 1), (2, 2))], -1) // k + o
                 for k, o in ((1, 0), (3, 90), (2, 20))]
        frames, shot = [], 0
        for i in range(24):
            shot += i in (7, 16)
            noise = torch.randint(-6, 7, (h, w, 3), generator=g)
            frames.append((torch.roll(shots[shot], i * 3, 1) + noise).clamp(0, 255).to(torch.uint8))
        got, _ = _cut_flags(frames, None, 0.3)
        want, _ = _every_pixel(frames, None, 0.3)
        assert got == want and [i for i, c in enumerate(got) if c] == [7, 16]



def test_a_cut_that_leaves_a_lattice_of_pixels_alone_is_seen():
    h, w = 1080, 1920
    a = torch.full((h, w, 3), 40, dtype=torch.uint8)
    b = torch.full((h, w, 3), 200, dtype=torch.uint8)
    for step in (4, 7, 8):
        b[::step, ::step] = 40
    flags, _ = _cut_flags([a, a.clone(), b, b.clone()], None, 0.3)
    assert flags == [False, False, True, False]


def test_frames_go_to_the_thumbnail_in_groups_that_fit(monkeypatch):
    from kukkiri import remaster

    g = torch.Generator().manual_seed(3)
    for h, w in ((128, 4096), (2160, 3840)):
        frames = [torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.uint8) for _ in range(5)]
        frames[3] = (frames[3] // 4)
        frames[4] = (frames[4] // 4)
        want, last = _every_pixel(frames, None, 0.3)
        stacked = []
        real = torch.stack
        monkeypatch.setattr(torch, "stack", lambda t, *a, _n=stacked, _stack=real, **k: (_n.append(len(t)), _stack(t, *a, **k))[1])
        monkeypatch.setattr(remaster, "CUT_FLOAT_MB", 3 * h * w * 12 / 2**20 + 1)
        got, hist = _cut_flags(frames, None, 0.3)
        monkeypatch.undo()
        assert got == want == [False, False, False, True, False] and torch.equal(hist, last) and stacked == [3, 2]
