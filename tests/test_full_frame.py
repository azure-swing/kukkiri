
import pytest

torch = pytest.importorskip("torch")

from kukkiri import cli, full_frame


class _Frames:
    def __init__(self, n, hw, batch=32):
        self.f = [torch.full((*hw, 3), i % 200, dtype=torch.uint8) for i in range(n)]
        self.batch, self.released = batch, []

    def iter_batches(self):
        for i in range(0, len(self.f), self.batch):
            yield self.f[i : i + self.batch]

    def release(self, i):
        self.released.append(i)


class _Ltx:

    def __init__(self):
        self.shapes = []

    def restore_canvas(self, x, lead=None):
        self.shapes.append(tuple(x.shape))
        return x.numpy()


@pytest.mark.parametrize("n", [1, 12, 13, 95, 96, 97, 108, 109, 180, 181, 300])
def test_every_frame_once_in_order_and_unchanged(n):
    frames, ltx, out = _Frames(n, (30, 50)), _Ltx(), []
    assert full_frame.restore(frames, ltx, lambda i, f: out.append((i, f))) == n
    assert [i for i, _ in out] == list(range(n)) == frames.released
    for i, f in out:
        assert torch.equal(f, frames.f[i])
    assert all(t <= 96 and (h, w) == (32, 64) for t, h, w, _ in ltx.shapes)


def test_too_little_gpu_memory_says_so():
    class Full:
        def restore_canvas(self, x, lead=None):
            raise torch.OutOfMemoryError("x")

    with pytest.raises(MemoryError, match="50x30"):
        full_frame.restore(_Frames(3, (30, 50)), Full(), lambda i, f: None)


@pytest.mark.parametrize("extra", [["--model", "kiyo-v4"], ["--model", "kiyo-ltx-v1", "--vr", "sbs"]])
def test_needs_kiyo_ltx_and_no_vr(monkeypatch, capsys, tmp_path, extra):
    monkeypatch.setattr(cli, "_gpu_problem", lambda: None)
    monkeypatch.setattr(cli, "pick", lambda: cli.Device.CUDA)
    import types

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(total_memory=96 * 2**30))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    (tmp_path / "a.mp4").write_bytes(b"x")
    with pytest.raises(SystemExit) as e:
        cli.main(["restore", str(tmp_path / "a.mp4"), "--full-frame", *extra])
    assert e.value.code == 1 and "--full-frame needs" in capsys.readouterr().err


def _float_restore(frames, ltx, sink):
    import torch.nn.functional as F

    from kukkiri.geometry import CLIP, LEAD, SEAM, seam_weights

    held, tail, lead, start = [f for b in frames.iter_batches() for f in b], None, None, 0
    while held:
        last = len(held) <= CLIP
        clip = torch.stack(held[:CLIP])
        h, w = clip.shape[1:3]

        def pad(t):
            t = F.pad(t.permute(0, 3, 1, 2).float(), (0, -w % 32, 0, -h % 32), mode="replicate")
            return t.permute(0, 2, 3, 1).to(torch.uint8)

        y = torch.from_numpy(ltx.restore_canvas(pad(clip), None if lead is None else pad(lead))[:, :h, :w]).float()
        wt = seam_weights(list(range(len(clip))), tail is not None, not last)
        n = len(clip) if last else len(clip) - SEAM
        lead = None if last else (y[n:n + LEAD] + 0.5).clamp(0, 255).to(torch.uint8)
        y *= torch.tensor([wt[i] for i in range(len(clip))]).view(-1, 1, 1, 1)
        if tail is not None:
            y[:SEAM] += tail
        tail = None if last else y[n:].clone()
        for i, f in enumerate((y[:n] + 0.5).clamp(0, 255).to(torch.uint8)):
            sink(start + i, f)
        start, held = start + n, held[n:]


class _Shift:

    def __init__(self):
        self.seen = []

    def restore_canvas(self, x, lead=None):
        lead = None if lead is None else (lead.dtype, tuple(lead.shape), int(lead.sum()))
        self.seen.append((x.dtype, tuple(x.shape), lead))
        ramp = torch.arange(len(x), dtype=torch.int64).view(-1, 1, 1, 1) * 3 + 7 * len(self.seen)
        return ((x.to(torch.int64) + ramp) % 256).to(torch.uint8).numpy()


@pytest.mark.parametrize("n", [12, 97, 108, 109, 200])
def test_blends_in_uint8_like_a_float_copy_of_the_clip(n):
    g = torch.Generator().manual_seed(n)
    frames = _Frames(n, (30, 50))
    frames.f = [torch.randint(0, 256, (30, 50, 3), generator=g, dtype=torch.uint8) for _ in range(n)]
    got, want, a, b = [], [], _Shift(), _Shift()
    assert full_frame.restore(frames, a, lambda i, f: got.append((i, f.clone()))) == n
    _float_restore(frames, b, lambda i, f: want.append((i, f)))
    assert a.seen == b.seen and all(dtype == torch.uint8 for dtype, _, _ in a.seen)
    assert [i for i, _ in got] == [i for i, _ in want] == list(range(n))
    assert all(torch.equal(x, y) for (_, x), (_, y) in zip(got, want))
    assert n <= 96 or any(not torch.equal(x, y) for (_, x), y in zip(got, frames.f))


def test_many_rows_go_through_an_int8_layer_in_parts_with_the_same_result(monkeypatch):
    from kukkiri import ltx

    g = torch.Generator().manual_seed(1)
    lin = ltx.Int8Linear(64, 32, True)
    lin.weight = torch.randint(-127, 128, (32, 64), generator=g, dtype=torch.int8)
    lin.weight_scale = torch.rand(32, generator=g) * 0.01
    lin.bias.data = torch.randn(32, generator=g).bfloat16()
    x = (torch.randn(2, 135, 64, generator=g) * torch.rand(2, 135, 1, generator=g) * 50).bfloat16()
    whole = lin(x)
    monkeypatch.setattr(ltx.Int8Linear, "ROWS", 100)
    parts = lin(x)
    assert parts.shape == (2, 135, 32) and parts.dtype == whole.dtype and torch.equal(parts, whole)


@pytest.mark.parametrize(("gb", "blocks", "hw", "max_pixels", "small"), [
    (16, 0, (720, 1280), None, False), (16, 0, (1080, 1920), None, True), (12, 0, (720, 1280), None, True),
    (24, 24, (720, 1280), None, False), (24, 24, (1080, 1920), None, True), (32, None, (720, 1280), None, False),
    (32, None, (1080, 1920), None, True), (48, None, (1080, 1920), None, False), (48, None, (2160, 3840), None, True),
    (48, None, (2160, 3840), 1920 * 1088, False), (16, 0, (480, 854), None, False)])
def test_the_vae_works_in_tiles_only_where_whole_clips_do_not_fit(monkeypatch, gb, blocks, hw, max_pixels, small):
    import types

    from kukkiri import remaster

    props = types.SimpleNamespace(total_memory=int(gb * 2**30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: props)
    monkeypatch.delenv("KUKKIRI_GPU_MEMORY_GB", raising=False)
    monkeypatch.setattr(remaster.device, "pick", lambda: remaster.Device.CUDA)
    monkeypatch.delenv("KUKKIRI_ROCM", raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    cfg = remaster.RemasterConfig(max_pixels=max_pixels)
    assert remaster._full_frame_low_memory({"height": hw[0], "width": hw[1]}, cfg, blocks) is small
    monkeypatch.setenv("KUKKIRI_ROCM", "1")
    assert remaster._full_frame_low_memory({"height": hw[0], "width": hw[1]}, cfg, blocks) is False
