import hashlib

import pytest

from kukkiri import cli, remaster
from kukkiri import weights as w

V, PACK = "ltx-v1.1", "shared/ltx-2.5-22b-distilled"


def test_the_version_with_a_dot_is_offered_and_kiyo_ltx_v1_is_unchanged():
    assert w.MODELS == ["kiyo-v4", "kiyo-ltx-v1.2", "kiyo-ltx-v1.1", "kiyo-ltx-v1", "kiyo-v3"]
    assert w.version_of("kiyo-ltx-v1.1") == V and w.is_ltx(V) and w.version_of(None) == "v4"
    assert list(w.files("ltx-v1")) == [f"kiyo-ltx-v1-{k}" for k in w.RELEASES["ltx-v1"][1]]
    assert w._by_hand("d", "ltx-v1", "vae.safetensors") == [w.Path("d/kiyo-ltx-v1-vae.safetensors"),
                                                            w.Path("d/ltx-v1/kiyo-ltx-v1-vae.safetensors")]
    assert not w.has_adapter("ltx-v1") and "ltx-v1" not in w.PUBLISHED


def test_its_files_and_where_they_sit(tmp_path):
    table = w.files(V)
    assert table["ltx-2.5-22b-distilled-transformer-int8.safetensors"][0] == f"{PACK}/ltx-transformer.safetensors"
    assert table["kiyo-ltx-v1.1-lora.safetensors"][0] == "ltx-v1.1-lora.safetensors" != w.LORA_FILE and w.has_adapter(V)
    same = {k: v[1:] for k, v in w.RELEASES[V][1].items() if k not in ("transformer.safetensors", "lora.safetensors")}
    assert same == {k: v[1:] for k, v in w.RELEASES["ltx-v1"][1].items() if k != "transformer.safetensors"}
    root = tmp_path / "models"
    assert w.ltx_paths(root / V, V) == tuple(root / PACK / n for n in w.LTX_FILES)
    assert w.ltx_paths(tmp_path / "mine", V) == tuple(tmp_path / "mine" / PACK / n for n in w.LTX_FILES)
    for d in (root / "ltx-v1", tmp_path / "mine"):
        assert w.ltx_paths(d, "ltx-v1") == w.ltx_paths(d) == tuple(d / n for n in w.LTX_FILES)


@pytest.mark.parametrize("strength", [0.0, 0.7, 1.0, 1.5])
def test_the_adapter_is_merged_at_the_strength_itself(tmp_path, strength):
    cfg = remaster.RemasterConfig(ltx=True, ltx_strength=strength)
    old = {"version": None, "strength": strength, **({} if strength == 1.0 else {"adapter": w.lora_path(tmp_path)})}
    assert remaster._ltx_strength(tmp_path, cfg) == old
    assert w.adapter_extra("ltx-v1", strength) == w.adapter_extra(None, strength) == strength - 1.0
    assert w.adapter_extra(V, strength) == strength
    cfg = remaster.RemasterConfig(ltx=True, ltx_strength=strength, version=V)
    kw = remaster._ltx_strength(tmp_path, cfg)
    assert kw["strength"] == strength and kw.get("adapter") == (tmp_path / "ltx-v1.1-lora.safetensors" if strength else None)


@pytest.mark.parametrize("version, strength, want", [("ltx-v1.1", 0.0, None), ("ltx-v1.1", 1.0, 1.0), ("ltx-v1.1", 0.7, 0.7),
                                                     ("ltx-v1.2", 0.0, None), ("ltx-v1.2", 1.0, 1.0), ("ltx-v1.2", 0.7, 0.7),
                                                     ("ltx-v1", 0.0, -1.0), ("ltx-v1", 1.0, None), (None, 1.0, None)])
def test_the_adapter_share_merged_at_load(monkeypatch, tmp_path, version, strength, want):
    import sys
    import types

    torch = pytest.importorskip("torch")
    from kukkiri import ltx

    for name, attr in (("ltx_core.model.video_vae.memory_efficient_decode", "disable_memory_efficient_decode"),
                       ("ltx_pipelines.utils.blocks", "ImageConditioner"), ("ltx_pipelines.utils.blocks", "VideoDecoder")):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
        monkeypatch.setattr(sys.modules[name], attr, None, raising=False)
    seen = []

    def load(path, device, keep, adapter, mapped):
        seen.append((path, adapter))
        raise KeyboardInterrupt

    monkeypatch.setattr(ltx, "_load_transformer", load)
    monkeypatch.setattr(ltx, "load_file", lambda p: {"video_encoding": torch.zeros(1)})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (8, 9))
    cfg = remaster.RemasterConfig(ltx=True, ltx_strength=strength, version=version)
    with pytest.raises(KeyboardInterrupt):
        ltx.LtxRestorer(tmp_path, device="cpu", compile=False, **remaster._ltx_strength(tmp_path, cfg))
    assert seen == [(w.ltx_paths(tmp_path, version)[0],
                     None if want is None else (w.lora_path(tmp_path, version), want))]


@pytest.fixture
def release(monkeypatch):
    blob = {k: (k.encode() * 60)[:n] for k, n in (("detector", 90), ("vae", 70), ("merged", 200), ("base", 210), ("lora", 50),
                                                  ("lora2", 55))}
    row = lambda local, k: (local, len(blob[k]), hashlib.sha256(blob[k]).hexdigest())
    monkeypatch.setitem(w.RELEASES, "old", ("seg_medium", {
        "detector.safetensors": row("detector.safetensors", "detector"), "vae.safetensors": row("ltx-vae.safetensors", "vae"),
        "transformer.safetensors": row("ltx-transformer.safetensors", "merged")}))
    monkeypatch.setitem(w.RELEASES, "new.1", ("seg_medium", {
        "detector.safetensors": row("detector.safetensors", "detector"), "vae.safetensors": row("shared/base/ltx-vae.safetensors", "vae"),
        "transformer.safetensors": row("shared/base/ltx-transformer.safetensors", "base"),
        "lora.safetensors": row("ltx-new.1-lora.safetensors", "lora")}))
    monkeypatch.setitem(w.PUBLISHED, "new.1", {"detector.safetensors": "old/kiyo-old-detector.safetensors",
                                               "vae.safetensors": "old/kiyo-old-vae.safetensors",
                                               "transformer.safetensors": "shared/base/base-int8.safetensors"})
    monkeypatch.setitem(w.RELEASES, "new.2", ("seg_medium", {**w.RELEASES["new.1"][1],
                                                             "lora.safetensors": row("ltx-new.2-lora.safetensors", "lora2")}))
    monkeypatch.setitem(w.PUBLISHED, "new.2", w.PUBLISHED["new.1"])
    monkeypatch.setattr(w, "default_dir", lambda version=w.VERSION: w.Path("nowhere") / version)
    monkeypatch.setattr(w.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    fetched = []

    def fetch(url, part, size, log, **kw):
        fetched.append(url)
        data = blob["base" if "base-int8" in url else "merged" if "transformer" in url else "lora2" if "new.2-lora" in url
                    else url.rsplit("-", 1)[1].split(".")[0]]
        part.write_bytes(data)
        return hashlib.sha256(data), len(data)

    monkeypatch.setattr(w, "_fetch", fetch)
    return blob, fetched


def test_files_of_the_other_version_are_copied_not_downloaded(tmp_path, release):
    blob, fetched = release
    root, hub = tmp_path / "models", "https://huggingface.co/treehog/kukkiri/resolve/main"
    w.download(root / "old", version="old", log=lambda m: None)
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    del fetched[:]
    assert w.missing(root / "new.1", "new.1") and w.pending_bytes("new.1", root / "new.1") == 210 + 50
    assert w.copied_bytes("new.1", root / "new.1") == 90 + 70 and w.copied_bytes("old", root / "old") == 0
    w.download(root / "new.1", version="new.1", log=lambda m: None)
    assert fetched == [f"{hub}/shared/base/base-int8.safetensors", f"{hub}/new.1/kiyo-new.1-lora.safetensors"]
    assert w.verify(root / "new.1", "new.1") == [] and w.pending_bytes("new.1", root / "new.1") == 0
    assert w.copied_bytes("new.1", root / "new.1") == 0
    assert (root / "shared/base/ltx-vae.safetensors").read_bytes() == blob["vae"]
    assert w.lora_path(root / "new.1", "new.1").read_bytes() == blob["lora"] and not (root / "new.1/shared").exists()
    assert {p.relative_to(root): p.read_bytes() for p in (root / "old").rglob("*") if p.is_file()} == before
    assert w.verify(root / "old", "old") == []


@pytest.mark.parametrize("layout", ["a folder per version", "one folder"])
def test_the_next_version_downloads_only_its_adapter(tmp_path, release, layout):
    blob, fetched = release
    root, hub = tmp_path / "models", "https://huggingface.co/treehog/kukkiri/resolve/main"
    one, two = (root / "new.1", root / "new.2") if layout == "a folder per version" else (root, root)
    w.download(one, version="new.1", log=lambda m: None)
    before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    del fetched[:]
    assert w.pending_bytes("new.2", two) == 55
    assert w.copied_bytes("new.2", two) == (90 if one != two else 0)
    w.download(two, version="new.2", log=lambda m: None)
    assert fetched == [f"{hub}/new.2/kiyo-new.2-lora.safetensors"]
    assert w.verify(two, "new.2") == [] and w.pending_bytes("new.2", two) == 0
    assert w.lora_path(two, "new.2").read_bytes() == blob["lora2"]
    assert w.ltx_paths(two, "new.2")[:2] == w.ltx_paths(one, "new.1")[:2]
    after = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert before.items() <= after.items() and w.verify(one, "new.1") == []
    del fetched[:]
    w.download(root / "old", version="old", log=lambda m: None)
    assert [u.rsplit("/", 1)[1] for u in fetched] == [f"kiyo-old-{k}" for k in w.RELEASES["old"][1]]
    assert w.verify(root / "old", "old") == [] and w.verify(two, "new.2") == []


def test_kiyo_ltx_v1_2_is_v1_1_with_its_own_adapter():
    new, old = w.RELEASES["ltx-v1.2"][1], w.RELEASES[V][1]
    assert {k for k in new if new[k] != old[k]} == {"lora.safetensors"} and list(new) == list(old)
    assert new["lora.safetensors"][0] == "ltx-v1.2-lora.safetensors" and w.has_adapter("ltx-v1.2") and "ltx-v1.2" not in w.LORAS
    assert w._published("ltx-v1.2", "lora.safetensors") == "ltx-v1.2/kiyo-ltx-v1.2-lora.safetensors"
    assert {k: w._published("ltx-v1.2", k) for k in new if k != "lora.safetensors"} == w.PUBLISHED[V]
    assert w.ltx_paths(w.Path("m/ltx-v1.2"), "ltx-v1.2") == w.ltx_paths(w.Path("m/ltx-v1.1"), V)
    assert w.lora_path(w.Path("m"), "ltx-v1.2") != w.lora_path(w.Path("m"), V)


def test_without_the_other_version_everything_downloads_from_where_it_is_published(tmp_path, release):
    blob, fetched = release
    hub = "https://huggingface.co/treehog/kukkiri/resolve/main"
    w.download(tmp_path / "new.1", version="new.1", log=lambda m: None)
    assert fetched == [f"{hub}/old/kiyo-old-detector.safetensors", f"{hub}/old/kiyo-old-vae.safetensors",
                       f"{hub}/shared/base/base-int8.safetensors", f"{hub}/new.1/kiyo-new.1-lora.safetensors"]
    del fetched[:]
    w.download(tmp_path / "flat", "http://10.0.0.2/files", lambda m: None, "new.1")
    assert fetched[:3] == ["http://10.0.0.2/files/kiyo-old-detector.safetensors", "http://10.0.0.2/files/kiyo-old-vae.safetensors",
                           "http://10.0.0.2/files/base-int8.safetensors"]


def test_repair_takes_a_damaged_file_from_the_other_version_first(tmp_path, release):
    blob, fetched = release
    root = tmp_path / "models"
    w.download(root / "old", version="old", log=lambda m: None)
    w.download(root / "new.1", version="new.1", log=lambda m: None)
    vae, base = root / "shared/base/ltx-vae.safetensors", root / "shared/base/ltx-transformer.safetensors"
    for p in (vae, base):
        p.write_bytes(p.read_bytes()[:-1] + b"?")
    del fetched[:]
    w.download(root / "new.1", version="new.1", log=lambda m: None, repair=True)
    assert [u.rsplit("/", 1)[1] for u in fetched] == ["base-int8.safetensors"]
    assert w.verify(root / "new.1", "new.1") == [] and w.verify(root / "old", "old") == []
    assert not list(root.rglob("*.part"))
    vae.write_bytes(b"?")
    (root / "new.1" / "kiyo-old-vae.safetensors").write_bytes(blob["vae"])
    del fetched[:]
    w.download(root / "new.1", version="new.1", log=lambda m: None, repair=True)
    assert fetched == [] and vae.read_bytes() == blob["vae"] and not (root / "new.1" / "kiyo-old-vae.safetensors").exists()


def test_offline_names_every_file_with_its_folder(tmp_path, release, monkeypatch):
    def offline(url, part, size, log):
        raise RuntimeError("the download stopped at 0.0 of 0.0 GB")

    monkeypatch.setattr(w, "_fetch", offline)
    with pytest.raises(RuntimeError) as e:
        w.download(tmp_path / "new.1", version="new.1", log=lambda m: None)
    assert ("Still missing: old/kiyo-old-detector.safetensors, old/kiyo-old-vae.safetensors, shared/base/base-int8.safetensors, "
            "new.1/kiyo-new.1-lora.safetensors. Without a connection, download them from "
            "https://huggingface.co/treehog/kukkiri/tree/main (folders old, shared/base, new.1) into") in str(e.value)


def test_one_folder_for_every_version_keeps_the_shared_files_inside_it(tmp_path, release):
    blob, fetched = release
    w.download(tmp_path, version="old", log=lambda m: None)
    del fetched[:]
    w.download(tmp_path, version="new.1", log=lambda m: None)
    assert [u.rsplit("/", 1)[1] for u in fetched] == ["base-int8.safetensors", "kiyo-new.1-lora.safetensors"]
    assert (tmp_path / "shared/base/ltx-vae.safetensors").read_bytes() == blob["vae"]
    assert (tmp_path / "ltx-transformer.safetensors").read_bytes() == blob["merged"]
    assert w.ltx_paths(tmp_path, "new.1")[0].read_bytes() == blob["base"] and w.verify(tmp_path, "old") == []


def test_one_folder_with_both_adapters(tmp_path, release):
    blob, fetched = release
    w.download(tmp_path, version="old", log=lambda m: None)
    w.lora_path(tmp_path).write_bytes(b"the other version's adapter, fetched for another strength")
    w.download(tmp_path, version="new.1", log=lambda m: None)
    assert fetched[-1].endswith("/new.1/kiyo-new.1-lora.safetensors") and w.verify(tmp_path, "new.1") == []
    own = w.lora_path(tmp_path, "new.1")
    assert own == tmp_path / "ltx-new.1-lora.safetensors" != w.lora_path(tmp_path, "old") == tmp_path / w.LORA_FILE
    assert own.read_bytes() == blob["lora"] and w.lora_path(tmp_path).read_bytes().startswith(b"the other")
    cfg = remaster.RemasterConfig(ltx=True, version="new.1")
    assert remaster._ltx_strength(tmp_path, cfg)["adapter"] == own
    cfg = remaster.RemasterConfig(ltx=True, version="old", ltx_strength=0.7)
    assert remaster._ltx_strength(tmp_path, cfg)["adapter"] == tmp_path / w.LORA_FILE
    own.write_bytes(blob["lora"][:-1] + b"?")
    assert w.verify(tmp_path, "new.1") == ["kiyo-new.1-lora.safetensors"]
    w.download(tmp_path, version="new.1", log=lambda m: None, repair=True)
    assert own.read_bytes() == blob["lora"] and w.lora_path(tmp_path).read_bytes().startswith(b"the other")


def test_missing_asks_for_the_shared_files_and_the_adapter(tmp_path, monkeypatch):
    root = tmp_path / "models"
    for local, _, _ in w.RELEASES[V][1].values():
        p = w.place(root / V, V, local)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    assert sorted(p.name for p in root.iterdir()) == ["ltx-v1.1", "shared"] and w.missing(root / V, V) == []
    assert "ltx" in w.missing(root / V, "ltx-v1")
    for gone in (root / V / "ltx-v1.1-lora.safetensors", root / PACK / "ltx-transformer.safetensors"):
        data = gone.read_bytes()
        gone.unlink()
        assert w.missing(root / V, V) == ["ltx"]
        gone.write_bytes(data)
    monkeypatch.setenv("KUKKIRI_WEIGHTS_ROOT", str(root))
    monkeypatch.delenv("KUKKIRI_WEIGHTS", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    assert w.default_dir(V) == root / V and w.default_dir("ltx-v1") == root / "ltx-v1"
    with pytest.raises(ValueError):
        w.version_of("kiyo-shared")


def test_strength_needs_no_separate_adapter_download():
    assert V not in w.LORAS and w.has_adapter(V)
    assert cli._tag(type("A", (), {"cmd": "restore", "model": "kiyo-ltx-v1.1", "start": None, "duration": None})) == ".kukkiri-kiyo-ltx-v1.1"
