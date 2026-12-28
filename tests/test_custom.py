import hashlib
import json
import os
import re
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from kukkiri import cli, custom
from kukkiri.remaster import RemasterConfig, _ltx_strength, made_with

V = "ltx-v1.2"
LAYER = "transformer_blocks.0.attn1.to_k"
DET = {"backbone.w": torch.zeros(4, 3), "class_embed.bias": torch.zeros(4), "backbone.position_embeddings": torch.zeros(1, 5, 3)}


def _lora(path, a=(4, 6), b=(8, 4), layer=LAYER):
    save_file({f"diffusion_model.{layer}.lora_A.weight": torch.zeros(a, dtype=torch.bfloat16),
               f"diffusion_model.{layer}.lora_B.weight": torch.zeros(b, dtype=torch.bfloat16)}, str(path))
    return path


@pytest.fixture
def weights(tmp_path):
    d = tmp_path / "weights" / V
    base = (d.parent / "shared" / "ltx-2.5-22b-distilled" / "ltx-transformer.safetensors")
    base.parent.mkdir(parents=True)
    d.mkdir()
    save_file({f"model.diffusion_model.{LAYER}.weight": torch.zeros(8, 6, dtype=torch.int8)}, str(base))
    save_file(DET, str(d / "detector.safetensors"))
    return d


def _folder(tmp_path, name="mine"):
    d = tmp_path / name
    d.mkdir()
    return d


def test_a_folder_is_a_detector_a_lora_or_both(tmp_path):
    d = _folder(tmp_path)
    (d / "notes.txt").write_text("ignored")
    with pytest.raises(custom.Unfit, match="no detector or LoRA in this folder"):
        custom.find(d)
    (d / "detector.pth").write_bytes(b"x")
    found = custom.find(d)
    assert found.detector == (d / "detector.pth").resolve() and found.lora is None
    (d / "my-lora.safetensors").write_bytes(b"x")
    (d / "detector.safetensors").write_bytes(b"x")
    found = custom.find(d)
    assert found.detector.name == "detector.pth" and found.lora.name == "my-lora.safetensors"
    (d / "other.safetensors").write_bytes(b"x")
    with pytest.raises(custom.Unfit, match=r"more than one LoRA in this folder \(my-lora.safetensors, other.safetensors\)"):
        custom.find(d)
    with pytest.raises(custom.Unfit, match="is not a folder"):
        custom.find(tmp_path / "nowhere")


def test_a_lora_has_to_fit_the_base_model(tmp_path, weights):
    d = _folder(tmp_path)
    custom.check_lora(_lora(d / "ok.safetensors"), weights, V)
    custom.check_lora(_lora(d / "rank2.safetensors", a=(2, 6), b=(8, 2)), weights, V)
    with pytest.raises(custom.Unfit, match=rf"wide.safetensors does not fit kiyo-{V}: layer {LAYER} is 8x7 in the file and 8x6 in the model"):
        custom.check_lora(_lora(d / "wide.safetensors", a=(4, 7)), weights, V)
    with pytest.raises(custom.Unfit, match="the model has no layer audio.to_k"):
        custom.check_lora(_lora(d / "audio.safetensors", layer="audio.to_k"), weights, V)
    with pytest.raises(custom.Unfit, match="holds no LoRA layers"):
        custom.check_lora(_lora(d / "ranks.safetensors", a=(4, 6), b=(8, 3)), weights, V)
    save_file({"x.weight": torch.zeros(2, 2)}, str(d / "plain.safetensors"))
    with pytest.raises(custom.Unfit, match="plain.safetensors holds no LoRA layers"):
        custom.check_lora(d / "plain.safetensors", weights, V)
    (d / "junk.safetensors").write_bytes(b"\xff" * 64)
    with pytest.raises(custom.Unfit, match="junk.safetensors is damaged or not a safetensors file"):
        custom.check_lora(d / "junk.safetensors", weights, V)
    custom.check_lora(d / "wide.safetensors", tmp_path / "empty" / V, V)
    with pytest.raises(custom.Unfit, match="holds no LoRA layers"):
        custom.check_lora(d / "plain.safetensors", tmp_path / "empty" / V, V)


def test_a_lora_goes_with_models_that_are_a_base_plus_a_lora(tmp_path, weights):
    from kukkiri.weights import takes_lora

    assert takes_lora("ltx-v1.1") and takes_lora(V) and not takes_lora("ltx-v1") and not takes_lora("v4") and not takes_lora(None)
    assert custom.lora_model() == f"kiyo-{V}"
    d = _folder(tmp_path)
    _lora(d / "ok.safetensors")
    with pytest.raises(custom.Unfit, match="kiyo-v4 does not take a LoRA"):
        custom.check(custom.find(d), weights, "v4")
    custom.check(custom.find(d), weights, V)


def test_a_detector_has_to_be_the_kind_kukkiri_uses(tmp_path, weights):
    d = _folder(tmp_path)
    pth = d / "detector.pth"
    torch.save({"model": DET, "args": {"resolution": 384}, "model_name": "RFDETRSegMedium", "optimizer_states": [1]}, pth)
    custom.check_detector(pth, weights, V)
    other = {**DET, "class_embed.bias": torch.zeros(2), "backbone.position_embeddings": torch.zeros(1, 9, 3)}
    torch.save({"model": other}, pth)
    custom.check_detector(pth, weights, V)
    torch.save({"model": {**DET, "backbone.w": torch.zeros(4, 5)}}, pth)
    with pytest.raises(custom.Unfit, match="layer backbone.w is 4x5 in the file and 4x3 in the model"):
        custom.check_detector(pth, weights, V)
    torch.save({"model": {k: v for k, v in DET.items() if k != "backbone.w"}}, pth)
    with pytest.raises(custom.Unfit, match=r"detector.pth is not a RFDETRSegMedium detector \(layer backbone.w\)"):
        custom.check_detector(pth, weights, V)
    torch.save({"model": DET, "model_name": "RFDETRSegSmall"}, pth)
    with pytest.raises(custom.Unfit, match="detector.pth is a RFDETRSegSmall detector: kukkiri needs RFDETRSegMedium"):
        custom.check_detector(pth, weights, V)
    torch.save({"model": {"x": torch.zeros(1)}}, pth)
    with pytest.raises(custom.Unfit, match="is not a RFDETRSegMedium detector"):
        custom.check_detector(pth, tmp_path / "empty", V)
    pth.write_bytes(b"not a checkpoint")
    with pytest.raises(custom.Unfit, match="detector.pth is damaged or not a detector checkpoint file"):
        custom.check_detector(pth, weights, V)
    st = d / "detector.safetensors"
    save_file(DET, str(st))
    with pytest.raises(custom.Unfit, match="detector.safetensors needs its detector.json"):
        custom.check_detector(st, weights, V)
    (d / "detector.json").write_text(json.dumps({"args": {"resolution": 384}, "model_name": "RFDETRSegMedium"}))
    custom.check_detector(st, weights, V)


class _Runs:
    def __reduce__(self):
        return os.mkdir, (os.environ["KUKKIRI_TEST_RAN"],)


def test_nothing_in_a_checkpoint_is_run(tmp_path, weights, monkeypatch):
    monkeypatch.setenv("KUKKIRI_TEST_RAN", str(tmp_path / "ran"))
    pth = _folder(tmp_path) / "detector.pth"
    torch.save({"model": DET, "extra": _Runs()}, pth)
    with pytest.raises(custom.Unfit, match="damaged or not a detector checkpoint"):
        custom.check_detector(pth, weights, V)
    with pytest.raises(custom.Unfit):
        custom.detector_dir(pth, weights, V)
    assert not (tmp_path / "ran").exists()


def test_what_is_made_from_a_detector_is_kept_out_of_its_folder(tmp_path, weights):
    import argparse

    d = _folder(tmp_path)
    pth = d / "detector.pth"
    torch.save({"model": DET, "args": argparse.Namespace(resolution=384), "model_name": "RFDETRSegMedium", "optimizer_states": [1]}, pth)
    out = custom.detector_dir(pth, weights, V)
    digest = hashlib.sha256(pth.read_bytes()).hexdigest()
    assert out == weights.parent / "custom" / f"detector-{digest[:16]}"
    made = torch.load(out / "detector.pth", weights_only=True)
    assert made["args"] == {"resolution": 384} and made["model_name"] == "RFDETRSegMedium" and set(made) == {"model", "args", "model_name"}
    assert sorted(p.name for p in d.iterdir()) == ["detector.pth"]
    (out / "export_b32_fp16").mkdir()
    assert custom.detector_dir(pth, weights, V) == out and (out / "export_b32_fp16").is_dir()
    torch.save({"model": {**DET, "backbone.w": torch.ones(4, 3)}}, pth)
    new = custom.detector_dir(pth, weights, V)
    assert new != out and out.exists() and (new / "detector.pth").is_file()
    single = tmp_path / "one folder"
    assert custom.detector_dir(pth, single, V).parent == single / "custom"
    st = _folder(tmp_path, "st") / "detector.safetensors"
    save_file(DET, str(st))
    (st.parent / "detector.json").write_text(json.dumps({"args": {"resolution": 384}}))
    made = torch.load(custom.detector_dir(st, weights, V) / "detector.pth", weights_only=True)
    assert made["args"] == {"resolution": 384} and set(made["model"]) == set(DET)


def test_a_lora_of_your_own_replaces_the_built_in_one(tmp_path):
    own = tmp_path / "mine.safetensors"
    kw = _ltx_strength(tmp_path, RemasterConfig(ltx=True, version=V, ltx_strength=0.8, custom_lora=str(own)))
    assert kw == {"strength": 0.8, "version": V, "adapter": own}
    assert _ltx_strength(tmp_path, RemasterConfig(ltx=True, version=V, ltx_strength=0.8))["adapter"].name == f"{V}-lora.safetensors"
    assert "adapter" not in _ltx_strength(tmp_path, RemasterConfig(ltx=True, version=V, ltx_strength=0.0, custom_lora=str(own)))


def test_changed_custom_files_are_another_split_job(tmp_path):
    from kukkiri.split import _identity

    src, lora, det = tmp_path / "a.mp4", tmp_path / "mine.safetensors", tmp_path / "detector.pth"
    for p, data in ((src, b"x"), (lora, b"one"), (det, b"det")):
        p.write_bytes(data)
    plain = _identity(src, RemasterConfig(ltx=True, version=V), None, tmp_path)
    assert "custom" not in plain and "custom_lora" not in plain["config"] and "custom_detector" not in plain["config"]
    assert RemasterConfig(**plain["config"]) == RemasterConfig(ltx=True, version=V)
    cfg = RemasterConfig(ltx=True, version=V, custom_lora=str(lora), custom_detector=str(det))
    a = _identity(src, cfg, None, tmp_path)
    assert a == _identity(src, cfg, None, tmp_path) and a != plain and RemasterConfig(**a["config"]) == cfg
    lora.write_bytes(b"two")
    os.utime(lora, (1, 1))
    b = _identity(src, cfg, None, tmp_path)
    assert a != b
    det.write_bytes(b"another")
    assert b != _identity(src, cfg, None, tmp_path)


def test_a_restore_records_custom_files_by_name_and_content_not_by_path(tmp_path):
    from kukkiri.mux import output_comment

    d = tmp_path / "private folder"
    d.mkdir()
    (d / "my-lora.safetensors").write_bytes(b"weights")
    (d / "detector.pth").write_bytes(b"det")
    cfg = RemasterConfig(ltx=True, version=V, sensitivity="normal", custom_lora=str(d / "my-lora.safetensors"), custom_detector=str(d / "detector.pth"))
    meta = made_with(cfg)
    lora, det = (hashlib.sha256(b).hexdigest()[:8] for b in (b"weights", b"det"))
    assert (meta["lora"], meta["lora_hash"], meta["detector_file"], meta["detector_hash"]) == ("my-lora.safetensors", lora, "detector.pth", det)
    assert "private folder" not in json.dumps(meta) and str(tmp_path) not in output_comment(meta)
    assert cli._made_with(meta) == (f"made with kiyo-{V}, own LoRA my-lora.safetensors ({lora}), own detector detector.pth ({det}), "
                                    "strength 1, sensitivity normal, min area 9%")
    (d / "my-lora.safetensors").write_bytes(b"trained again")
    assert made_with(cfg)["lora_hash"] != lora
    assert "detector_file" not in made_with(RemasterConfig(ltx=True, version=V, vr="sbs", custom_detector=str(d / "detector.pth")))
    plain = made_with(RemasterConfig(version="v4", sensitivity="high"))
    assert "lora" not in plain and "detector_file" not in plain


def test_model_takes_a_name_or_the_folder_of_a_custom_model(tmp_path, monkeypatch):
    import argparse

    monkeypatch.setattr("kukkiri.device.nvidia", lambda: False)
    d = _folder(tmp_path)
    with pytest.raises(ValueError, match="unknown model 'kiyo-v9': choose one of .*, or give the folder of a custom model"):
        cli._custom_model(argparse.Namespace(model="kiyo-v9", vr=None))
    with pytest.raises(ValueError, match="mine: no detector or LoRA in this folder"):
        cli._custom_model(argparse.Namespace(model=str(d), vr=None))
    (d / "detector.pth").write_bytes(b"x")
    found, model = cli._custom_model(argparse.Namespace(model=str(d), vr=None))
    assert found.detector.name == "detector.pth" and model == cli.MODELS[0]
    _lora(d / "l.safetensors")
    assert cli._custom_model(argparse.Namespace(model=str(d), vr=None))[1] == f"kiyo-{V}"
    assert cli.default_model(False, 24.0) == cli.APP_DEFAULT_MODEL and cli.default_model(False, 6.0) == cli.MODELS[0]
    assert cli.default_model(True, 24.0) == cli.MODELS[0]


def test_the_apps_check_answers_in_json(tmp_path, weights, capsys):
    import argparse

    d = _folder(tmp_path)
    _lora(d / "wide.safetensors", a=(4, 7))
    assert cli._custom_check_command(argparse.Namespace(folder=str(d), model=f"kiyo-{V}", weights=str(weights))) == 1
    row = json.loads(capsys.readouterr().out)
    assert row["error"].startswith("{file} does not fit {model}: layer") and row["args"]["file"] == "wide.safetensors"
    _lora(d / "wide.safetensors")
    assert cli._custom_check_command(argparse.Namespace(folder=str(d), model=f"kiyo-{V}", weights=str(weights))) == 0
    assert json.loads(capsys.readouterr().out) == {"detector": None, "lora": "wide.safetensors"}


def test_every_reason_is_translated():
    from kukkiri import i18n

    keys = re.findall(r'Unfit\(\s*"([^"]+)"', Path(custom.__file__).read_text(encoding="utf-8"))
    assert len(keys) >= 10 and not [k for k in keys if k not in i18n._STRINGS]
    for key in keys:
        fields = set(re.findall(r"\{(\w+)\}", key))
        assert all(set(re.findall(r"\{(\w+)\}", text)) == fields for text in i18n._STRINGS[key]), key




@pytest.fixture
def gui(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtCore = pytest.importorskip("PySide6.QtCore")
    from kukkiri import gui

    ini = str(tmp_path / "kukkiri.ini")
    monkeypatch.setattr(gui, "QSettings", lambda *_a: QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat))
    monkeypatch.setattr(gui, "_nvidia_gpus", lambda: [(0, "GPU", 24.0)])
    monkeypatch.setattr(gui, "ask_custom_check", lambda folder, model, weights: {"detector": None, "lora": None})
    monkeypatch.setattr(gui, "missing", lambda *_a: [])
    monkeypatch.setattr(gui.QMessageBox, "warning", lambda _p, _t, text: warned.append(__import__("html").unescape(text.removeprefix("<p>").removesuffix("</p>"))))
    warned = gui.warned = []
    return gui


def _window(gui):
    from PySide6.QtWidgets import QApplication

    gui._app = QApplication.instance() or QApplication([])
    return gui.MainWindow()


def _pick_custom(gui, w, folder):
    gui.QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(folder))
    w.model.setCurrentIndex(w.model.findData(gui.ADD_CUSTOM))


def test_a_custom_folder_is_added_remembered_and_removed(gui, tmp_path, monkeypatch):
    monkeypatch.setattr(gui.QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: ""))
    d = _folder(tmp_path, "anime-lora")
    _lora(d / "l.safetensors")
    w = _window(gui)
    n, before = w.model.count(), w.model.currentData()
    assert w.model.itemData(n - 1) == gui.ADD_CUSTOM and w.model_remove.isHidden()
    _pick_custom(gui, w, "")
    assert w.model.currentData() == before and w.model.count() == n
    _pick_custom(gui, w, _folder(tmp_path, "empty"))
    assert gui.warned == ["no detector or LoRA in this folder"] and w.model.currentData() == before and w.model.count() == n
    _pick_custom(gui, w, d)
    data = gui.CUSTOM + str(d.resolve())
    assert w.model.currentData() == data and w.model.currentText() == "anime-lora (custom)" and w.model.count() == n + 1
    assert w.model.itemData(n) == gui.ADD_CUSTOM and not w.model_remove.isHidden()
    assert w._model() == f"kiyo-{V}" and w._custom() == str(d.resolve()) and w.ltx_strength.isEnabled()
    assert w.settings.value("model") == data and json.loads(w.settings.value("custom_models")) == [str(d.resolve())]
    _pick_custom(gui, w, d)
    assert w.model.count() == n + 1 and w.model.currentData() == data
    w.close()

    w = _window(gui)
    assert w.model.currentData() == data and w.model.currentText() == "anime-lora (custom)" and not w.model_remove.isHidden()
    w.model_remove.click()
    assert w.model.count() == n and w.model.currentData() == gui.APP_DEFAULT_MODEL and w.model_remove.isHidden()
    assert json.loads(w.settings.value("custom_models")) == [] and w.settings.value("model") == gui.APP_DEFAULT_MODEL
    assert sorted(p.name for p in d.iterdir()) == ["l.safetensors"]
    w.close()


def test_a_folder_that_does_not_fit_is_not_added(gui, tmp_path, monkeypatch):
    d = _folder(tmp_path)
    _lora(d / "l.safetensors")
    asked = []

    def check(folder, model, weights):
        asked.append((folder, model, weights.name))
        return {"error": "{file} does not fit {model}: the model has no layer {layer}", "args": {"file": "l.safetensors", "model": model, "layer": "x"}}

    monkeypatch.setattr(gui, "ask_custom_check", check)
    w = _window(gui)
    n = w.model.count()
    _pick_custom(gui, w, d)
    assert asked == [(d.resolve(), f"kiyo-{V}", V)]
    assert gui.warned == [f"l.safetensors does not fit kiyo-{V}: the model has no layer x"] and w.model.count() == n
    assert w._custom() is None and not w.settings.value("custom_models")
    w.close()


def test_a_custom_entry_restores_with_its_folder_as_the_model(gui, tmp_path, monkeypatch):
    lora, det = _folder(tmp_path, "lora"), _folder(tmp_path, "det")
    _lora(lora / "l.safetensors")
    (det / "detector.pth").write_bytes(b"x")
    w = _window(gui)
    started = []
    monkeypatch.setattr(gui.QProcess, "start", lambda self, prog, args: started.append(args))
    for folder, model in ((lora, f"kiyo-{V}"), (det, gui.APP_DEFAULT_MODEL)):
        _pick_custom(gui, w, folder)
        video = tmp_path / f"{folder.name}.mp4"
        video.write_bytes(b"x")
        w.add_files([str(video)], check=False)
        w._start_queue() if not started else w._next()
        args = started[-1]
        assert args[args.index("--model") + 1] == str(folder.resolve())
        assert args[args.index("-o") + 1].endswith(f"{folder.name}.kukkiri-{model}.mp4")
        assert Path(args[args.index("--weights") + 1]).name == gui.version_of(model)
        w.jobs[-1].status = "Done"
    w.proc = None
    w.close()


def test_a_profile_remembers_a_custom_entry_by_its_folder(gui, tmp_path, monkeypatch):
    d = _folder(tmp_path)
    (d / "detector.pth").write_bytes(b"x")
    w = _window(gui)
    _pick_custom(gui, w, d)
    data = gui.CUSTOM + str(d.resolve())
    monkeypatch.setattr(gui.QInputDialog, "getText", lambda *a, **k: ("mine", True))
    w._save_profile()
    assert json.loads(w.settings.value("profiles"))["mine"]["model"] == data
    w.model.setCurrentIndex(0)
    w._apply_profile("mine")
    assert w.model.currentData() == data
    w.model_remove.click()
    now = w.model.currentData()
    w._apply_profile("mine")
    assert w.model.currentData() == now
    w.close()


def test_the_custom_entries_follow_the_language(gui, tmp_path):
    from kukkiri.i18n import set_language

    d = _folder(tmp_path)
    (d / "detector.pth").write_bytes(b"x")
    w = _window(gui)
    _pick_custom(gui, w, d)
    set_language("zh_CN")
    w._retranslate()
    assert w.model.currentText() == f"mine ({gui.tr('custom')})" != "mine (custom)"
    assert w.model.itemText(w.model.count() - 1) == gui.tr("+ Custom…") != "+ Custom…"
    set_language("en")
    w._retranslate()
    w.close()


def test_a_detectors_settings_file_is_part_of_its_identity_and_old_caches_stay(tmp_path):
    from kukkiri import custom

    det = tmp_path / "detector.safetensors"
    det.write_bytes(b"weights")
    (tmp_path / "detector.json").write_text('{"args": {"resolution": 576}}')
    first = custom.detector_digest(det)
    (tmp_path / "detector.json").write_text('{"args": {"resolution": 432}}')
    assert custom.detector_digest(det) != first
    pth = tmp_path / "detector.pth"
    pth.write_bytes(b"checkpoint")
    from kukkiri.weights import file_digest

    assert custom.detector_digest(pth) == file_digest(pth)


def test_strangers_files_that_would_cost_memory_or_crash_are_refused(tmp_path):
    import json
    import zipfile

    import torch

    from kukkiri import custom

    good = tmp_path / "good.pth"
    torch.save({"model": {"w": torch.zeros(2)}, "args": {"resolution": 576}}, good)
    custom._read_checkpoint(good)
    packed = tmp_path / "packed.pth"
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as dst:
        for i in src.infolist():
            dst.writestr(i.filename, src.read(i))
    with pytest.raises(custom.Unfit):
        custom._read_checkpoint(packed)
    odd = tmp_path / "odd.pth"
    torch.save({"model": {"w": torch.zeros(2)}, "args": [1, 2]}, odd)
    with pytest.raises(custom.Unfit):
        custom._read_checkpoint(odd)
    deep = tmp_path / "deep.safetensors"
    header = ("[" * 100000 + "]" * 100000).encode()
    deep.write_bytes(len(header).to_bytes(8, "little") + header)
    with pytest.raises(custom.Unfit):
        custom._tensors(deep)
    st = tmp_path / "detector.safetensors"
    st.write_bytes(b"x")
    (tmp_path / "detector.json").write_text("[" * 100000 + "]" * 100000)
    with pytest.raises(custom.Unfit):
        custom._detector_meta(st)
    (tmp_path / "detector.json").write_text(json.dumps({"args": {"resolution": 10**9}}))
    with pytest.raises(custom.Unfit):
        custom.check_detector(st, tmp_path / "no-weights", V)
