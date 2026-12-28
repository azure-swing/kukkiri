from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

VERSION = "v4"
BASE = "https://huggingface.co/treehog/kukkiri/resolve/main"
BASE_URL: str | None = f"{BASE}/{VERSION}"


def _base() -> str:
    from kukkiri.constants import hf_hub

    return BASE.replace("https://huggingface.co", hf_hub(), 1)
RELEASES = {
    "v4": ("seg_medium", {
        "detector.safetensors": ("detector.safetensors", 141176868, "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327"),
        "detector.json": ("detector.json", 2326, "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429"),
        "restorer.safetensors": ("restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766"),
        "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0"),
        "detector-restore.safetensors": ("restore/detector.safetensors", 141176868, "97a73959ace88973a9eb4a1bf7aab931ef3c8ce9671b979597521dd4986f5340"),
        "detector-restore.json": ("restore/detector.json", 2326, "4b6536e9df401d62b49b0df81a803ad5e74ad29e7294ea3c83de2a156d0d85f4"),
        "detector-restore-b32-fp16.onnx": ("restore/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a4dfc5adfce2a720d8da5bbcfb1d8c05f7ffdde8a2c119cad2fe05e492cdaa77"),
    }),
    "ltx-v1.2": ("seg_medium", {
        "detector.safetensors": ("detector.safetensors", 141176868, "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327"),
        "detector.json": ("detector.json", 2326, "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429"),
        "restorer.safetensors": ("restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766"),
        "transformer.safetensors": ("shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors", 13364075432, "43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09"),
        "vae.safetensors": ("shared/ltx-2.5-22b-distilled/ltx-vae.safetensors", 1452269922, "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
        "prompt.safetensors": ("shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors", 8388704, "46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511"),
        "lora.safetensors": ("ltx-v1.2-lora.safetensors", 1308756368, "78a98c2f09f7069ada663d5105ec0a8a6b6896d002cf65026b3e723efa3c23b4"),
        "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0"),
        "detector-restore.safetensors": ("restore/detector.safetensors", 141176868, "97a73959ace88973a9eb4a1bf7aab931ef3c8ce9671b979597521dd4986f5340"),
        "detector-restore.json": ("restore/detector.json", 2326, "4b6536e9df401d62b49b0df81a803ad5e74ad29e7294ea3c83de2a156d0d85f4"),
        "detector-restore-b32-fp16.onnx": ("restore/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a4dfc5adfce2a720d8da5bbcfb1d8c05f7ffdde8a2c119cad2fe05e492cdaa77"),
    }),
    "ltx-v1.1": ("seg_medium", {
        "detector.safetensors": ("detector.safetensors", 141176868, "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327"),
        "detector.json": ("detector.json", 2326, "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429"),
        "restorer.safetensors": ("restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766"),
        "transformer.safetensors": ("shared/ltx-2.5-22b-distilled/ltx-transformer.safetensors", 13364075432, "43e7d04bb8778f608971062a01217f75e638fe2b9f49505fbcd8e9f0986bfb09"),
        "vae.safetensors": ("shared/ltx-2.5-22b-distilled/ltx-vae.safetensors", 1452269922, "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
        "prompt.safetensors": ("shared/ltx-2.5-22b-distilled/ltx-prompt.safetensors", 8388704, "46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511"),
        "lora.safetensors": ("ltx-v1.1-lora.safetensors", 1308756368, "607b75857810ce3fdcdf74947bb039f0ddcccbd72f9bfee5770e04e979795d57"),
        "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0"),
        "detector-restore.safetensors": ("restore/detector.safetensors", 141176868, "97a73959ace88973a9eb4a1bf7aab931ef3c8ce9671b979597521dd4986f5340"),
        "detector-restore.json": ("restore/detector.json", 2326, "4b6536e9df401d62b49b0df81a803ad5e74ad29e7294ea3c83de2a156d0d85f4"),
        "detector-restore-b32-fp16.onnx": ("restore/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a4dfc5adfce2a720d8da5bbcfb1d8c05f7ffdde8a2c119cad2fe05e492cdaa77"),
    }),
    "ltx-v1": ("seg_medium", {
        "detector.safetensors": ("detector.safetensors", 141176868, "43a37ca65c3d6a6d8cca9c2feb8e5621b908bb085a718208f790a62ccb821327"),
        "detector.json": ("detector.json", 2326, "c9367acbefd8df6a6e526e4f84f920e1eb0a0f3c091436474533131bb85a4429"),
        "restorer.safetensors": ("restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766"),
        "transformer.safetensors": ("ltx-transformer.safetensors", 13364075432, "9712079e1b0ee20a9a47efbd0278cc4fb0eb7b88f9571e9d4d9fdfec70ccc94e"),
        "vae.safetensors": ("ltx-vae.safetensors", 1452269922, "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
        "prompt.safetensors": ("ltx-prompt.safetensors", 8388704, "46f8652e075d12b501f6a21bda80e373dd956aa0f1ce897ca0c82ff7b21af511"),
        "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a9371a3a7899cc22e6be127cb1fb7b61e7cc79e2eeb5523a3eb13afbd2c107e0"),
        "detector-restore.safetensors": ("restore/detector.safetensors", 141176868, "97a73959ace88973a9eb4a1bf7aab931ef3c8ce9671b979597521dd4986f5340"),
        "detector-restore.json": ("restore/detector.json", 2326, "4b6536e9df401d62b49b0df81a803ad5e74ad29e7294ea3c83de2a156d0d85f4"),
        "detector-restore-b32-fp16.onnx": ("restore/export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "a4dfc5adfce2a720d8da5bbcfb1d8c05f7ffdde8a2c119cad2fe05e492cdaa77"),
    }),
    "v3": ("seg_small", {
        "detector.safetensors": ("detector.safetensors", 135624836, "fbdd397d840844568c3a566c27ecda2ea5ad820bd9668bf6a6d73e3ef6982b31"),
        "detector.json": ("detector.json", 2323, "4515f9d18d358b3069b46f4a8b47e2162e4d2d278a577b06010cc17ce643852e"),
        "restorer.safetensors": ("restorer.safetensors", 39085084, "c7480977eb35246682fe6256959f7afe79f6db1f17ae8f6c2c16488a5fc6f766"),
        "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-small.h16.onnx", 63087963, "d224477c56d52d4b71d598ed408d5cc7fb04cf915480115356c7f0037ca9268a"),
    }),
}
VR_VERSION = "vr-v1"
RELEASES[VR_VERSION] = ("seg_medium", {
    "detector.safetensors": ("detector.safetensors", 143142972, "e82394f9f8d0bf2acc412379e060c28da96cbcb40d4f31855ab77171ae20c769"),
    "detector.json": ("detector.json", 2326, "d1ab8ba5c3449f0f6317aca9e316d7e33cc012fd81ece2e0664a8741a560dcf9"),
    "detector-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", 66250578, "e1e3bffbfa80190c651e75dd52b38b86a901891ee77ca23e044190f55d89a8fe"),
})
MODELS = [f"kiyo-{v}" for v in RELEASES if v != VR_VERSION]
PUBLISHED = {
    "ltx-v1.1": {
        **{k: f"ltx-v1/kiyo-ltx-v1-{k}" for k in RELEASES["ltx-v1"][1] if k != "transformer.safetensors"},
        "transformer.safetensors": "shared/ltx-2.5-22b-distilled/ltx-2.5-22b-distilled-transformer-int8.safetensors",
    },
}
PUBLISHED["ltx-v1.2"] = dict(PUBLISHED["ltx-v1.1"])
SHARED = "shared"
DETECTORS = "detectors"
COMPONENTS = (SHARED, DETECTORS)
RESTORE_DETECTORS: dict[str, dict[str, tuple[str, int, str]]] = {
    "v2": {
        "detector-restore.safetensors": ("detector.safetensors", 141176868, "7b312f555dbe758cd97dfb7ee2ca3dc13b3c4017aa3138509ab944eb5c3e2ee4"),
        "detector-restore.json": ("detector.json", 2552, "8243d669afe2c1930f6f78347c1071aefe81cdf7c4196c229ffbfd3d991029a8"),
        "detector-restore-b32-fp16.onnx": ("export_b32_fp16/rfdetr-seg-medium.h16.onnx", 65103632, "72aa2d0c42accca5a5fa16b1e2e4a237b1dccd654c139aec10af92628681b51a"),
    },
}
OWN_DETECTOR = "v1"
DETECTOR_NAMES = (OWN_DETECTOR, *RESTORE_DETECTORS)
DEFAULT_DETECTOR = "v2"


def is_component(local: str) -> bool:
    return "/" in local and local.split("/", 1)[0] in COMPONENTS


def use_restore_detector(version: str, name: str) -> None:
    size, table = RELEASES[version]
    table = {k: v for k, v in table.items() if not k.startswith("detector-restore")}
    published = dict(PUBLISHED.get(version, {}))
    folder = f"{DETECTORS}/detector-{name}"
    for key, (file, n, sha) in RESTORE_DETECTORS[name].items():
        table[key] = (f"{folder}/{file}", n, sha)
        published[key] = f"{folder}/kiyo-detector-{name}-{Path(file).name}"
    RELEASES[version], PUBLISHED[version] = (size, table), published


_SHIPPED = {v: (RELEASES[v], dict(PUBLISHED.get(v, {}))) for v in RELEASES}
_DETECTOR = [OWN_DETECTOR]


def detector_key(name: str) -> str:
    key = name.strip().lower().removeprefix("detector-")
    if key not in DETECTOR_NAMES:
        raise ValueError(f"unknown detector {name!r}: choose one of {', '.join(DETECTOR_NAMES)}")
    return key


def select_detector(name: str | None = None) -> str:
    name = detector_key(name or os.environ.get("KUKKIRI_DETECTOR") or DEFAULT_DETECTOR)
    for v, (release, published) in _SHIPPED.items():
        RELEASES[v] = release
        if published:
            PUBLISHED[v] = dict(published)
        else:
            PUBLISHED.pop(v, None)
        if name != OWN_DETECTOR and "detector-restore.safetensors" in release[1]:
            use_restore_detector(v, name)
    _DETECTOR[0] = name
    return name


def detector_name(version: str | None) -> str | None:
    return _DETECTOR[0] if "detector-restore.safetensors" in RELEASES.get(version, ("", {}))[1] else None


def _published(version: str, name: str) -> str:
    return PUBLISHED.get(version, {}).get(name) or f"{version}/kiyo-{version}-{name}"


def place(dest: Path, version: str, local: str) -> Path:
    d = Path(dest)
    return (d.parent if is_component(local) and d.name == version else d) / local


def _donors(dest: Path, version: str, name: str) -> list[Path]:
    path = PUBLISHED.get(version, {}).get(name, "")
    other, _, file = path.partition("/")
    if other not in RELEASES:
        return []
    locals_ = {other: RELEASES[other][1][file.removeprefix(f"kiyo-{other}-")][0],
               **{v: RELEASES[v][1][name][0] for v, table in PUBLISHED.items() if v != version and table.get(name) == path}}
    return list(dict.fromkeys(d / local for v, local in locals_.items()
                              for d in (Path(dest), Path(dest).parent / v, default_dir(v))))


def _needed(dest: Path | None, version: str, name: str) -> bool:
    return dest is None or not name.startswith("detector-restore") or own_restore_detector(dest, version) is None


def version_of(model: str | None) -> str:
    v = (model or f"kiyo-{VERSION}").removeprefix("kiyo-")
    if v not in RELEASES or v == VR_VERSION:
        raise ValueError(f"unknown model {model!r}; choose one of {', '.join(MODELS)}")
    return v


def pending_bytes(version: str = VERSION, dest: Path | None = None) -> int:
    def there(name: str, local: str, size: int) -> bool:
        found = [place(dest, version, local), *_by_hand(dest, version, name), *_donors(dest, version, name)]
        return any(p.is_file() and p.stat().st_size == size for p in found)

    return sum(size for name, (local, size, _) in RELEASES[version][1].items()
               if dest is None or not there(name, local, size) and _needed(dest, version, name)
               if NEEDS_ONNX or not local.endswith(".onnx"))


def copied_bytes(version: str, dest: Path) -> int:
    def has(paths: list[Path], size: int) -> bool:
        return any(p.is_file() and p.stat().st_size == size for p in paths)

    return sum(size for name, (local, size, _) in RELEASES[version][1].items()
               if not has([place(dest, version, local), *_by_hand(dest, version, name)], size)
               and has(_donors(dest, version, name), size)
               if NEEDS_ONNX or not local.endswith(".onnx"))


def download_size(version: str = VERSION, dest: Path | None = None) -> str:
    n = pending_bytes(version, dest)
    return f"{n / 1e9:.0f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def is_ltx(version: str) -> bool:
    return version.startswith("ltx-")


def detector_size(version: str = VERSION) -> str:
    return RELEASES[version][0]


def files(version: str = VERSION) -> dict:
    return {Path(_published(version, k)).name: v for k, v in RELEASES[version][1].items()}


def onnx_name(version: str = VERSION) -> str:
    return RELEASES[version][1]["detector-b32-fp16.onnx"][0]


NEEDS_ONNX = sys.platform != "darwin"
try:
    select_detector()
except ValueError:
    select_detector(DEFAULT_DETECTOR)
ONNX = onnx_name()
FILES = files()


def default_dir(version: str = VERSION) -> Path:
    if os.environ.get("KUKKIRI_WEIGHTS"):
        return Path(os.environ["KUKKIRI_WEIGHTS"])
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    per_user = base / "kukkiri" / "weights" / version
    root = os.environ.get("KUKKIRI_WEIGHTS_ROOT")
    if root and not (per_user.is_dir() and any(per_user.iterdir())):
        return Path(root) / version
    return per_user


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _by_hand(folder: Path, version: str, name: str) -> list[Path]:
    path = _published(version, name)
    return [Path(folder) / Path(path).name, Path(folder) / path]


def _adopt(target: Path, sources: list[Path], size: int, sha: str, log, copy: bool = False) -> bool:
    for src in (p for p in sources if p.is_file() and p.stat().st_size == size and p != target):
        log(f"found {src}, checking it ({size / 1e6:.0f} MB)")
        if _sha256(src) != sha:
            log(f"{src} does not match the release (damaged or incomplete): not used")
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if copy:
                import shutil

                part = target.with_name(f"{target.name}.part")
                shutil.copyfile(src, part)
                part.replace(target)
            elif src.is_symlink():
                target.symlink_to(src.resolve())
            else:
                src.replace(target)
        except OSError as e:
            log(f"could not {'copy' if copy else 'move'} {src} to {target} ({e}): not used")
            continue
        return True
    return False


def _onnx_fits(dest: Path, version: str, local: str) -> bool:
    det = (Path(local).parent.parent / "detector.safetensors").as_posix()
    want = next(sha for d, _, sha in RELEASES[version][1].values() if d == det)
    path = place(dest, version, det)
    if not path.is_file() or _sha256(path) != want:
        return False
    _drop_stale_derived(path.parent)
    return True


def _stamp_release_onnx(dest: Path, version: str) -> None:
    table = RELEASES[version][1].values()
    for local, _, sha in table:
        det_local = (Path(local).parent.parent / "detector.safetensors").as_posix()
        onnx, det = place(dest, version, local), place(dest, version, det_local)
        if not local.endswith(".onnx") or not onnx.is_file() or not det.is_file() or (det.parent / STAMP).is_file():
            continue
        want = next(h for d, _, h in table if d == det_local)
        if _sha256(onnx) == sha and _sha256(det) == want:
            (det.parent / STAMP).write_text(want + "\n")


def _no_onnx(det: Path, version: str, dest: Path) -> RuntimeError:
    return RuntimeError(f"{det} is not kiyo-{version}'s detector and has no exported ONNX next to it, which this system "
                        "cannot make. Pick an empty Weights folder for the published model, or run kukkiri "
                        f"download-weights \"{dest}\" --model kiyo-{version} to replace the files that differ")


def adopt(dest: Path, version: str = VERSION, log=print, roots=None) -> list[str]:
    dest, got = Path(dest), []
    for name, (local, size, sha) in RELEASES[version][1].items():
        target = place(dest, version, local)
        det = target.parent.parent if local.endswith(".onnx") else target.parent
        if target.is_file() or (local.endswith(".onnx") and not NEEDS_ONNX):
            continue
        if (det / "detector.pth").is_file() and not (det / STAMP).is_file():
            continue
        if local.endswith(".onnx") and not _onnx_fits(dest, version, local):
            continue
        sources = [p for r in roots or (dest,) for p in _by_hand(r, version, name)]
        if _adopt(target, sources, size, sha, log) or _adopt(target, _donors(dest, version, name), size, sha, log, copy=True):
            got.append(local)
    return got


def verify(dest: Path, version: str = VERSION) -> list[str]:
    bad = []
    for key, (name, (local, size, sha)) in zip(RELEASES[version][1], files(version).items()):
        if local.endswith(".onnx") and not NEEDS_ONNX or not _needed(dest, version, key):
            continue
        p = place(dest, version, local)
        if not p.is_file() or p.stat().st_size != size or _sha256(p) != sha:
            bad.append(name)
    return bad


RETRIES = 10
READ_TIMEOUT_S = 60


def _fetch(url: str, part: Path, size: int, log, retries: int = RETRIES, wait_s: float = 5.0):
    import http.client
    import time
    import urllib.error

    h, got = hashlib.sha256(), 0
    if part.exists() and part.stat().st_size <= size:
        if part.stat().st_size:
            log(f"continuing from {part.stat().st_size / 1e6:.0f} MB (checking what is there first)")
        with open(part, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
                got += len(block)
    else:
        part.unlink(missing_ok=True)
    failures = 0
    while got < size:
        req = urllib.request.Request(url, headers={"Range": f"bytes={got}-"} if got else {})
        try:
            with urllib.request.urlopen(req, timeout=READ_TIMEOUT_S) as r:
                if got and r.status != 206:
                    h, got = hashlib.sha256(), 0
                with open(part, "ab" if got else "wb") as f:
                    for block in iter(lambda: r.read(1 << 20), b""):
                        f.write(block)
                        h.update(block)
                        got += len(block)
                        failures = 0
                        print(f"\rdownload: {100 * got / size:5.1f}%", end="", file=sys.stderr, flush=True)
            if got < size:
                raise ConnectionError("the connection closed early")
        except (OSError, urllib.error.URLError, ConnectionError, http.client.HTTPException) as e:
            if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code not in (408, 429):
                raise RuntimeError(f"the download location refused {url.rsplit('/', 1)[-1]} (HTTP {e.code})") from e
            failures += 1
            if failures > retries:
                raise RuntimeError(f"the download stopped at {got / 1e9:.1f} of {size / 1e9:.1f} GB ({e}). Run it again "
                                   "to continue from there") from e
            log(f"\nconnection lost at {got / 1e9:.2f} of {size / 1e9:.2f} GB ({e}); continuing in {wait_s:.0f} s "
                f"(try {failures} of {retries})")
            time.sleep(wait_s)
    return h, got


def download(dest: Path, base_url: str | None = None, log=print, version: str = VERSION, roots=None,
             repair: bool = False) -> None:
    base = (base_url or f"{_base()}/{version}").rstrip("/")
    if not base:
        raise RuntimeError("no download location; pass it with --base-url")
    dest = Path(dest)
    row = RELEASES[version][1].get("detector-restore.safetensors")
    restore = [place(dest, version, row[0]).parent] if row and own_restore_detector(dest, version) is None else []
    for d in dict.fromkeys((dest, *([dest / RESTORE_DIR] if not row else []), *restore)):
        if (d / "detector.pth").is_file() and not (d / STAMP).is_file():
            raise RuntimeError(f"{d} holds your own trained detector (detector.pth): kukkiri does not download into it. "
                               "Pick an empty Weights folder for the published model, or add the missing files yourself")
    dest.mkdir(parents=True, exist_ok=True)
    adopt(dest, version, log, roots)
    _stamp_release_onnx(dest, version)
    table = files(version)
    root = base[: -len(version) - 1] if base.endswith(f"/{version}") else None
    remote = {Path(p).name: p for p in PUBLISHED.get(version, {}).values()} if root else {}
    keys = dict(zip(table, RELEASES[version][1]))
    todo = verify(dest, version) if repair else [n for n, (local, _, _) in table.items()
                                                 if not place(dest, version, local).is_file()
                                                 and (NEEDS_ONNX or not local.endswith(".onnx"))]
    todo = [n for n in todo if _needed(dest, version, keys[n])]
    if sys.platform == "win32" and not repair:
        for local in (table[n][0] for n in todo if table[n][0].endswith(".onnx")):
            det = place(dest, version, (Path(local).parent.parent / "detector.safetensors").as_posix())
            if det.is_file() and not _onnx_fits(dest, version, local):
                raise _no_onnx(det, version, dest)
    if todo:
        log(f"not in {dest} yet: " + ", ".join(f"{name} (as {table[name][0]})" for name in todo))
    for name in todo:
        local, size, sha = table[name]
        if local.endswith(".onnx") and not _onnx_fits(dest, version, local):
            det = place(dest, version, (Path(local).parent.parent / "detector.safetensors").as_posix())
            if sys.platform != "win32":
                log(f"{name}: not taken, {det} is not kiyo-{version}'s detector (its own ONNX is made instead)")
                continue
            raise _no_onnx(det, version, dest)
        target = place(dest, version, local)
        by_hand = [p for r in roots or (dest,) for p in _by_hand(r, version, keys[name])]
        if repair and (_adopt(target, by_hand, size, sha, log)
                       or _adopt(target, _donors(dest, version, keys[name]), size, sha, log, copy=True)):
            continue
        part = target.with_name(f"{target.name}.part")
        part.parent.mkdir(parents=True, exist_ok=True)
        log(f"downloading {name} ({size / 1e6:.0f} MB)")
        try:
            h, got = _fetch(f"{root}/{remote[name]}" if name in remote else f"{base}/{name}", part, size, log)
        except RuntimeError as e:
            left = todo[todo.index(name):]
            page = base.replace("/resolve/", "/tree/")
            if remote:
                left = [_published(version, keys[n]) for n in left]
                folders = ", ".join(dict.fromkeys(Path(p).parent.as_posix() for p in left))
                page = f"{root.replace('/resolve/', '/tree/')} (folders {folders})"
            raise RuntimeError(f"{e}. Still missing: {', '.join(left)}. Without a connection, download them from {page} "
                               f"into {dest} and start again") from e
        print(file=sys.stderr)
        if got != size or h.hexdigest() != sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{name}: download does not match the release (size {got}, sha256 {h.hexdigest()})")
        part.replace(target)
    if todo and base.endswith(f"/{version}"):
        try:
            urllib.request.urlopen(f"{base[: -len(version) - 1]}/config.json", timeout=10).close()
        except OSError:
            pass
    differ = [] if repair else [n for n in verify(dest, version) if place(dest, version, table[n][0]).is_file()]
    if differ:
        log(f"kept, though they differ from kiyo-{version}: {', '.join(differ)} (download-weights replaces them)")
    log(f"weights kiyo-{version} ready in {dest}")


def missing(weights_dir: Path, version: str = VERSION) -> list[str]:
    d = Path(weights_dir)
    out = []
    release = (d / "detector.safetensors").is_file() and (d / "detector.json").is_file()
    if release and NEEDS_ONNX and not (d / onnx_name(version)).is_file():
        out.append("detector")
    elif not ((d / "detector.pth").is_file() or release):
        out.append("detector")
    own = own_restore_detector(d, version)
    if own is not None and not _loadable(own) and "detector" not in out:
        out.append("detector")
    if release and own is None and any(
            not place(d, version, local).is_file() for local, _, _ in RELEASES.get(version, ("", {}))[1].values()
            if local.startswith((f"{RESTORE_DIR}/", f"{DETECTORS}/")) and (NEEDS_ONNX or not local.endswith(".onnx"))):
        out += [] if "detector" in out else ["detector"]
    if not ((d / "primary.pth").is_file() or (d / "restorer.safetensors").is_file()):
        out.append("restorer")
    ltx = [*ltx_paths(d, version), *([lora_path(d, version)] if has_adapter(version) else [])]
    if is_ltx(version) and not all(p.is_file() for p in ltx):
        out.append("ltx")
    return out


STAMP = "detector.sha256"


def _drop_stale_derived(d: Path) -> None:
    src = d / "detector.safetensors"
    if not src.is_file():
        return
    digest = _sha256(src)
    stamp = d / STAMP
    if stamp.is_file() and stamp.read_text().strip() == digest:
        return
    import shutil

    (d / "detector.pth").unlink(missing_ok=True)
    for exp in d.glob("export_b*"):
        shutil.rmtree(exp, ignore_errors=True)
    stamp.write_text(digest + "\n")


def detector_checkpoint(weights_dir: Path) -> Path:
    d = Path(weights_dir)
    _drop_stale_derived(d)
    ckpt = d / "detector.pth"
    if not ckpt.is_file():
        import torch
        from safetensors.torch import load_file

        meta = json.loads((d / "detector.json").read_text())
        tmp = d / "detector.pth.part"
        torch.save({"model": load_file(str(d / "detector.safetensors")), **meta}, tmp)
        tmp.replace(ckpt)
    return ckpt


RESTORE_DIR = "restore"


def own_restore_detector(weights_dir: Path, version: str | None) -> Path | None:
    if version and _DETECTOR[0] == OWN_DETECTOR and "detector-restore.safetensors" in RELEASES.get(version, ("", {}))[1]:
        return None
    r = Path(weights_dir) / RESTORE_DIR
    if (r / "detector.pth").is_file() and not (r / STAMP).is_file():
        return r
    shipped = _SHIPPED.get(version, (("", {}), {}))[0][1].get("detector-restore.safetensors")
    src = r / "detector.safetensors"
    if not src.is_file() or not shipped:
        return None
    stamp = r / STAMP
    if stamp.is_file():
        return r if stamp.read_text().strip() != shipped[2] else None
    if _sha256(src) != shipped[2]:
        return r
    stamp.write_text(shipped[2] + "\n")
    return None


def _loadable(d: Path) -> bool:
    return (d / "detector.pth").is_file() or (d / "detector.safetensors").is_file() and (d / "detector.json").is_file()


def restore_detector_dir(weights_dir: Path, version: str | None = None) -> Path:
    d = Path(weights_dir)
    own = own_restore_detector(d, version)
    if own is not None:
        return own
    row = RELEASES.get(version, ("", {}))[1].get("detector-restore.safetensors") if version else None
    r = place(d, version, row[0]).parent if row else d / RESTORE_DIR
    if (r / "detector.safetensors").is_file() or (r / "detector.pth").is_file():
        return r
    release = (d / "detector.safetensors").is_file() and not (d / "detector.pth").is_file() or (d / STAMP).is_file()
    return r if release and row else d


def vr_dir(weights_dir: Path) -> Path:
    return Path(weights_dir) / "vr"


def vr_missing(weights_dir: Path) -> bool:
    d = vr_dir(weights_dir)
    return not all((d / local).is_file() for local, _, _ in RELEASES[VR_VERSION][1].values())


LTX_FILES = ("ltx-transformer.safetensors", "ltx-vae.safetensors", "ltx-prompt.safetensors")


LORA_FILE = "ltx-lora.safetensors"
LORAS = {"ltx-v1": (1308756832, "806ea78fcfdd09db0623f5f8f009606be472cb383c51359aa7d732308c3b10ce")}


def lora_path(weights_dir: Path, version: str | None = None) -> Path:
    row = RELEASES.get(version, ("", {}))[1].get("lora.safetensors")
    return place(weights_dir, version, row[0]) if row else Path(weights_dir) / LORA_FILE


def fetch_lora(weights_dir: Path, version: str, log=print) -> Path:
    size, sha = LORAS[version]
    dest = lora_path(weights_dir)
    if dest.is_file() and dest.stat().st_size == size:
        return dest
    if dest.is_file():
        raise RuntimeError(f"{dest} is not kiyo-{version}'s adapter (another size); move it aside to download the "
                           "published one")
    if _adopt(dest, _by_hand(weights_dir, version, "lora.safetensors"), size, sha, log):
        return dest
    part = dest.with_name(f"{LORA_FILE}.part")
    log(f"downloading the kiyo-ltx adapter for --ltx-strength ({size / 1e9:.1f} GB, once)")
    h, got = _fetch(f"{_base()}/{version}/kiyo-{version}-lora.safetensors", part, size, log)
    print(file=sys.stderr)
    if got != size or h.hexdigest() != sha:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"kiyo-{version}-lora.safetensors: download does not match the release")
    part.replace(dest)
    return dest


def has_adapter(version: str | None) -> bool:
    return "lora.safetensors" in RELEASES.get(version, ("", {}))[1]


def takes_lora(version: str | None) -> bool:
    return has_adapter(version)


_DIGESTS: dict = {}


def file_digest(path: str | Path) -> str:
    st = Path(path).stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _DIGESTS:
        _DIGESTS[key] = _sha256(Path(path))
    return _DIGESTS[key]


def file_id(path: str | Path) -> str:
    return file_digest(path)[:8]


def adapter_extra(version: str | None, strength: float) -> float:
    return strength - (0.0 if has_adapter(version) else 1.0)


def ltx_paths(weights_dir: Path, version: str | None = None) -> tuple[Path, Path, Path]:
    table = {Path(local).name: local for local, _, _ in RELEASES.get(version, ("", {}))[1].values()}
    return tuple(place(weights_dir, version, table.get(n, n)) for n in LTX_FILES)


def restorer_weights(weights_dir: Path) -> Path:
    d = Path(weights_dir)
    return d / "primary.pth" if (d / "primary.pth").is_file() else d / "restorer.safetensors"
