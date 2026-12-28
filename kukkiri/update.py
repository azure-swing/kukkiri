
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

from kukkiri.constants import HF_REPO, PUBLIC_REPO, hf_hub

LATEST_URL = f"https://api.github.com/repos/{PUBLIC_REPO}/releases/latest"
RELEASES_URL = f"https://api.github.com/repos/{PUBLIC_REPO}/releases?per_page=30"
URL_ENV = "KUKKIRI_UPDATE_URL"
RUNTIME_FILE = "runtime.txt"
STAGED, OLD, MARKER = "kukkiri.new", "kukkiri.old", "kukkiri-update.json"
OLD_INFO = "kukkiri-dist-info.old"
FAILED = "kukkiri-update-failed.json"
ROLLED_BACK = "kukkiri.failed"
LOG = "kukkiri-update.log"
LOG_BYTES = 200_000
_RUNTIME_ASSET = re.compile(r"^runtime-(?P<v>[^-]+)-(?P<fp>[0-9a-f]{16,64})\.txt$")
_AMD_RUNTIME_ASSET = re.compile(r"^runtime-amd-(?P<v>[^-]+)-(?P<fp>[0-9a-f]{16,64})\.txt$")
VARIANT_FILE = "variant.txt"


@dataclass
class Release:
    version: str
    notes: str
    page: str
    wheel_url: str | None = None
    wheel_sha256: str | None = None
    runtime: str | None = None
    setup_url: str | None = None
    setup_sha256: str | None = None


def note(line: str) -> None:
    from datetime import datetime

    from kukkiri import health

    try:
        d = health.log_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / LOG
        if path.exists() and path.stat().st_size > LOG_BYTES:
            path.write_text(path.read_text(encoding="utf-8", errors="replace")[-LOG_BYTES // 2 :], encoding="utf-8")
        home = str(Path.home())
        for h in (home.replace("\\", "\\\\"), home, home.replace("\\", "/")):
            line = line.replace(h, "~")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")
    except OSError:
        pass


ANNOUNCE_URL = f"https://huggingface.co/{HF_REPO}/resolve/main/announcements.json"
ANNOUNCE_ENV = "KUKKIRI_ANNOUNCE_URL"


def announce_url() -> str:
    return os.environ.get(ANNOUNCE_ENV) or ANNOUNCE_URL.replace("https://huggingface.co", hf_hub(), 1)


@dataclass
class Announcement:
    id: str
    text: str
    link: str | None = None


def announcements(data: dict, running: str, lang: str, today: str, seen: set[str]) -> tuple[list[Announcement], str | None]:
    out = []
    for m in data.get("messages") or []:
        try:
            mid, text = str(m["id"]), m["text"]
            text = text.get(lang) or text.get("en") if isinstance(text, dict) else str(text)
            if not text or "," in mid or mid in seen or (m.get("until") and str(m["until"]) < today):
                continue
            if m.get("below") and not newer(str(m["below"]), running):
                continue
            link = m.get("link")
            out.append(Announcement(mid, str(text)[:1000], str(link) if link and str(link).startswith("https://") else None))
        except (KeyError, TypeError, AttributeError):
            continue
    minimum = str(data.get("minimum") or "")
    return out[:3], (minimum if minimum and newer(minimum, running) else None)


def latest_url() -> str:
    return os.environ.get(URL_ENV) or LATEST_URL


def releases_url() -> str | None:
    return None if os.environ.get(URL_ENV) else RELEASES_URL


def notes_since(releases, installed: str, latest: str) -> str | None:
    found = {}
    for api in releases if isinstance(releases, list) else []:
        if not isinstance(api, dict) or api.get("draft") or api.get("prerelease"):
            continue
        tag = str(api.get("tag_name") or "")
        if re.fullmatch(r"v?\d+\.\d+\.\d+", tag) and newer(v := tag.lstrip("v"), installed) and not newer(v, latest):
            found[v] = changes(str(api.get("body") or ""))
    if len(found) < 2:
        return None
    order = sorted(found, key=lambda v: tuple(int(x) for x in v.split(".")), reverse=True)
    return "\n\n".join(f"## {v}\n\n{found[v]}" for v in order)


def changes(notes: str | None) -> str:
    text = re.sub(r"\A\s*Windows: \[download[^\n]*\n", "", (notes or "").replace("\r\n", "\n"))
    cut = [m.start() for m in re.finditer(r"^## Install[ \t]*$", text, flags=re.M)]
    return (text[:cut[-1]] if cut else text).strip()


def parse(api: dict, amd: bool = False) -> Release | None:
    tag = str(api.get("tag_name") or "")
    if not re.fullmatch(r"v?\d+\.\d+\.\d+", tag):
        return None
    v = tag.lstrip("v")
    setup = f"kukkiri-setup-amd-{v}" if amd else f"kukkiri-setup-{v}"
    rel = Release(v, str(api.get("body") or ""), str(api.get("html_url") or ""),
                  setup_url=f"{hf_hub()}/{HF_REPO}/resolve/main/windows/{setup}.exe")
    for a in api.get("assets") or []:
        name, digest = str(a.get("name") or ""), str(a.get("digest") or "")
        sha = digest[len("sha256:"):] if digest.startswith("sha256:") else None
        if name == f"kukkiri-{v}-py3-none-any.whl":
            rel.wheel_url, rel.wheel_sha256 = a.get("browser_download_url"), sha
        elif (m := (_AMD_RUNTIME_ASSET if amd else _RUNTIME_ASSET).match(name)) and m["v"] == v:
            rel.runtime = m["fp"]
        elif name == f"{setup}.sha256":
            rel.setup_sha256 = a.get("browser_download_url")
    if amd and not (rel.runtime and rel.setup_sha256):
        return None
    return rel


def newer(version: str, installed: str) -> bool:
    def parts(v: str):
        m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\.dev(\d+))?", v.lstrip("v"))
        if m is None:
            raise ValueError(v)
        dev = m[4]
        return (int(m[1]), int(m[2]), int(m[3]), 0 if dev is not None else 1, int(dev or 0))

    try:
        return installed.lstrip("v") != "0.0.0.dev0" and parts(version) > parts(installed)
    except ValueError:
        return False


TEST_BUILD = "test-build.txt"


def test_build() -> bool:
    app = install_dir()
    return app is not None and (app / TEST_BUILD).exists()


def amd_build() -> bool:
    app = install_dir()
    try:
        return app is not None and (app / VARIANT_FILE).read_text().strip() == "amd"
    except OSError:
        return False


def install_dir() -> Path | None:
    app = Path(sys.executable).resolve().parent
    return app if sys.platform == "win32" and (app / "kukkiri-gui.pyw").exists() else None


def site_packages(app: Path) -> Path:
    return app / "Lib" / "site-packages"


def installed_runtime(app: Path) -> str | None:
    try:
        return (app / RUNTIME_FILE).read_text().strip() or None
    except OSError:
        return None


def kind(rel: Release, app: Path | None) -> str:
    if app is None:
        return "manual"
    here = installed_runtime(app)
    if here and rel.runtime == here and rel.wheel_url and rel.wheel_sha256:
        return "code"
    return "full"


def failed(app: Path) -> set[str]:
    try:
        return set(json.loads((site_packages(app) / FAILED).read_text()))
    except (OSError, ValueError):
        return set()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class UpdateError(RuntimeError):
    pass


def stage(wheel: Path, rel: Release, app: Path, python: Path | None = None) -> None:
    if not rel.wheel_sha256 or sha256(wheel) != rel.wheel_sha256:
        raise UpdateError("the download does not match the release (checksum)")
    site = site_packages(app)
    tmp = app / "update-staging"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        with zipfile.ZipFile(wheel) as z:
            names = [n for n in z.namelist() if n.startswith("kukkiri/") or re.match(r"kukkiri-[^/]+\.dist-info/", n)]
            if not any(n == "kukkiri/__init__.py" for n in names):
                raise UpdateError("the download is not a kukkiri package")
            for n in names:
                if ".." in Path(n).parts:
                    raise UpdateError("the download has unexpected paths")
                z.extract(n, tmp)
        info = next(tmp.glob("kukkiri-*.dist-info"), None)
        code = (f"import sys; sys.path.insert(0, {str(tmp)!r}); import kukkiri, kukkiri.gui; "
                f"sys.exit(0 if kukkiri.__version__ == {rel.version!r} else 3)")
        r = subprocess.run([str(python or app / "python.exe"), "-c", code], capture_output=True, text=True, timeout=300,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            raise UpdateError(f"the new version does not start here: {(r.stderr or '').strip()[-300:]}")
        for leftover in (site / STAGED, site / MARKER):
            shutil.rmtree(leftover, ignore_errors=True) if leftover.is_dir() else leftover.unlink(missing_ok=True)
        (tmp / "kukkiri").replace(site / STAGED)
        dist = None
        if info is not None:
            dist = info.name
            shutil.rmtree(site / (dist + ".new"), ignore_errors=True)
            info.replace(site / (dist + ".new"))
        (site / MARKER).write_text(json.dumps({"version": rel.version, "dist_info": dist, "state": "staged"}))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def waiting(app: Path, running: str) -> str | None:
    try:
        m = json.loads((site_packages(app) / MARKER).read_text())
    except (OSError, ValueError):
        return None
    v = str(m.get("version") or "")
    return v if m.get("state") == "staged" and v and newer(v, running) else None


def finish(app: Path, running: str) -> None:
    site = site_packages(app)
    try:
        m = json.loads((site / MARKER).read_text())
    except (OSError, ValueError):
        if not (site / MARKER).exists():
            shutil.rmtree(site / ROLLED_BACK, ignore_errors=True)
        return
    if m.get("state") == "swapped" and m.get("version") == running:
        try:
            (site / MARKER).unlink()
        except OSError:
            return
        shutil.rmtree(site / OLD, ignore_errors=True)
        shutil.rmtree(site / OLD_INFO, ignore_errors=True)
