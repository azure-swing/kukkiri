
import os
import sys
from pathlib import Path

DATA = "data"


def setup(app: Path | None = None) -> Path | None:
    data = Path(app or Path(sys.executable).resolve().parent) / DATA
    if not data.is_dir():
        own_temp()
        return None
    folders = {"LOCALAPPDATA": "local", "APPDATA": "roaming", "PROGRAMDATA": "programdata", "TEMP": "temp", "TMP": "temp",
               "TRITON_CACHE_DIR": "triton", "CUDA_CACHE_PATH": "cuda"}
    for var, sub in folders.items():
        (data / sub).mkdir(exist_ok=True)
        os.environ[var] = str(data / sub)
    os.environ["KUKKIRI_PORTABLE"] = str(data)
    import tempfile

    tempfile.tempdir = None
    own_temp()
    return data


def own_temp() -> None:
    temp = os.environ.get("KUKKIRI_TEMP")
    if not temp:
        return
    try:
        Path(temp).mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    for var in ("TEMP", "TMP", "TMPDIR"):
        os.environ[var] = temp
    import tempfile

    tempfile.tempdir = None


def settings_file() -> Path | None:
    data = os.environ.get("KUKKIRI_PORTABLE")
    return Path(data) / "kukkiri.ini" if data else None
