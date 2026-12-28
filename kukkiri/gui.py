from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QEvent, QLocale, QProcess, QProcessEnvironment, QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QActionGroup, QColor, QDesktopServices, QIcon, QPainter, QPalette, QPen, QPixmap
from kukkiri import custom
from kukkiri.cli import APP_DEFAULT_MODEL, LTX_MIN_SIZE_PCT, VIDEO_EXTS, _seconds, collect_videos, default_model
from kukkiri.constants import DISCORD_INVITES, HF_REPO, PUBLIC_REPO
from kukkiri.i18n import LANGUAGES, set_language, system_language, tr
from kukkiri.mux import partial_path
from kukkiri.split import BUSY_EXIT, job_dir
from kukkiri.theme import THEMES
from kukkiri.weights import MODELS as ALL_MODELS
from kukkiri.weights import default_dir, download_size, is_ltx, missing, pending_bytes, version_of

from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

MAC = sys.platform == "darwin"
WHEN_DONE = (("Do nothing", ""), ("Sleep", "sleep"), *([] if MAC else [("Shut down", "shutdown")]))
WHEN_DONE_WAIT_S = 60
WHEN_DONE_TIP = "What the PC does when every video in the queue is done (not when you press Stop). You get a minute to cancel."


def _power_icon(color: QColor, moon: bool = False, size: int = 16) -> QIcon:
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    d = size * 2
    if moon:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(int(d * 0.12), int(d * 0.12), int(d * 0.76), int(d * 0.76))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
        p.drawEllipse(int(d * 0.34), int(d * 0.02), int(d * 0.66), int(d * 0.66))
    else:
        pen = QPen(color, d * 0.11)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        m = d * 0.18
        p.drawArc(int(m), int(m), int(d - 2 * m), int(d - 2 * m), 120 * 16, 300 * 16)
        p.drawLine(int(size), int(d * 0.1), int(size), int(size))
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


def power_command(action: str, platform: str = sys.platform) -> list[str] | None:
    if platform == "win32":
        return ["shutdown", "/s", "/f", "/t", "0"] if action == "shutdown" else None
    if platform == "darwin":
        return ["pmset", "sleepnow"]
    return ["systemctl", "poweroff" if action == "shutdown" else "suspend"]


def _power(action: str) -> None:
    import subprocess

    cmd = power_command(action)
    if cmd is None:
        import ctypes

        suspend = ctypes.windll.powrprof.SetSuspendState
        suspend.restype = ctypes.c_ubyte
        if not suspend(0, 0, 0):
            raise ctypes.WinError()
        return
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=60, creationflags=flags)
    except subprocess.TimeoutExpired:
        return
    if r.returncode != 0:
        raise OSError(f"{' '.join(cmd)} exited with {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}")


PROFILE_KEYS = ("model", "sensitivity", "vr", "ltx_strength", "ltx_min_size", "codec", "quality", "max_1080p",
                "skip_check", "keep_fps", "patch")
PATCH_REFUSES = {"--start", "--duration", "--vr", "--gpus", "--max-1080p"}


def _patch_fits(args: list[str]) -> bool:
    return not PATCH_REFUSES & set(args)


MODELS = [m for m in ALL_MODELS if not (MAC and is_ltx(version_of(m)))]

_PROGRESS_RE = re.compile(r"^(\w+):\s+([\d.]+)%(?:, ([\d.]+) min left)?(?:, (\d+) fps)?")
_LOG_NOISE_RE = re.compile(
    r"INVALID INDEX|Unable to load package|^nanobind:|^- (leaked|\.\.\. skipped)"
    r"|rf-detr - (Using a different number of positional encodings|Using patch size|Checkpoint has \d+ classes)"
    r"|tensorrt\.plugin module is experimental|Unable to import quantiz|torch\._opaque_base is deprecated"
    r"|register_opaque_type is deprecated|typ='reference' is deprecated|Not enough SMs to use max_autotune"
    r"|^watch it while it restores:"
)
_NOISE_RE = re.compile(r"WARN|Warning|^W\d{4} |\[TRT\] \[W\]|^PyNvVideoCodec:|Unable to import quantiz")


def split_progress(line: str) -> list[str]:
    m = _PROGRESS_RE.match(line)
    rest = line[m.end():].strip() if m else ""
    return [line[:m.end()], rest] if rest else [line]


COLS = ["File", "", "Section", "Status", "Progress", "Speed", "Time left"]
_TRIM, _SECTION, _STATUS, _PROGRESS, _SPEED, _ETA = range(1, 7)

_QSS = """
QWidget {{ background: {bg}; color: {text}; font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt; }}
QLineEdit, QPlainTextEdit, QTableWidget {{ background: {card}; border: 1px solid {rule}; border-radius: 6px;
    selection-background-color: {accent}; selection-color: #ffffff; }}
QLineEdit {{ padding: 5px 8px; }}
QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {muted}; }}
QPlainTextEdit {{ padding: 4px; font-family: Consolas, "SF Mono", Menlo, monospace; font-size: 10pt; }}
QPushButton {{ background: {card}; border: 1px solid {rule}; border-radius: 8px; padding: 6px 16px; font-weight: 600; }}
QPushButton:hover {{ border-color: {muted}; }}
QPushButton:pressed {{ background: {code}; }}
QPushButton:disabled {{ color: {muted}; }}
QPushButton#primary {{ background: {accent}; border-color: {accent}; color: #ffffff; }}
QPushButton#primary:hover {{ border-color: {text}; }}
QPushButton#primary:disabled {{ background: {rule}; border-color: {rule}; color: {muted}; }}
QPushButton:flat {{ background: transparent; border: none; color: {muted}; }}
QPushButton:flat:checked {{ color: {accent}; }}
QTableWidget {{ gridline-color: {rule}; }}
QTableWidget::item {{ padding: 4px; }}
QTableWidget::item:selected {{ background: {code}; color: {text}; }}
QHeaderView::section {{ background: {code}; color: {muted}; border: none; border-bottom: 1px solid {rule};
    border-right: 1px solid {rule}; padding: 6px; font-weight: 600; }}
QTableCornerButton::section {{ background: {code}; border: none; }}
QProgressBar {{ background: {code}; border: none; border-radius: 5px; margin: 3px 8px; color: {text}; font-size: 10pt; font-weight: 600; }}
QProgressBar::chunk {{ background: {bar}; border-radius: 5px; }}
QComboBox {{ background: {card}; border: 1px solid {rule}; border-radius: 6px; padding: 4px 8px; }}
QComboBox:focus {{ border-color: {muted}; }}
QComboBox QAbstractItemView {{ background: {card}; selection-background-color: {code}; selection-color: {text}; }}
QToolButton#whenDone {{ background: {card}; border: 1px solid {rule}; border-radius: 8px; padding: 5px 7px; color: {muted}; }}
QToolButton#whenDone:hover {{ border-color: {muted}; }}
QToolButton#whenDone[armed="true"] {{ border-color: {accent}; color: {accent}; font-weight: 600; }}
QToolButton#whenDone::menu-indicator {{ image: none; width: 0; }}
QToolButton#watch, QToolButton#remove {{ background: {card}; border: 1px solid {rule}; border-radius: 8px; padding: 6px 16px; padding-right: 30px; font-weight: 600; }}
QToolButton#watch:hover, QToolButton#remove:hover {{ border-color: {muted}; }}
QToolButton#watch:pressed, QToolButton#remove:pressed {{ background: {code}; }}
QToolButton#watch:disabled, QToolButton#remove:disabled {{ color: {muted}; }}
QToolButton#watch::menu-button, QToolButton#remove::menu-button {{ border: none; border-left: 1px solid {rule}; width: 18px; }}
QCheckBox {{ spacing: 6px; }}
QCheckBox::indicator {{ width: 14px; height: 14px; border: 1px solid {muted}; border-radius: 3px; background: {card}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QToolButton {{ background: transparent; border: none; padding: 2px; }}
QToolButton:hover {{ color: {accent}; }}
QToolButton:disabled {{ color: {rule}; }}
QStatusBar {{ color: {muted}; }}
QStatusBar::item {{ border: none; }}
QMessageBox, QDialog {{ background: {bg}; }}
"""


def apply_theme(app: QApplication) -> None:
    dark = app.styleHints().colorScheme() == Qt.ColorScheme.Dark
    t = THEMES["dark" if dark else "light"]
    app.setStyle("Fusion")
    pal = app.palette()
    for role, key in ((QPalette.ColorRole.Window, "bg"), (QPalette.ColorRole.Base, "card"), (QPalette.ColorRole.Text, "text"),
                      (QPalette.ColorRole.WindowText, "text"), (QPalette.ColorRole.Button, "card"),
                      (QPalette.ColorRole.ButtonText, "text"), (QPalette.ColorRole.Highlight, "accent"),
                      (QPalette.ColorRole.PlaceholderText, "muted"), (QPalette.ColorRole.AlternateBase, "code")):
        pal.setColor(role, QColor(t[key]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(pal)
    app.setStyleSheet(_QSS.format(**t))


@dataclass
class Job:
    src: Path
    start: str
    duration: str
    status: str = "Waiting"
    status_args: dict | None = None
    output: Path | None = None


QUEUE_KEPT = 200


def _clock(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _section_text(job: Job) -> str:
    if job.duration:
        start = _seconds(job.start or "0")
        return f"{_clock(start)} - {_clock(start + _seconds(job.duration))}"
    return tr("from {start}", start=job.start) if job.start else tr("whole video")


class SectionDialog(QDialog):

    def __init__(self, parent, job: Job) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Restore only part of this video"))
        self.setMinimumWidth(380)
        self.start = QLineEdit(job.start)
        self.start.setPlaceholderText(tr("from the beginning (e.g. 37:45)"))
        self.duration = QLineEdit(job.duration)
        self.duration.setPlaceholderText(tr("to the end (e.g. 0:30 for 30 seconds)"))
        form = QFormLayout()
        form.addRow(tr("Start"), self.start)
        form.addRow(tr("Duration"), self.duration)
        self.error = QLabel("")
        buttons = QDialogButtonBox()
        buttons.addButton(tr("OK"), QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(tr("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        whole = buttons.addButton(tr("Whole video"), QDialogButtonBox.ButtonRole.ResetRole)
        whole.clicked.connect(lambda: (self.start.clear(), self.duration.clear(), self.accept()))
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.error)
        lay.addWidget(buttons)

    def _ok(self) -> None:
        try:
            for t in (self.start.text().strip(), self.duration.text().strip()):
                if t:
                    _seconds(t)
        except ValueError:
            self.error.setText(tr("Times are seconds, mm:ss or hh:mm:ss."))
            return
        self.accept()


def support_links() -> list[tuple[str, str]]:
    links = [("GitHub", f"https://github.com/{PUBLIC_REPO}/issues"),
             ("Hugging Face", f"https://huggingface.co/{HF_REPO}/discussions")]
    if len(DISCORD_INVITES) == 1:
        links.append((tr("Discord (unofficial)"), DISCORD_INVITES[0]))
    else:
        links += [(tr("Discord {n} (unofficial)", n=i), url) for i, url in enumerate(DISCORD_INVITES, 1)]
    return links


class SupportDialog(QDialog):

    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Support"))
        self.setMinimumWidth(320)
        layout = QVBoxLayout(self)
        for name, url in support_links():
            link = QLabel(f'<a href="{url}">{name}</a>')
            link.setOpenExternalLinks(True)
            link.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            layout.addWidget(link)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class CheckDialog(QDialog):

    MARKS = {"ok": ("✓", "#3a9a5b"), "info": ("•", None), "warn": ("!", "#d08a1c"), "fail": ("✗", "#d8394f")}

    def __init__(self, parent, args: list[str]) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("System check"))
        self.setMinimumWidth(560)
        self.args = args
        self.grid = QGridLayout()
        self.grid.setColumnStretch(2, 1)
        buttons = QDialogButtonBox()
        self.again = buttons.addButton(tr("Check again"), QDialogButtonBox.ButtonRole.ActionRole)
        self.again.clicked.connect(self.run)
        buttons.addButton(tr("Close"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(self.grid)
        lay.addStretch(1)
        lay.addWidget(buttons)
        self.proc: QProcess | None = None
        self.run()

    def _clear(self) -> None:
        while self.grid.count():
            self.grid.takeAt(0).widget().deleteLater()

    def run(self) -> None:
        self._clear()
        self.grid.addWidget(QLabel(tr("Checking…")), 0, 0, 1, 3)
        self.again.setEnabled(False)
        self.proc = QProcess(self)
        self.proc.finished.connect(self._done)
        self.proc.start(os.environ.get("KUKKIRI_WORKER_PYTHON", sys.executable), self.args)

    def _done(self, code: int, _status) -> None:
        out = bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        err = bytes(self.proc.readAllStandardError()).decode(errors="replace")
        self._clear()
        rows = []
        for line in out.splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        if code != 0 or not rows:
            self.grid.addWidget(QLabel(tr("The check could not run (exit {code}):", code=code)), 0, 0, 1, 3)
            tail = QLabel((err or out).strip()[-600:])
            tail.setWordWrap(True)
            self.grid.addWidget(tail, 1, 0, 1, 3)
        for i, r in enumerate(rows):
            mark, color = self.MARKS.get(r["status"], ("•", None))
            m = QLabel(mark)
            if color:
                m.setStyleSheet(f"color: {color}; font-weight: 700;")
            name = QLabel(tr(r["item"], **r.get("item_args", {})))
            name.setStyleSheet("font-weight: 600;")
            detail = QLabel(tr(r["detail"], **r.get("args", {})))
            detail.setWordWrap(True)
            detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            for c, w in enumerate((m, name, detail)):
                self.grid.addWidget(w, i, c, Qt.AlignmentFlag.AlignTop)
        self.again.setEnabled(True)
        self.proc = None


class Meters:

    def __init__(self, gpu: int = 0) -> None:
        self.gpu = self.amd = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(gpu)
        except Exception:
            self.amd = _amd_card()
        try:
            import psutil

            self.psutil = psutil
            psutil.cpu_percent(None)
        except Exception:
            self.psutil = None

    def text(self) -> str:
        parts = []
        if self.gpu is not None:
            try:
                util = self.nvml.nvmlDeviceGetUtilizationRates(self.gpu).gpu
                mem = self.nvml.nvmlDeviceGetMemoryInfo(self.gpu)
                parts += [f"GPU {util}%", f"VRAM {mem.used / 1e9:.1f}/{mem.total / 1e9:.0f} GB"]
            except Exception:
                pass
        elif self.amd is not None:
            try:
                util, used, total = (int((self.amd / f).read_text()) for f in ("gpu_busy_percent", "mem_info_vram_used",
                                                                              "mem_info_vram_total"))
                parts += [f"GPU {util}%", f"VRAM {used / 1e9:.1f}/{total / 1e9:.0f} GB"]
            except (OSError, ValueError):
                pass
        if self.psutil is not None:
            parts += [f"CPU {self.psutil.cpu_percent(None):.0f}%", f"RAM {self.psutil.virtual_memory().percent:.0f}%"]
        return "   ".join(parts)


def _amd_card(root: Path = Path("/sys/class/drm")) -> Path | None:
    best = None
    for dev in root.glob("card*/device"):
        try:
            if (dev / "vendor").read_text().strip() == "0x1002" and (dev / "gpu_busy_percent").exists():
                size = int((dev / "mem_info_vram_total").read_text())
                if best is None or size > best[0]:
                    best = (size, dev)
        except (OSError, ValueError):
            pass
    return best[1] if best else None


def _output_name(job: Job, model: str) -> str:
    if not (job.start or job.duration):
        return f"{job.src.stem}.kukkiri-{model}.mp4"
    tag = "_".join(t.replace(":", "-") for t in (job.start or "0", job.duration) if t)
    return f"{job.src.stem}.kukkiri-{model}.{tag}.mp4"


CUSTOM = "custom:"
ADD_CUSTOM = "+custom"


def ask_custom_check(folder: Path, model: str, weights: Path) -> dict:
    import subprocess

    cmd = [os.environ.get("KUKKIRI_WORKER_PYTHON", sys.executable), "-m", "kukkiri", "_custom", str(folder), "--model", model,
           "--weights", str(weights)]
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=600, creationflags=flags)
        code, out, err = r.returncode, r.stdout, r.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        code, out, err = -1, "", str(e)
    for line in reversed(out.splitlines()):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            return row
    return {"error": "The check could not run (exit {code}):", "args": {"code": code}, "tail": (err or out).strip()[-600:]}


ALL_GPUS = -1


def _nvidia_gpus() -> list[tuple[int, str, float]]:
    try:
        import pynvml

        pynvml.nvmlInit()
        out = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(h)
            out.append((i, name.decode() if isinstance(name, bytes) else name, pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**30))
        return out
    except Exception:
        return []


def _default_model(vr: bool, gpus: list[tuple[int, str, float]], gpu: int) -> str:
    gb = next((g for i, _, g in gpus if i == gpu), 0.0)
    return default_model(vr, gb, MODELS)


STAGED_LTX_GB = 15
STAGED_LTX_BIG_GB = 20


def find_player() -> list[str] | None:
    import shutil

    if sys.platform == "win32":
        found = []
        try:
            import winreg

            for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                try:
                    with winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\vlc.exe") as k:
                        found.append(winreg.QueryValue(k, None))
                except OSError:
                    pass
        except ImportError:
            pass
        found += [str(Path(os.environ[v]) / "VideoLAN" / "VLC" / "vlc.exe")
                  for v in ("ProgramFiles", "ProgramFiles(x86)") if os.environ.get(v)]
        found.append(shutil.which("vlc"))
        player = next((f for f in found if f and Path(f).is_file()), None)
        return [player] if player else None
    if sys.platform == "darwin":
        return ["open", "-a", "VLC"] if Path("/Applications/VLC.app").exists() else None
    player = shutil.which("vlc")
    return [player] if player else None


def open_with_command(path: Path, platform: str = sys.platform) -> list[str] | None:
    if platform == "win32":
        return None
    if platform == "darwin":
        return ["osascript", "-e", "on run argv", "-e",
                'do shell script "open -a " & quoted form of POSIX path of (choose application as alias)'
                ' & " " & quoted form of item 1 of argv', "-e", "end run", str(path)]
    return ["xdg-open", str(path)]


def show_in_folder_command(path: Path, platform: str = sys.platform) -> list[str] | None:
    if platform == "win32":
        return None
    if platform == "darwin":
        return ["open", "-R", str(path)]
    return ["xdg-open", str(Path(path).parent)]


def _show_in_folder(path: Path) -> None:
    import subprocess

    cmd = show_in_folder_command(path)
    if cmd is not None:
        subprocess.Popen(cmd)
        return
    import ctypes
    from ctypes import wintypes

    shell32 = ctypes.windll.shell32
    shell32.ILCreateFromPathW.argtypes, shell32.ILCreateFromPathW.restype = [wintypes.LPCWSTR], ctypes.c_void_p
    shell32.SHOpenFolderAndSelectItems.argtypes = [ctypes.c_void_p, wintypes.UINT, ctypes.c_void_p, wintypes.DWORD]
    shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long
    shell32.ILFree.argtypes = [ctypes.c_void_p]
    item = shell32.ILCreateFromPathW(str(path))
    if not item:
        os.startfile(str(Path(path).parent))
        return
    try:
        shell32.SHOpenFolderAndSelectItems(item, 0, None, 0)
    finally:
        shell32.ILFree(item)


def _open_with(path: Path, window: int = 0) -> None:
    import subprocess

    cmd = open_with_command(path)
    if cmd is not None:
        subprocess.Popen(cmd)
        return
    import ctypes
    import threading
    from ctypes import wintypes

    class OPENASINFO(ctypes.Structure):
        _fields_ = [("pcszFile", wintypes.LPCWSTR), ("pcszClass", wintypes.LPCWSTR), ("oaifInFlags", ctypes.c_int)]

    shell32, ole32 = ctypes.windll.shell32, ctypes.windll.ole32
    shell32.SHOpenWithDialog.argtypes = [wintypes.HWND, ctypes.POINTER(OPENASINFO)]
    shell32.SHOpenWithDialog.restype = ctypes.c_long
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wintypes.DWORD]

    def dialog() -> None:
        ole32.CoInitializeEx(None, 0x2)
        try:
            shell32.SHOpenWithDialog(window, ctypes.byref(OPENASINFO(str(path), None, 0x04 | 0x20)))
        finally:
            ole32.CoUninitialize()

    threading.Thread(target=dialog, daemon=True).start()


def _remove_partial(output: Path | None) -> None:
    if output:
        try:
            partial_path(output).unlink(missing_ok=True)
        except OSError:
            pass


def _installer_size() -> str:
    from kukkiri import update

    return "3 GB" if update.amd_build() else "3.2 GB"


LTX_MIN_SIZE_HELP = ("Areas smaller than this share of the picture height are restored by kiyo, larger ones by "
                     "kiyo-ltx. Lower it if small areas look smeared or change shape from frame to frame; restoring "
                     "gets slower. 9% suits most videos.")
LTX_STRENGTH_HELP = ("1.0 suits most videos. If restored areas show shapes or details that do not belong "
                     "there, set it to 0.7. Any value other than 1.0 downloads a 1.3 GB file once.")


class SettingsArea(QScrollArea):

    def __init__(self, form: QFormLayout, parent: QWidget) -> None:
        super().__init__(parent)
        fields = QWidget()
        form.setContentsMargins(0, 0, 6, 0)
        fields.setLayout(form)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidget(fields)
        self.setMinimumHeight(120)
        for field in fields.findChildren(QComboBox) + fields.findChildren(QDoubleSpinBox):
            field.installEventFilter(self)

    def sizeHint(self):
        return self.widget().sizeHint()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and isinstance(obj, (QComboBox, QDoubleSpinBox)):
            self.wheelEvent(event)
            return True
        return super().eventFilter(obj, event)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        from kukkiri import __version__

        self.setWindowTitle(f"kukkiri {__version__}")
        if not QApplication.instance().property("kukkiri_theme"):
            apply_theme(QApplication.instance())
            QApplication.instance().setProperty("kukkiri_theme", True)
        self.resize(1040, 640)
        self.setAcceptDrops(True)
        from kukkiri import portable

        ini = portable.settings_file()
        self.settings = QSettings(str(ini), QSettings.Format.IniFormat) if ini else QSettings("kukkiri", "kukkiri")
        set_language(self.settings.value("language", "") or system_language(QLocale.system().name()))
        self.jobs: list[Job] = []
        self.proc: QProcess | None = None
        self.current: int | None = None
        self.cancelled = False
        self._partial = ""
        self._skip_reason = ""
        self._texts: list[tuple] = []
        self._hint = "Add videos or drop them here. Double-click a row to watch it while it is restored, or to open it when done."
        self._status_key = self._hint

        self.language = QComboBox()
        for code, name in LANGUAGES.items():
            self.language.addItem(name, code)
        self.language.setCurrentIndex(self.language.findData(self.settings.value("language", "")
                                                             or system_language(QLocale.system().name())))
        self.language.currentIndexChanged.connect(self._language_changed)
        self.check_btn = QPushButton()
        self.check_btn.setFlat(True)
        self.check_btn.clicked.connect(self._system_check)
        self.support_btn = QPushButton()
        self.support_btn.setFlat(True)
        self.support_btn.clicked.connect(lambda: SupportDialog(self).exec())
        top = QHBoxLayout()
        top.addStretch(1)
        top.addWidget(self.support_btn)
        top.addWidget(self.check_btn)
        top.addWidget(self.language)

        self.model = QComboBox()
        for m in MODELS:
            self.model.addItem(m, m)
        for folder in self._custom_folders():
            self._add_custom_item(folder)
        self.model.addItem(tr("+ Custom…"), ADD_CUSTOM)
        self._t(lambda text: self.model.setItemText(self.model.count() - 1, text), "+ Custom…")
        self.model_remove = QToolButton()
        self.model_remove.setText("✕")
        self._t(self.model_remove.setToolTip, "Remove this custom model from the list (its folder stays as it is)")
        self.model_remove.clicked.connect(self._remove_custom)
        saved = self.settings.value("model", "")
        self.gpus = _nvidia_gpus()
        self.gpu = QComboBox()
        for i, name, gb in self.gpus:
            self.gpu.addItem(f"GPU {i}: {name} ({gb:.0f} GB)", i)
        if len(self.gpus) > 1:
            self.gpu.addItem(tr("All GPUs (each video split across them)"), ALL_GPUS)
            self._t(lambda text: self.gpu.setItemText(self.gpu.count() - 1, text), "All GPUs (each video split across them)")
        self.gpu.setCurrentIndex(max(0, self.gpu.findData(int(self.settings.value("gpu", 0) or 0))))
        self.gpu.currentIndexChanged.connect(self._gpu_changed)
        known = saved != ADD_CUSTOM and self.model.findData(saved) >= 0
        start = saved if known else _default_model(bool(self.settings.value("vr", "")), self.gpus, max(0, self._gpu()))
        self.model.setCurrentIndex(max(0, self.model.findData(start)))
        self._model_index = self.model.currentIndex()
        self.model_remove.setVisible(self._custom() is not None)
        self._migrate_weights_setting()
        self.weights = QLineEdit(str(self._weights_root()))
        self.weights_hint = QLabel()
        self.weights_hint.setStyleSheet("color: palette(placeholder-text);")
        self.model.currentIndexChanged.connect(self._model_changed)
        self.outdir = QLineEdit(self.settings.value("outdir", ""))
        self.sensitivity = QComboBox()
        for key, value in (("Normal", "normal"), ("High (also finds faint or small mosaics)", "high"),
                           ("Low (fewer false detections)", "low")):
            self.sensitivity.addItem(tr(key), value)
            self._t(lambda text, i=self.sensitivity.count() - 1: self.sensitivity.setItemText(i, text), key)
        self.sensitivity.setCurrentIndex(max(0, self.sensitivity.findData(self.settings.value("sensitivity", "normal"))))
        self.sensitivity.currentIndexChanged.connect(
            lambda: self.settings.setValue("sensitivity", self.sensitivity.currentData()))
        self.vr = QComboBox()
        for key, value in (("No (flat video)", ""), ("Side-by-side 180°", "sbs"),
                           ("Side-by-side 180°, fisheye mosaic (blocks bend into fans near the bottom)", "sbs-fisheye")):
            self.vr.addItem(tr(key), value)
            self._t(lambda text, i=self.vr.count() - 1: self.vr.setItemText(i, text), key)
        self.vr.setCurrentIndex(max(0, self.vr.findData(self.settings.value("vr", ""))))
        self.vr.currentIndexChanged.connect(lambda: self.settings.setValue("vr", self.vr.currentData()))
        self.codec = QComboBox()
        for key, value in (("H.264 (plays everywhere)", "h264"), ("HEVC (smaller files, needs a newer player)", "hevc")):
            self.codec.addItem(tr(key), value)
            self._t(lambda text, i=self.codec.count() - 1: self.codec.setItemText(i, text), key)
        self.codec.setCurrentIndex(max(0, self.codec.findData(self.settings.value("codec", "h264"))))
        self.codec.currentIndexChanged.connect(lambda: self.settings.setValue("codec", self.codec.currentData()))
        self.quality = QComboBox()
        for key, value in (("Same as the source", "same"), ("Smaller files (a little softer)", "smaller"),
                           ("Higher (bigger files)", "higher")):
            self.quality.addItem(tr(key), value)
            self._t(lambda text, i=self.quality.count() - 1: self.quality.setItemText(i, text), key)
        self.quality.setCurrentIndex(max(0, self.quality.findData(self.settings.value("quality", "same"))))
        self.quality.currentIndexChanged.connect(lambda: self.settings.setValue("quality", self.quality.currentData()))
        self.ltx_strength = QDoubleSpinBox()
        self.ltx_strength.setRange(0.0, 3.0)
        self.ltx_strength.setSingleStep(0.05)
        self.ltx_strength.setDecimals(2)
        try:
            self.ltx_strength.setValue(float(self.settings.value("ltx_strength", "1.0")))
        except (TypeError, ValueError):
            self.ltx_strength.setValue(1.0)
        self.ltx_strength.valueChanged.connect(lambda v: self.settings.setValue("ltx_strength", f"{v:g}"))
        self.ltx_strength.setEnabled(is_ltx(self._version()))
        self._t(self.ltx_strength.setToolTip, "kiyo-ltx only. 1.0 is the model as published; 0.7 to 1.2 is the recommended range. "
                "Lower values invent less detail but restore less firmly. Any value other "
                "than 1.0 downloads a 1.3 GB file once.")
        self.ltx_min_size = QDoubleSpinBox()
        self.ltx_min_size.setRange(0.0, 100.0)
        self.ltx_min_size.setSingleStep(1.0)
        self.ltx_min_size.setDecimals(0)
        self.ltx_min_size.setSuffix(" %")
        try:
            self.ltx_min_size.setValue(float(self.settings.value("ltx_min_size", f"{LTX_MIN_SIZE_PCT:g}")))
        except (TypeError, ValueError):
            self.ltx_min_size.setValue(LTX_MIN_SIZE_PCT)
        self.ltx_min_size.valueChanged.connect(lambda v: self.settings.setValue("ltx_min_size", f"{v:g}"))
        self.ltx_min_size.setEnabled(is_ltx(self._version()))
        self.max_1080p = QCheckBox()
        self.skip_check = QCheckBox()
        self.keep_fps = QCheckBox()
        self.patch = QCheckBox()
        for box, key in ((self.max_1080p, "max_1080p"), (self.skip_check, "skip_check"), (self.keep_fps, "keep_fps"),
                         (self.patch, "patch")):
            box.setChecked(self.settings.value(key, "false") == "true")
            box.toggled.connect(lambda on, k=key: self.settings.setValue(k, "true" if on else "false"))
        self._t(self.max_1080p.setText, "Limit to 1080p (faster for 4K videos)")
        self._t(self.skip_check.setText, "Restore even if a video looks uncensored")
        self._t(self.keep_fps.setText, "Keep videos over 30 fps at their full frame rate (kiyo-ltx, slower)")
        self._t(self.patch.setText, "Also write a patch file (alpha)")
        from kukkiri.health import ram_bytes

        card_gb = max((gb for _, _, gb in self.gpus), default=0.0)
        pc_gb = (ram_bytes()[1] or 0) / 2**30
        self.gpu_memory, self.ram_limit, self.gpu_time = QComboBox(), QComboBox(), QComboBox()
        for box, key, default, values, unit in ((self.gpu_memory, "gpu_memory", "All (default)",
                                                 [v for v in (8, 12, 16, 24, 32, 48) if v < card_gb - 0.5], "GB"),
                                                (self.ram_limit, "ram_limit", "All (default)",
                                                 [v for v in (16, 24, 32, 48, 64) if v < pc_gb - 0.5], "GB"),
                                                (self.gpu_time, "gpu_time", "100% (default)", [90, 75, 50, 25], "%")):
            box.addItem(tr(default), "")
            self._t(lambda text, b=box: b.setItemText(0, text), default)
            for v in values:
                box.addItem(f"{v} GB" if unit == "GB" else f"{v}%", str(v))
            box.setCurrentIndex(max(0, box.findData(self.settings.value(key, ""))))
            box.currentIndexChanged.connect(lambda _i, b=box, k=key: self.settings.setValue(k, b.currentData()))
        self._t(self.gpu_memory.setToolTip, "The most graphics memory kukkiri aims to use. Lower it to leave room for games or other apps. kiyo-ltx needs at least 8 GB and gets slower with less.")
        self._t(self.ram_limit.setToolTip, "The most system memory kukkiri aims to use. Lower it if your PC slows down while restoring. Below 32 GB, kiyo-ltx gets slower.")
        self._t(self.gpu_time.setToolTip, "How much of the graphics card's time kukkiri takes. At 50%, it pauses as long as it works, so games and other apps stay smooth. Restoring takes longer.")
        strength_info = QLabel()
        strength_info.setPixmap(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation).pixmap(14, 14))
        self._t(strength_info.setToolTip, LTX_STRENGTH_HELP)
        size_info = QLabel()
        size_info.setPixmap(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation).pixmap(14, 14))
        self._t(size_info.setToolTip, LTX_MIN_SIZE_HELP)
        infos = {id(self.ltx_strength): strength_info, id(self.ltx_min_size): size_info}
        self.resource_heading = QLabel()
        self.resource_heading.setStyleSheet("font-weight: bold; margin-top: 6px")
        self._t(self.resource_heading.setText, "Resource use")
        info = QLabel()
        info.setPixmap(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation).pixmap(14, 14))
        info.setStyleSheet("margin-top: 6px")
        resource_row = QWidget()
        row = QHBoxLayout(resource_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.resource_heading)
        row.addWidget(info)
        row.addStretch()
        for widget in (self.resource_heading, info):
            self._t(widget.setToolTip, "Still being tested. If kukkiri runs out of memory, set these back to their defaults.")
        patch_info = QLabel()
        patch_info.setPixmap(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation).pixmap(14, 14))
        patch_row = QWidget()
        row = QHBoxLayout(patch_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(self.patch)
        row.addWidget(patch_info)
        row.addStretch()
        for widget in (self.patch, patch_info):
            self._t(widget.setToolTip, "Also saves a small file with only what the restore changed. With the same original video, `kukkiri apply` rebuilds the restored video from it on any computer, no GPU needed. Alpha: the format may still change.")
        self.profile = QComboBox()
        self.profile.setMinimumContentsLength(12)
        self._fill_profiles()
        self._t(lambda text: self.profile.setItemText(0, text), "(none)")
        self.profile.activated.connect(lambda _i: self._apply_profile(self.profile.currentData()))
        profile_row = QHBoxLayout()
        profile_row.addWidget(self.profile, 1)
        for text, slot in (("Save as...", self._save_profile), ("Delete", self._delete_profile)):
            b = QPushButton()
            self._t(b.setText, text)
            b.clicked.connect(slot)
            profile_row.addWidget(b)
        model_row = QHBoxLayout()
        model_row.addWidget(self.model, 1)
        model_row.addWidget(self.model_remove)
        form = QFormLayout()
        for key, field in (("Settings profile", profile_row), ("Model", model_row), ("Weights folder", self._weights_row()),
                           ("Output folder", self._with_browse(self.outdir, "outdir")),
                           ("Detection sensitivity", self.sensitivity), *([] if MAC else [("VR video", self.vr)]),
                           *([] if MAC else [("kiyo-ltx strength", self.ltx_strength), ("kiyo-ltx minimum area size", self.ltx_min_size)]),
                           ("Video format", self.codec), ("Output quality", self.quality), *([("GPU", self.gpu)] if len(self.gpus) > 1 else []),
                           ("", self.max_1080p),
                           ("", self.skip_check),
                           ("", self.keep_fps),
                           ("", patch_row),
                           ("", resource_row),
                           *([] if MAC else [("GPU memory", self.gpu_memory)]), ("RAM", self.ram_limit),
                           *([] if MAC else [("GPU time", self.gpu_time)])):
            label = QLabel()
            if key:
                self._t(label.setText, key)
            if id(field) in infos:
                named = QWidget()
                row = QHBoxLayout(named)
                row.setContentsMargins(0, 0, 0, 0)
                row.setSpacing(4)
                row.addWidget(label)
                row.addWidget(infos[id(field)])
                row.addStretch()
                label = named
            form.addRow(label, field)

        self.table = QTableWidget(0, len(COLS))
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(_TRIM, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(_TRIM, 34)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self._open_output)

        self.add_btn = QPushButton()
        self.add_btn.clicked.connect(self._pick_files)
        self.folder_btn = QPushButton()
        self.folder_btn.clicked.connect(self._pick_folder)
        self.remove_btn = QToolButton()
        self.remove_btn.setObjectName("remove")
        self.remove_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.remove_btn.clicked.connect(self._remove_selected)
        remove_menu = QMenu(self.remove_btn)
        remove_finished = remove_menu.addAction("")
        self._t(remove_finished.setText, "Remove finished videos")
        remove_finished.triggered.connect(self._remove_finished)
        self.remove_btn.setMenu(remove_menu)
        self.up_btn, self.down_btn = QToolButton(), QToolButton()
        self.up_btn.setText("▲")
        self.down_btn.setText("▼")
        self.up_btn.clicked.connect(lambda: self._move_selected(-1))
        self.down_btn.clicked.connect(lambda: self._move_selected(1))
        self.advanced_btn = QPushButton()
        self.advanced_btn.setFlat(True)
        self.advanced_btn.setCheckable(True)
        settings_area = SettingsArea(form, self)
        settings_area.hide()
        self.advanced_btn.toggled.connect(settings_area.setVisible)
        self.advanced_btn.setChecked(bool(self.outdir.text()))
        self.previews = QCheckBox()
        self.previews.setChecked(self.settings.value("previews", "false") == "true")
        self.previews.toggled.connect(lambda on: self.settings.setValue("previews", "true" if on else "false"))
        self.when_done = QToolButton()
        self.when_done.setObjectName("whenDone")
        self.when_done.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.when_done)
        group = QActionGroup(menu)
        self._when_actions = {}
        for key, value in WHEN_DONE:
            act = menu.addAction(tr(key))
            act.setCheckable(True)
            act.setChecked(not value)
            group.addAction(act)
            act.triggered.connect(lambda _on, v=value: self._set_when(v))
            self._t(act.setText, key)
            self._when_actions[value] = act
        self.when_done.setMenu(menu)
        self._when = ""
        self._t(lambda _text: self._set_when(self._when), "Shut down")
        self.run_btn = QPushButton()
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self._start_queue)
        self.cancel_btn = QPushButton()
        self.cancel_btn.clicked.connect(self._cancel)
        self.cancel_btn.setEnabled(False)
        self.pause_btn = QPushButton()
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._pause)
        self.pause_btn.setEnabled(False)
        self.watch_btn = QToolButton()
        self.watch_btn.setObjectName("watch")
        self.watch_btn.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.watch_btn.clicked.connect(lambda: self._watch(self.current))
        self.watch_btn.setEnabled(False)
        menu = QMenu(self.watch_btn)
        for key, how in (("Open with…", "open"), ("Show in folder", "folder")):
            act = menu.addAction(tr(key))
            act.triggered.connect(lambda _on, h=how: self._watch(self.current, h))
            self._t(act.setText, key)
        open_with = menu.actions()[0]
        open_with.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation))
        self._t(open_with.setToolTip, "VLC keeps playing as the restore goes on. Other players may stop at the end of what's written so far and need reopening.")
        menu.setToolTipsVisible(True)
        self.watch_btn.setMenu(menu)
        buttons = QHBoxLayout()
        for b in (self.add_btn, self.folder_btn, self.remove_btn, self.up_btn, self.down_btn, self.advanced_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)
        for b in (self.previews, self.when_done, self.watch_btn, self.run_btn, self.pause_btn, self.cancel_btn):
            buttons.addWidget(b)
        self._watch_index = None
        self._watched: set = set()
        self._leftovers: list[Path] = []
        self._part_kept = False
        self._watch_timer = QTimer(self)
        self._watch_timer.timeout.connect(self._update_watch)
        self._watch_timer.start(1000)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setFixedHeight(130)
        self._full_log: list[str] = []
        self._log_stage, self._log_tick = None, 0.0
        log_label = QLabel()
        self.save_log_btn = QPushButton()
        self.save_log_btn.setFlat(True)
        self.save_log_btn.clicked.connect(self._save_log)
        log_row = QHBoxLayout()
        log_row.addWidget(log_label)
        log_row.addStretch(1)
        log_row.addWidget(self.save_log_btn)

        for setter, key in ((self.check_btn.setText, "System check"), (self.add_btn.setText, "Add videos"),
                            (self.folder_btn.setText, "Add folder"), (self.remove_btn.setText, "Remove"),
                            (self.up_btn.setToolTip, "Move up"), (self.down_btn.setToolTip, "Move down"),
                            (self.advanced_btn.setText, "Advanced"),
                            (self.previews.setText, "Before/after previews"),
                            (self.run_btn.setText, "Start"), (self.cancel_btn.setText, "Stop"),
                            (lambda t: self.pause_btn.setText(tr("Resume") if self.pause_btn.isChecked() else t), "Pause"),
                            (self.pause_btn.setToolTip, "Pause the restore to use the PC for something else. Resume carries on where it stopped."),
                            (self.watch_btn.setText, "Watch"),
                            (self.watch_btn.setToolTip, "Play the video being restored while it is restored"),
                            (log_label.setText, "Log"), (self.outdir.setPlaceholderText, "next to each input"),
                            (self.save_log_btn.setText, "Save log"),
                            (self.support_btn.setText, "Support"),
                            (self.previews.setToolTip, "Also write up to 3 short side-by-side clips (with a kukkiri "
                             "watermark) of the most restored moments, next to each restored video")):
            self._t(setter, key)

        root = QVBoxLayout()
        root.addLayout(top)
        root.addWidget(settings_area)
        root.addWidget(self.table, 1)
        root.addLayout(buttons)
        root.addLayout(log_row)
        root.addWidget(self.log)
        w = QWidget()
        w.setLayout(root)
        self.setCentralWidget(w)

        self.meters = Meters(max(0, self._gpu()))
        self.limits_label = QLabel()
        self.limits_label.setStyleSheet("font-weight: bold")
        self.statusBar().addPermanentWidget(self.limits_label)
        for box in (self.gpu_memory, self.ram_limit, self.gpu_time):
            box.currentIndexChanged.connect(lambda _i: self._update_limits_label())
        self.meter_label = QLabel()
        self.statusBar().addPermanentWidget(self.meter_label)
        self._timer = QTimer(self)
        self._timer.timeout.connect(lambda: self.meter_label.setText(self.meters.text()))
        self._timer.start(2000)
        self._retranslate()
        QTimer.singleShot(2000, self._check_update)


    def _check_update(self) -> None:
        from PySide6.QtNetwork import QNetworkAccessManager, QNetworkRequest

        from kukkiri import __version__, update

        self._installed = __version__
        if (app := update.install_dir()) is not None:
            update.finish(app, __version__)
            bad = update.failed(app)
            update.note(f"kukkiri {__version__} started" + (f"; rolled back earlier: {', '.join(sorted(bad))}" if bad else ""))
            if (left := update.waiting(app, __version__)) is not None:
                update.note(f"update {left} is still waiting: it was not applied at this start")
                QTimer.singleShot(0, lambda: self._finish_waiting(left, app))
        self._net = QNetworkAccessManager(self)
        self._minimum = None
        areq = QNetworkRequest(QUrl(update.announce_url()))
        areq.setTransferTimeout(5000)
        areply = self._net.get(areq)
        areply.finished.connect(lambda: self._announce_reply(areply))

    def _start_update_check(self) -> None:
        from PySide6.QtNetwork import QNetworkRequest

        from kukkiri import update

        if update.test_build():
            update.note("test build: no update check")
            return
        req = QNetworkRequest(QUrl(update.latest_url()))
        req.setRawHeader(b"Accept", b"application/vnd.github+json")
        req.setTransferTimeout(5000)
        reply = self._net.get(req)
        reply.finished.connect(lambda: self._update_reply(reply))

    def _finish_waiting(self, version: str, app) -> None:
        from kukkiri import update

        if self.proc is not None:
            return
        if os.environ.pop("KUKKIRI_RESTARTED_FOR_UPDATE", None):
            self._status(tr("kukkiri {version} is still waiting to be installed: see kukkiri-update.log in the log folder.",
                            version=version))
            return
        box = QMessageBox(self)
        box.setWindowTitle("kukkiri")
        box.setText(tr("kukkiri {version} is downloaded but not installed yet. Restart kukkiri to finish the update?",
                       version=version))
        go = box.addButton(tr("Restart now"), QMessageBox.ButtonRole.AcceptRole)
        box.addButton(tr("Later"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is not go:
            update.note("restart to finish: later")
            return
        os.environ["KUKKIRI_RESTARTED_FOR_UPDATE"] = "1"
        ok = QProcess.startDetached(str(app / "pythonw.exe"), [str(app / "kukkiri-gui.pyw")], str(app))
        update.note("restart to finish: restarting through the launcher" + ("" if (ok[0] if isinstance(ok, tuple) else ok)
                                                                           else ": Windows did not start it"))
        if ok[0] if isinstance(ok, tuple) else ok:
            QApplication.quit()

    def _update_reply(self, reply) -> None:
        from kukkiri import update

        reply.deleteLater()
        try:
            rel = update.parse(json.loads(bytes(reply.readAll()).decode()), amd=update.amd_build())
        except (ValueError, TypeError, AttributeError):
            return
        app = update.install_dir()
        from datetime import date

        if rel is None or not update.newer(rel.version, self._installed):
            return
        put_off = self.settings.value("update_skip", "") == rel.version or (
            self.settings.value("update_later", "") == f"{rel.version} {date.today().isoformat()}")
        if put_off and not self._minimum:
            return
        if app is not None and rel.version in update.failed(app):
            return
        self._offer_update(rel, app)

    def _announce_reply(self, reply) -> None:
        from datetime import date

        from kukkiri import update
        from kukkiri.i18n import language

        reply.deleteLater()
        try:
            raw = bytes(reply.readAll())
            if len(raw) > 64_000:
                raise ValueError("announcements.json too large")
            data = json.loads(raw.decode())
            seen = set(filter(None, str(self.settings.value("announcements_seen", "")).split(",")))
            if reply.error() == reply.NetworkError.NoError and isinstance(data.get("messages"), list):
                ids = {str(m.get("id")) for m in data["messages"] if isinstance(m, dict)}
                self.settings.setValue("announcements_seen", ",".join(sorted(seen & ids)))
            msgs, self._minimum = update.announcements(data, self._installed, language(), date.today().isoformat(), seen)
        except (ValueError, TypeError, AttributeError):
            msgs = []
        try:
            self._show_announcements(msgs)
        finally:
            self._start_update_check()

    def _show_announcements(self, msgs) -> None:
        from kukkiri import update

        seen = set(filter(None, str(self.settings.value("announcements_seen", "")).split(",")))
        for m in msgs:
            update.note(f"announcement {m.id} shown")
            box = QMessageBox(self)
            box.setWindowTitle("kukkiri")
            box.setTextFormat(Qt.TextFormat.PlainText)
            box.setText(m.text)
            more = box.addButton(tr("Read more"), QMessageBox.ButtonRole.ActionRole) if m.link else None
            box.addButton(QMessageBox.StandardButton.Ok)
            box.exec()
            if more is not None and box.clickedButton() is more:
                QDesktopServices.openUrl(QUrl(m.link))
            seen.add(m.id)
            self.settings.setValue("announcements_seen", ",".join(sorted(seen)))
        if self._minimum:
            update.note(f"this version is below the minimum {self._minimum}: the update is offered without Skip")

    def _offer_update(self, rel, app) -> None:
        from PySide6.QtWidgets import QTextBrowser

        from kukkiri import update

        how = update.kind(rel, app)
        update.note(f"offered {rel.version} ({how} update)")
        dlg = QDialog(self)
        dlg.setWindowTitle("kukkiri")
        dlg.resize(640, 480)
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(tr("kukkiri {latest} is available (this is {installed}).", latest=rel.version,
                                installed=self._installed)))
        notes = QTextBrowser()
        notes.setOpenExternalLinks(True)
        notes.setMarkdown(update.changes(rel.notes))
        lay.addWidget(notes)
        if (url := update.releases_url()) is not None:
            from PySide6.QtNetwork import QNetworkReply, QNetworkRequest

            req = QNetworkRequest(QUrl(url))
            req.setRawHeader(b"Accept", b"application/vnd.github+json")
            req.setTransferTimeout(5000)
            more = self._net.get(req)

            def all_notes():
                more.deleteLater()
                try:
                    if more.error() == QNetworkReply.NetworkError.NoError and (
                            text := update.notes_since(json.loads(bytes(more.readAll()).decode()), self._installed, rel.version)):
                        notes.setMarkdown(text)
                except (ValueError, RuntimeError):
                    pass

            more.finished.connect(all_notes)
        if how == "manual":
            lay.addWidget(QLabel(tr("To update: {command}", command="pip install -U kukkiri  /  docker pull "
                                                                   "ghcr.io/treehog2/kukkiri:latest")))
        elif how == "full":
            lay.addWidget(QLabel(tr("This update replaces Python and PyTorch too: the full installer, a {size} download.", size=_installer_size())))
        else:
            link = QLabel(f'<a href="{rel.setup_url}">{tr("Or reinstall with the full installer ({size})", size=_installer_size())}</a>')
            link.setOpenExternalLinks(True)
            lay.addWidget(link)
        buttons = QDialogButtonBox()
        label = {"manual": tr("Open release page"), "code": tr("Quick update")}.get(how, tr("Update"))
        go = buttons.addButton(label, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(tr("Later"), QDialogButtonBox.ButtonRole.RejectRole)
        skip = buttons.addButton(tr("Skip this version"), QDialogButtonBox.ButtonRole.DestructiveRole)
        if getattr(self, "_minimum", None):
            skip.setVisible(False)
            lay.insertWidget(0, QLabel(tr("Please update: this version has a problem that the update fixes.")))
        if how != "manual" and self.proc is not None:
            go.setEnabled(False)
            go.setToolTip(tr("Available when the current restore has ended"))
        lay.addWidget(buttons)
        clicked = []
        buttons.clicked.connect(lambda b: (clicked.append(b), dlg.accept()))
        dlg.exec()
        update.note("chosen: " + (clicked[0].text() if clicked else "closed"))
        if not clicked or clicked[0] not in (go, skip) or how == "manual":
            from datetime import date

            self.settings.setValue("update_later", f"{rel.version} {date.today().isoformat()}")
            if clicked and clicked[0] is go:
                QDesktopServices.openUrl(QUrl(rel.page))
            return
        if clicked[0] is skip:
            self.settings.setValue("update_skip", rel.version)
        elif clicked[0] is go and self.proc is None:
            self._download_update(rel, app, how)

    def _download_update(self, rel, app, how: str) -> None:
        import tempfile

        from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
        from PySide6.QtWidgets import QProgressDialog

        folder = Path(tempfile.gettempdir()) / "kukkiri-update"
        folder.mkdir(exist_ok=True)
        if how == "full" and rel.setup_sha256 is None:
            return self._update_failed(rel, app, tr("the release does not list the installer's checksum"))
        dest = folder / ("kukkiri.whl" if how == "code" else f"kukkiri-setup-{rel.version}.exe")
        for old in folder.iterdir():
            if old != dest:
                old.unlink(missing_ok=True) if old.is_file() else None
        try:
            out = open(dest, "wb")
        except OSError as e:
            return self._update_failed(rel, app, str(e))
        self.run_btn.setEnabled(False)
        net = self._net if getattr(self, "_net", None) else QNetworkAccessManager(self)
        write_err: list = []

        def save():
            if write_err:
                return
            try:
                out.write(bytes(reply.readAll()))
            except OSError as e:
                write_err.append(e)
                reply.abort()

        from kukkiri import update

        update.note(f"downloading {rel.wheel_url if how == 'code' else rel.setup_url}")
        reply = net.get(QNetworkRequest(QUrl(rel.wheel_url if how == "code" else rel.setup_url)))
        bar = QProgressDialog(tr("Downloading the update"), tr("Cancel"), 0, 1000, self)
        bar.setWindowTitle("kukkiri")
        bar.setWindowModality(Qt.WindowModality.WindowModal)
        bar.setMinimumDuration(0)
        reply.readyRead.connect(save)
        reply.downloadProgress.connect(lambda got, total: bar.setValue(int(1000 * got / total)) if total > 0 else None)
        bar.canceled.connect(reply.abort)

        def done():
            save()
            try:
                out.close()
            except OSError as e:
                write_err.append(e)
            bar.close()
            reply.deleteLater()
            err = reply.error()
            if write_err or err != QNetworkReply.NetworkError.NoError:
                dest.unlink(missing_ok=True)
                self.run_btn.setEnabled(True)
                if write_err:
                    self._update_failed(rel, app, str(write_err[0]))
                elif err != QNetworkReply.NetworkError.OperationCanceledError:
                    self._update_failed(rel, app, reply.errorString())
                else:
                    update.note("download cancelled")
                return
            self._check_and_hand_over(rel, app, how, dest)

        reply.finished.connect(done)

    def _check_and_hand_over(self, rel, app, how: str, dest: Path) -> None:
        import threading

        from kukkiri import update

        self._status("Checking the update.")
        result: list = []

        def work():
            try:
                if how == "code":
                    update.stage(dest, rel, app)
                    dest.unlink(missing_ok=True)
                else:
                    want = self._fetch_text(rel.setup_sha256).split()[0].lower()
                    if update.sha256(dest) != want:
                        raise update.UpdateError(tr("the download does not match the release (checksum)"))
                result.append(None)
            except Exception as e:
                result.append(e)

        threading.Thread(target=work, daemon=True).start()
        timer = QTimer(self)

        def poll():
            if not result:
                return
            timer.stop()
            self.run_btn.setEnabled(True)
            if result[0] is not None:
                return self._update_failed(rel, app, str(result[0]))
            if self.proc is not None:
                return self._status("The update is ready: it is applied the next time kukkiri starts.")
            if how == "code":
                ok = QProcess.startDetached(str(app / "pythonw.exe"), [str(app / "kukkiri-gui.pyw")], str(app))
            else:
                from kukkiri import portable

                ok = QProcess.startDetached(str(dest), [f"/DIR={app}"] if portable.settings_file() else [], str(dest.parent))
            update.note(("staged; restarting through the launcher" if how == "code" else "checksum OK; starting the installer")
                        + ("" if (ok[0] if isinstance(ok, tuple) else ok) else ": Windows did not start it"))
            if not (ok[0] if isinstance(ok, tuple) else ok):
                if how == "code":
                    return self._status("The update is ready: it is applied the next time kukkiri starts.")
                return self._update_failed(rel, app, tr("Windows did not start the installer"))
            QApplication.quit()

        timer.timeout.connect(poll)
        timer.start(200)

    def _fetch_text(self, url: str) -> str:
        import urllib.request

        with urllib.request.urlopen(url, timeout=20) as r:
            return r.read().decode()

    def _update_failed(self, rel, app, why: str) -> None:
        from kukkiri import update

        update.note(f"update to {rel.version} failed: {why}")
        box = QMessageBox(self)
        box.setWindowTitle("kukkiri")
        box.setText(tr("The update failed: {why}", why=why))
        full = box.addButton(tr("Download the full installer"), QMessageBox.ButtonRole.AcceptRole) if app else None
        page = box.addButton(tr("Open release page"), QMessageBox.ButtonRole.ActionRole)
        box.addButton(tr("Close"), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if full is not None and box.clickedButton() is full:
            QDesktopServices.openUrl(QUrl(rel.setup_url))
        elif box.clickedButton() is page:
            QDesktopServices.openUrl(QUrl(rel.page))


    def _t(self, setter, key: str) -> None:
        self._texts.append((setter, key))
        setter(tr(key))

    def _language_changed(self) -> None:
        code = self.language.currentData()
        self.settings.setValue("language", code)
        set_language(code)
        self._retranslate()

    def _update_limits_label(self) -> None:
        boxes = [("RAM", self.ram_limit, "GB")] if MAC else [("GPU memory", self.gpu_memory, "GB"),
                                                             ("RAM", self.ram_limit, "GB"), ("GPU time", self.gpu_time, "%")]
        on = [f"{tr(name)} {box.currentData()}{' GB' if unit == 'GB' else '%'}" for name, box, unit in boxes
              if box.currentData()]
        self.limits_label.setText(tr("Limits on") + ": " + ", ".join(on) if on else "")
        self.limits_label.setToolTip(tr("Set under Advanced, Resource use") if on else "")
        self.limits_label.setVisible(bool(on))

    def _retranslate(self) -> None:
        self._update_limits_label()
        for setter, key in self._texts:
            setter(tr(key))
        self.table.setHorizontalHeaderLabels([tr(c) if c else "" for c in COLS])
        for i, m in enumerate(MODELS):
            if is_ltx(version_of(m)):
                self.model.setItemText(i, f"{m} ({tr('best quality, needs an 8 GB GPU')})")
        for i in range(len(MODELS), self.model.count() - 1):
            self.model.setItemText(i, self._custom_text(self.model.itemData(i)[len(CUSTOM):]))
        for row, job in enumerate(self.jobs):
            self.table.item(row, _SECTION).setText(_section_text(job))
            self.table.item(row, _STATUS).setText(tr(job.status, **(job.status_args or {})))
            self.table.cellWidget(row, _TRIM).setToolTip(tr("Restore only part of this video"))
        self.statusBar().showMessage(tr(self._status_key))

    def _status(self, key: str) -> None:
        self._status_key = key
        self.statusBar().showMessage(tr(key))

    def _log_full(self, line: str) -> None:
        if _LOG_NOISE_RE.search(line):
            return
        from datetime import datetime

        if line == getattr(self, "_full_last", None):
            if _PROGRESS_RE.match(line):
                return
            self._full_rep = getattr(self, "_full_rep", 1) + 1
            return
        if getattr(self, "_full_rep", 1) > 1:
            self._full_log.append(f"         x {self._full_rep}")
        self._full_last, self._full_rep = line, 1
        self._full_log.append(f"{datetime.now():%H:%M:%S} {line}")
        del self._full_log[:-20000]

    def _save_log(self) -> None:
        import platform
        from datetime import datetime

        from kukkiri import __version__

        default = str(Path.home() / f"kukkiri-log-{datetime.now():%Y%m%d-%H%M%S}.txt")
        path, _ = QFileDialog.getSaveFileName(self, tr("Save log"), default, "Text (*.txt)")
        if not path:
            return
        head = [f"kukkiri {__version__}, model {self._model()}, {platform.platform()}, "
                f"Python {platform.python_version()}", ""]
        pending = [f"         x {self._full_rep}"] if getattr(self, "_full_rep", 1) > 1 else []
        Path(path).write_text(self._scrub("\n".join(head + self._full_log + pending)) + "\n", encoding="utf-8")
        self.statusBar().showMessage(tr("Log saved to {path}", path=path), 8000)

    def _scrub(self, text: str) -> str:
        folders = list(dict.fromkeys(str(p.parent) for job in self.jobs for p in (job.src, job.output) if p is not None))
        names = list(dict.fromkeys(job.src.stem for job in self.jobs if len(job.src.stem) > 3))
        for n, f in sorted(enumerate(folders, 1), key=lambda x: -len(x[1])):
            if len(f) > 3:
                text = text.replace(f, f"<folder {n}>").replace(f.replace("\\", "/"), f"<folder {n}>")
        for n, name in sorted(enumerate(names, 1), key=lambda x: -len(x[1])):
            text = text.replace(name, f"<video {n}>")
        home = str(Path.home())
        return text.replace(home, "~").replace(home.replace("\\", "/"), "~")

    def _system_check(self) -> None:
        CheckDialog(self, ["-m", "kukkiri", "check", "--weights", str(self._weights_dir()),
                           "--model", self._model(),
                           *(["--gpu", "0"] if self._gpu() == ALL_GPUS else self._gpu_args())]).exec()

    def _gpu(self) -> int:
        return self.gpu.currentData() if self.gpu.count() else 0

    def _gpu_args(self) -> list[str]:
        if len(self.gpus) < 2:
            return []
        return ["--gpus", "all"] if self._gpu() == ALL_GPUS else ["--gpu", str(self._gpu())]

    def _gpu_changed(self) -> None:
        self.settings.setValue("gpu", self._gpu())
        if hasattr(self, "meters"):
            self.meters = Meters(max(0, self._gpu()))


    def _version(self) -> str:
        return version_of(self._model())

    def _custom(self) -> str | None:
        data = self.model.currentData() or ""
        return data[len(CUSTOM):] if data.startswith(CUSTOM) else None

    def _model(self) -> str:
        folder = self._custom()
        if folder is None:
            return self.model.currentData()
        try:
            lora = custom.find(folder).lora is not None
        except custom.Unfit:
            lora = False
        if lora:
            return custom.lora_model()
        return _default_model(bool(self.settings.value("vr", "")), self.gpus, max(0, self._gpu()))

    def _custom_folders(self) -> list[str]:
        try:
            data = json.loads(self.settings.value("custom_models", "") or "[]")
        except (TypeError, ValueError):
            return []
        return [f for f in data if isinstance(f, str)] if isinstance(data, list) else []

    def _custom_text(self, folder: str) -> str:
        return f"{Path(folder).name} ({tr('custom')})"

    def _add_custom_item(self, folder: str) -> None:
        at = self.model.findData(ADD_CUSTOM)
        self.model.insertItem(at if at >= 0 else self.model.count(), self._custom_text(folder), CUSTOM + folder)

    def _add_custom(self) -> None:
        self.model.blockSignals(True)
        self.model.setCurrentIndex(self._model_index)
        self.model.blockSignals(False)
        d = QFileDialog.getExistingDirectory(self, tr("Choose folder"), str(Path.home()))
        why = self._custom_problem(Path(d)) if d else ""
        if d and not why:
            folder = str(Path(d).resolve())
            if self.model.findData(CUSTOM + folder) < 0:
                self.settings.setValue("custom_models", json.dumps([*self._custom_folders(), folder], ensure_ascii=False))
                self.model.blockSignals(True)
                self._add_custom_item(folder)
                self.model.blockSignals(False)
            self._model_index = self.model.findData(CUSTOM + folder)
        elif why:
            import html

            QMessageBox.warning(self, "kukkiri", f"<p>{html.escape(why)}</p>")
        self.model.blockSignals(True)
        self.model.setCurrentIndex(self._model_index)
        self.model.blockSignals(False)
        self._model_changed()

    def _custom_problem(self, folder: Path) -> str:
        try:
            found = custom.find(folder)
        except custom.Unfit as e:
            return tr(e.key, **e.fields)
        model = custom.lora_model() if found.lora else _default_model(bool(self.settings.value("vr", "")), self.gpus, max(0, self._gpu()))
        if model not in MODELS:
            return tr("A LoRA needs kiyo-ltx, which does not run on this computer")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            row = ask_custom_check(found.folder, model, self._weights_dir(version_of(model)))
        finally:
            QApplication.restoreOverrideCursor()
        if not row.get("error"):
            return ""
        return tr(row["error"], **row.get("args", {})) + (f"\n{row['tail']}" if row.get("tail") else "")

    def _remove_custom(self) -> None:
        folder = self._custom()
        if folder is None:
            return
        self.settings.setValue("custom_models", json.dumps([f for f in self._custom_folders() if f != folder], ensure_ascii=False))
        self.model.blockSignals(True)
        self.model.removeItem(self.model.currentIndex())
        self.model.setCurrentIndex(max(0, self.model.findData(_default_model(bool(self.settings.value("vr", "")), self.gpus, max(0, self._gpu())))))
        self.model.blockSignals(False)
        self._model_changed()

    def _model_changed(self) -> None:
        if self.model.currentData() == ADD_CUSTOM:
            self._add_custom()
            return
        self._model_index = self.model.currentIndex()
        self.model_remove.setVisible(self._custom() is not None)
        self.settings.setValue("model", self.model.currentData())
        self.ltx_strength.setEnabled(is_ltx(self._version()))
        self.ltx_min_size.setEnabled(is_ltx(self._version()))
        self._show_weights()

    MODEL_FILE_SUFFIXES = (".safetensors", ".pth", ".onnx", ".part")


    def _has_model_files(self, folder: Path) -> bool:
        try:
            return folder.is_dir() and any(f.suffix in self.MODEL_FILE_SUFFIXES for f in folder.iterdir())
        except OSError:
            return False

    def _choose_weights(self, folder: Path, old: bool = False) -> None:
        if not old and folder.name in {version_of(m) for m in ALL_MODELS}:
            self.settings.setValue("weights_root", str(folder.parent))
            self.settings.remove("weights_single")
        elif old or self._has_model_files(folder):
            self.settings.setValue("weights_single", str(folder))
            self.settings.remove("weights_root")
        else:
            self.settings.setValue("weights_root", str(folder))
            self.settings.remove("weights_single")

    def _migrate_weights_setting(self) -> None:
        old = self.settings.value("weights", "")
        if old:
            self._choose_weights(Path(old), old=True)
            self.settings.remove("weights")

    def _weights_dir(self, version: str | None = None) -> Path:
        version = version or self._version()
        single = self.settings.value("weights_single", "")
        if single:
            return Path(single)
        root = self.settings.value("weights_root", "")
        return Path(root) / version if root else default_dir(version)

    def _weights_edited(self) -> None:
        text = self.weights.text().strip()
        if text and Path(text) == self._weights_root():
            self._show_weights()
            return
        if not text or Path(text) in (default_dir(self._version()), self._auto_root()):
            self.settings.remove("weights_root")
            self.settings.remove("weights_single")
        else:
            self._choose_weights(Path(text))
        self._show_weights()

    def _weights_root(self) -> Path:
        root = self.settings.value("weights_single", "") or self.settings.value("weights_root", "")
        return Path(root) if root else self._auto_root()

    def _auto_root(self) -> Path:
        if os.environ.get("KUKKIRI_WEIGHTS"):
            return Path(os.environ["KUKKIRI_WEIGHTS"])
        return default_dir(self._version()).parent

    def _show_weights(self) -> None:
        self.weights.setText(str(self._weights_root()))
        self.weights_hint.setText(f"{self._model()}: {self._weights_dir()}")

    def _weights_row(self) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(2)
        col.addLayout(self._with_browse(self.weights, "weights"))
        col.addWidget(self.weights_hint)
        self._show_weights()
        return col

    def _set_when(self, value: str) -> None:
        self._when = value
        self._when_actions[value].setChecked(True)
        t = THEMES["dark" if QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark else "light"]
        self.when_done.setIcon(_power_icon(QColor(t["accent" if value else "muted"]), moon=value == "sleep"))
        self.when_done.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.when_done.setToolTip(tr(WHEN_DONE_TIP) + "\n" + tr("Now: {action}", action=tr(dict((v, k) for k, v in WHEN_DONE)[value])))
        self.when_done.setProperty("armed", "true" if value else "false")
        self.when_done.style().unpolish(self.when_done)
        self.when_done.style().polish(self.when_done)

    def _when_done(self, action: str) -> None:
        self._set_when("")
        text = "Sleeping in {s} s. Cancel to keep the PC on." if action == "sleep" else "Shutting down in {s} s. Cancel to keep the PC on."
        box = QMessageBox(self)
        box.setWindowTitle("kukkiri")
        box.setText(tr(text, s=WHEN_DONE_WAIT_S))
        box.setStandardButtons(QMessageBox.StandardButton.Cancel)
        left = [WHEN_DONE_WAIT_S]
        timer = QTimer(box)

        def tick():
            left[0] -= 1
            box.setText(tr(text, s=left[0]))
            if left[0] <= 0:
                timer.stop()
                box.done(QMessageBox.StandardButton.Ok)

        timer.timeout.connect(tick)
        timer.start(1000)
        def tell(line: str) -> None:
            self.log.appendPlainText(line)
            self._log_full(line)

        tell(f"(when done: {action}, {WHEN_DONE_WAIT_S} s to cancel)")
        if box.exec() != QMessageBox.StandardButton.Ok:
            tell(tr("Queue finished: stayed on (cancelled)."))
            return
        tell(tr("Queue finished: going to sleep.") if action == "sleep" else tr("Queue finished: shutting down."))
        try:
            _power(action)
        except (OSError, AttributeError) as e:
            tell(tr("Could not do it: {error}", error=e))


    def _profile_widgets(self) -> dict:
        def combo(box):
            return box.currentData, lambda v: box.setCurrentIndex(box.findData(v)) if box.findData(v) >= 0 else None

        def spin(box):
            return box.value, lambda v: box.setValue(float(v))

        def check(box):
            return box.isChecked, lambda v: box.setChecked(bool(v))

        return {"model": combo(self.model), "sensitivity": combo(self.sensitivity), "vr": combo(self.vr),
                "ltx_strength": spin(self.ltx_strength), "ltx_min_size": spin(self.ltx_min_size),
                "codec": combo(self.codec), "quality": combo(self.quality), "max_1080p": check(self.max_1080p),
                "skip_check": check(self.skip_check), "keep_fps": check(self.keep_fps),
                "patch": check(self.patch)}

    def _profiles(self) -> dict:
        try:
            data = json.loads(self.settings.value("profiles", "") or "{}")
        except (TypeError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _fill_profiles(self, select: str = "") -> None:
        self.profile.blockSignals(True)
        self.profile.clear()
        self.profile.addItem(tr("(none)"), "")
        for name in sorted(self._profiles(), key=str.lower):
            self.profile.addItem(name, name)
        self.profile.setCurrentIndex(max(0, self.profile.findData(select)))
        self.profile.blockSignals(False)

    def _apply_profile(self, name: str) -> None:
        values = self._profiles().get(name) if name else None
        if not isinstance(values, dict):
            return
        widgets = self._profile_widgets()
        for key in PROFILE_KEYS:
            if key in values:
                try:
                    widgets[key][1](values[key])
                except (TypeError, ValueError):
                    pass

    def _save_profile(self) -> None:
        name, ok = QInputDialog.getText(self, tr("Save settings profile"), tr("Profile name:"),
                                        text=self.profile.currentData() or "")
        name = name.strip()
        if not ok or not name:
            return
        profiles = self._profiles()
        if name in profiles and QMessageBox.question(self, tr("Save settings profile"),
                                                     tr("Replace the profile {name}?", name=name)) != QMessageBox.StandardButton.Yes:
            return
        profiles[name] = {key: get() for key, (get, _) in self._profile_widgets().items()}
        self.settings.setValue("profiles", json.dumps(profiles, ensure_ascii=False))
        self._fill_profiles(name)

    def _delete_profile(self) -> None:
        name = self.profile.currentData()
        if not name:
            return
        if QMessageBox.question(self, tr("Delete"), tr("Delete the profile {name}?", name=name)) != QMessageBox.StandardButton.Yes:
            return
        profiles = self._profiles()
        profiles.pop(name, None)
        self.settings.setValue("profiles", json.dumps(profiles, ensure_ascii=False))
        self._fill_profiles()

    def _with_browse(self, edit: QLineEdit, key: str) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(edit)
        b = QPushButton()
        self._t(b.setText, "Browse")

        def browse():
            d = QFileDialog.getExistingDirectory(self, tr("Choose folder"), edit.text() or str(Path.home()))
            if d:
                edit.setText(d)
                if key == "weights":
                    self._choose_weights(Path(d))
                    self._show_weights()
                else:
                    self.settings.setValue(key, d)

        b.clicked.connect(browse)
        if key != "weights":
            edit.setClearButtonEnabled(True)
            edit.textChanged.connect(lambda text: self.settings.setValue(key, text))
        else:
            edit.setClearButtonEnabled(True)
            edit.editingFinished.connect(self._weights_edited)
            clear = edit.findChild(QAction, "_q_qlineeditclearaction")
            if clear is not None:
                clear.triggered.connect(lambda: (edit.clear(), self._weights_edited(), QTimer.singleShot(0, self._show_weights)))
        row.addWidget(b)
        return row


    def add_files(self, paths: list[str], check: bool = True) -> None:
        for path in collect_videos(paths) if check else [Path(p) for p in paths]:
            if path.suffix.lower() not in VIDEO_EXTS:
                continue
            job = Job(path.absolute(), "", "")
            self.jobs.append(job)
            r = self.table.rowCount()
            self.table.insertRow(r)
            for c, text in enumerate([path.name, "", _section_text(job), tr(job.status), "", "", ""]):
                self.table.setItem(r, c, QTableWidgetItem(text))
            self._trim_button(r, job)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setCellWidget(r, _PROGRESS, bar)
        self._save_queue()

    def _save_queue(self) -> None:
        if getattr(self, "_loading", False):
            return
        drop = {id(j) for j in [j for j in self.jobs if j.status == "Done"][: max(0, len(self.jobs) - QUEUE_KEPT)]}
        rows = []
        for row, j in enumerate(self.jobs):
            if id(j) in drop or j.status.startswith("Skipped"):
                continue
            status = j.status if j.status in ("Waiting", "Done", "Stopped") or j.status.startswith("Failed") else "Stopped"
            rows.append({"src": str(j.src), "start": j.start, "duration": j.duration, "status": status,
                         "args": j.status_args, "output": str(j.output) if j.output else "",
                         "eta": self.table.item(row, _ETA).text() if status == "Done" else ""})
        self.settings.setValue("queue", json.dumps(rows))

    def load_queue(self) -> None:
        try:
            rows = json.loads(self.settings.value("queue", "") or "[]")
        except ValueError:
            return
        self._loading = True
        try:
            self._put_back(rows)
        finally:
            self._loading = False
        left = next((r for r, j in enumerate(self.jobs) if j.status != "Done"), None)
        QTimer.singleShot(0, lambda: self.table.scrollToBottom() if left is None else self.table.scrollToItem(
            self.table.item(left, 0), QAbstractItemView.ScrollHint.PositionAtTop))

    def _put_back(self, rows: list[dict]) -> None:
        for item in rows:
            src, out, status = Path(item.get("src", "")), item.get("output", ""), item.get("status", "Waiting")
            if not (src.is_file() or (status == "Done" and out and Path(out).is_file())):
                continue
            n = len(self.jobs)
            self.add_files([str(src)], check=False)
            if len(self.jobs) == n:
                continue
            self.jobs[n].output = Path(out) if out else None
            if item.get("start") or item.get("duration"):
                self.set_section(n, item.get("start", ""), item.get("duration", ""))
            if status != "Waiting":
                self._set(n, status, 100 if status == "Done" else None, item.get("eta") or None, **(item.get("args") or {}))

    def _remove_finished(self) -> None:
        for r in reversed(range(len(self.jobs))):
            if self.jobs[r].status == "Done" and r != self.current:
                self.table.removeRow(r)
                del self.jobs[r]
                if self.current is not None and r < self.current:
                    self.current -= 1
        self._save_queue()

    def set_section(self, row: int, start: str, duration: str) -> None:
        job = self.jobs[row]
        job.start, job.duration = start.strip(), duration.strip()
        self.table.item(row, _SECTION).setText(_section_text(job))
        self._save_queue()

    def _edit_section(self, job: Job) -> None:
        if job.status != "Waiting":
            return
        d = SectionDialog(self, job)
        if d.exec() == QDialog.DialogCode.Accepted and job in self.jobs:
            self.set_section(self.jobs.index(job), d.start.text(), d.duration.text())

    def _last_folder(self) -> str:
        last = self.settings.value("last_folder", "") or ""
        return last if last and Path(last).is_dir() else str(Path.home())

    def _pick_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, tr("Add videos"), self._last_folder(), f"{tr('Videos')} ({exts})")
        if files:
            self.settings.setValue("last_folder", str(Path(files[0]).parent))
        self.add_files(files)

    def _pick_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, tr("Add a folder of videos"), self._last_folder())
        if d:
            self.settings.setValue("last_folder", str(Path(d).parent))
            self.add_files([d])

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add_files([u.toLocalFile() for u in e.mimeData().urls()])

    def _trim_button(self, row: int, job: Job) -> None:
        trim = QToolButton()
        trim.setText("✂")
        trim.setToolTip(tr("Restore only part of this video"))
        trim.clicked.connect(lambda _=False, j=job: self._edit_section(j))
        trim.setEnabled(job.status == "Waiting")
        self.table.setCellWidget(row, _TRIM, trim)

    def _move_selected(self, step: int) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=step > 0)
        if not rows or not 0 <= rows[0] + step < len(self.jobs):
            return
        for r in rows:
            self._swap_rows(r, r + step)
        self.table.clearSelection()
        mode = self.table.selectionMode()
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        for r in rows:
            self.table.selectRow(r + step)
        self.table.setSelectionMode(mode)

    def _swap_rows(self, a: int, b: int) -> None:
        self.jobs[a], self.jobs[b] = self.jobs[b], self.jobs[a]
        for c in range(len(COLS)):
            if c in (_TRIM, _PROGRESS):
                continue
            item_a, item_b = self.table.takeItem(a, c), self.table.takeItem(b, c)
            self.table.setItem(a, c, item_b)
            self.table.setItem(b, c, item_a)
        bar_a, bar_b = self.table.cellWidget(a, _PROGRESS), self.table.cellWidget(b, _PROGRESS)
        state_a = (bar_a.value(), bar_a.format(), bar_a.isTextVisible())
        state_b = (bar_b.value(), bar_b.format(), bar_b.isTextVisible())
        for bar, (value, fmt, shown) in ((bar_a, state_b), (bar_b, state_a)):
            bar.reset() if value < bar.minimum() else bar.setValue(value)
            bar.setFormat(fmt)
            bar.setTextVisible(shown)
        self._trim_button(a, self.jobs[a])
        self._trim_button(b, self.jobs[b])
        if self.current in (a, b):
            self.current = b if self.current == a else a
        self._save_queue()

    def _remove_selected(self) -> None:
        import shutil

        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            if r == self.current:
                continue
            job = self.jobs[r]
            if job.status == "Stopped" and job.output:
                from kukkiri.split import JobBusy, _lock, _unlock

                try:
                    held = _lock(job_dir(job.output))
                except (JobBusy, OSError):
                    held = None
                if held is not None:
                    try:
                        shutil.rmtree(job_dir(job.output), ignore_errors=True)
                        _remove_partial(job.output)
                    finally:
                        _unlock(job_dir(job.output), held)
            self.table.removeRow(r)
            del self.jobs[r]
            if self.current is not None and r < self.current:
                self.current -= 1
        self._save_queue()

    def _set(self, row: int, status: str | None = None, pct: float | None = None, eta: str | None = None,
             speed: str | None = None, **status_args) -> None:
        changed = False
        if status is not None:
            job = self.jobs[row]
            changed = (status, status_args or None) != (job.status, job.status_args)
            job.status, job.status_args = status, status_args or None
            self.table.item(row, _STATUS).setText(tr(status, **status_args))
            self.table.cellWidget(row, _TRIM).setEnabled(status == "Waiting")
            dark = QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
            done = QColor(THEMES["dark" if dark else "light"]["muted"]) if status == "Done" else None
            for c in range(len(COLS)):
                item = self.table.item(row, c)
                if item is not None:
                    item.setForeground(done) if done else item.setData(Qt.ItemDataRole.ForegroundRole, None)
        if pct is not None:
            bar = self.table.cellWidget(row, _PROGRESS)
            bar.setValue(int(pct * 10))
            bar.setFormat(f"{pct:.1f}%")
            bar.setTextVisible(True)
        if eta is not None:
            self.table.item(row, _ETA).setText(eta)
        if speed is not None:
            self.table.item(row, _SPEED).setText(speed)
        if changed:
            self._save_queue()


    def _start_queue(self) -> None:
        weights = self._weights_dir()
        if missing(weights, self._version()) and pending_bytes(self._version(), weights):
            msg = tr("kukkiri needs the {model} model weights (about {size}). Download them now into\n{weights}?",
                     model=self._model(), weights=weights, size=download_size(self._version(), weights))
            if QMessageBox.question(self, "kukkiri", msg) != QMessageBox.StandardButton.Yes:
                return
        for i, j in enumerate(self.jobs):
            if j.status not in ("Waiting", "Stopped", "Done"):
                self._set(i, "Waiting", 0, "", "")
        self.run_btn.setEnabled(False)
        self.cancelled = False
        self._ran = False
        self._status(self._hint)
        self._next()

    def _next(self) -> None:
        waiting = [i for i, j in enumerate(self.jobs) if j.status in ("Waiting", "Stopped")]
        self.current = waiting[0] if waiting and not self.cancelled else None
        if self.current is None:
            self.run_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.pause_btn.setEnabled(False)
            self._status("Stopped." if self.cancelled else "Queue finished.")
            if not self.cancelled and getattr(self, "_ran", False) and self._when:
                self._when_done(self._when)
            return
        self._ran = True
        job = self.jobs[self.current]
        outdir = Path(self.outdir.text()) if self.outdir.text() else job.src.parent
        model = self._model()
        job.output = outdir / _output_name(job, model)
        n = 2
        while job.output.exists():
            job.output = outdir / _output_name(job, model).replace(".mp4", f" ({n}).mp4")
            n += 1
        args = ["-m", "kukkiri", "restore", str(job.src), "-o", str(job.output), "--weights", str(self._weights_dir()),
                "--model", self._custom() or model]
        if self.previews.isChecked():
            args.append("--previews")
        if self.sensitivity.currentData() != "normal":
            args += ["--sensitivity", self.sensitivity.currentData()]
        if self.max_1080p.isChecked():
            args.append("--max-1080p")
        if self.skip_check.isChecked():
            args.append("--skip-check")
        if self.keep_fps.isChecked():
            args.append("--keep-fps")
        if round(self.ltx_strength.value(), 2) != 1.0 and is_ltx(version_of(model)) and not MAC:
            args += ["--ltx-strength", f"{self.ltx_strength.value():g}"]
        if round(self.ltx_min_size.value()) != LTX_MIN_SIZE_PCT and is_ltx(version_of(model)) and not MAC:
            args += ["--ltx-min-size", f"{self.ltx_min_size.value():g}"]
        if self.vr.currentData() and not MAC:
            args += ["--vr", "sbs"] + (["--vr-lens", "fisheye"] if self.vr.currentData() == "sbs-fisheye" else [])
        args += self._gpu_args()
        if self.codec.currentData() != "h264":
            args += ["--codec", self.codec.currentData()]
        if self.quality.currentData() != "same":
            args += ["--quality", self.quality.currentData()]
        for flag, box in (("--gpu-memory", self.gpu_memory), ("--ram", self.ram_limit), ("--gpu-time", self.gpu_time)):
            if box.currentData() and not (MAC and flag != "--ram"):
                args += [flag, box.currentData()]
        if job.start:
            args += ["--start", job.start]
        if job.duration:
            args += ["--duration", job.duration]
        if self.patch.isChecked():
            if not _patch_fits(args):
                self.log.appendPlainText(tr("No patch file for this video: it does not work with a section, VR, Limit to 1080p or all GPUs yet."))
            else:
                args.append("--patch")
        self._partial = ""
        self._skip_reason = ""
        self._done = False
        self._part_kept = False
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONWARNINGS", "ignore")
        env.insert("KUKKIRI_WATCHABLE", "1")
        env.insert("KUKKIRI_KEEP_PART", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._finished)
        self._log_stage, self._log_held = None, None
        self._log_full(f"--- {job.src.name} -> {job.output}")
        self._log_full("$ kukkiri " + " ".join(args[2:] if args[:2] == ["-m", "kukkiri"] else args))
        self.log.appendPlainText(f"--- {job.src.name} -> {job.output}")
        self._set(self.current, "Starting", 0, "", "")
        self._began, self._paused_at = time.monotonic(), None
        self.cancel_btn.setEnabled(True)
        self.pause_btn.setEnabled(True)
        self.proc.start(os.environ.get("KUKKIRI_WORKER_PYTHON", sys.executable), args)

    def _read(self) -> None:
        text = self._partial + bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        parts = re.split(r"[\r\n]", text)
        self._partial = parts.pop()
        for line in (q for p in parts for q in split_progress(p.strip())):
            if not line:
                continue
            m = _PROGRESS_RE.match(line)
            if not m:
                if getattr(self, "_log_held", None):
                    self._log_full(self._log_held)
                    self._log_held = None
                self._log_full(line)
            if m:
                stage, pct, eta, fps = m.group(1), float(m.group(2)), m.group(3), m.group(4)
                now = time.monotonic()
                if stage != self._log_stage or now - self._log_tick >= 120:
                    self._log_stage, self._log_tick, self._log_held = stage, now, None
                    self._log_full(line)
                else:
                    self._log_held = line
                label = {"remaster": "Restoring", "remux": "Finishing", "preparing": "Preparing",
                         "download": "Downloading weights", "detect": "Finding mosaics",
                         "ltx": "Restoring with LTX", "cut": "Cutting section"}.get(stage, stage)
                self._set(self.current, label, pct, tr("{n} min", n=f"{float(eta):.1f}") if eta else "",
                          f"{fps} fps" if fps else "")
                continue
            if f"the restored video is kept as {partial_path(self.jobs[self.current].output)}" in line:
                self._part_kept = True
            if line.startswith("done:"):
                self._done = True
            elif line.startswith("skipped:"):
                self._skip_reason = line[len("skipped:"):].strip()
            elif line.startswith("check:"):
                self._set(self.current, "Checking")
            elif line.startswith("cutting"):
                self._set(self.current, "Cutting section")
            if not _NOISE_RE.search(line) and not _LOG_NOISE_RE.search(line):
                self.log.appendPlainText(line)

    def _finished(self, code: int, _status) -> None:
        self.pause_btn.blockSignals(True)
        self.pause_btn.setChecked(False)
        self.pause_btn.setText(tr("Pause"))
        self.pause_btn.blockSignals(False)
        row, job = self.current, self.jobs[self.current]
        if getattr(self, "_log_held", None):
            self._log_full(self._log_held)
            self._log_held = None
        self._log_full(f"(exit code {code}{f' = 0x{code & 0xFFFFFFFF:08X}' if code < 0 or code > 255 else ''})")
        self._end_watch(row, done=(code == 0 or self._done) and not (self.cancelled and not self._done))
        if self.cancelled and not self._done:
            self._set(row, "Stopped", 0, "", "")
            if job.output and job.output.exists():
                job.output.unlink()
            _remove_partial(job.output)
        elif code == 0 or self._done:
            s = int(round(time.monotonic() - self._began))
            self._set(row, "Done", 100, tr("took {time}", time=f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"), "")
        elif code == 2:
            reason = self._skip_reason.split("(")[0].strip() or "nothing to restore"
            self._set(row, "Skipped: {reason}", 0, "", "", reason=tr(reason))
        else:
            self._set(row, "Failed (exit {code}), see log", None, "", "", code=code)
            if code != BUSY_EXIT and not self._part_kept:
                _remove_partial(job.output)
        self.proc = None
        self._next()

    def _restore_tree(self):
        try:
            import psutil

            root = psutil.Process(int(self.proc.processId()))
            return [root, *root.children(recursive=True)]
        except Exception:
            return []

    def _pause(self, on: bool) -> None:
        if self.proc is None:
            return
        tree = self._restore_tree()
        if not tree:
            self.pause_btn.blockSignals(True)
            self.pause_btn.setChecked(False)
            self.pause_btn.blockSignals(False)
            return
        for p in tree:
            try:
                p.suspend() if on else p.resume()
            except Exception:
                pass
        self.pause_btn.setText(tr("Resume") if on else tr("Pause"))
        self._status("Paused." if on else "Restoring.")
        self._log_full("paused" if on else "resumed")
        if on:
            self._paused_at = time.monotonic()
        elif getattr(self, "_paused_at", None) is not None:
            self._began += time.monotonic() - self._paused_at
            self._paused_at = None
        if self.current is not None and on:
            self._set(self.current, "Paused")

    def _cancel(self) -> None:
        if self.proc is None:
            return
        if self.pause_btn.isChecked():
            self._pause(False)
        self.cancelled = True
        self.proc.terminate()
        if not self.proc.waitForFinished(5000):
            self.proc.kill()

    def _open_output(self, row: int, col: int) -> None:
        if col == _TRIM:
            return
        if row == self.current and self.proc is not None:
            self._watch(row)
            return
        out = self.jobs[row].output
        if out and out.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))

    def _watchable(self, row: int | None) -> Path | None:
        from kukkiri.watch import FragmentIndex, playlist_path

        if row is None or row != self.current or self.proc is None or not self.jobs[row].output:
            return None
        part = partial_path(self.jobs[row].output)
        if self._watch_index is None or self._watch_index.part != part:
            self._watch_index = FragmentIndex(part)
        if not part.exists():
            return None
        playlist = playlist_path(part)
        try:
            return playlist if self._watch_index.write(playlist) else None
        except OSError:
            return None

    def _update_watch(self) -> None:
        self.watch_btn.setEnabled(self._watchable(self.current) is not None)
        tip = tr("Play the video being restored while it is restored")
        gpu = self._gpu()
        gbs = [gb for i, _, gb in self.gpus if gpu in (i, ALL_GPUS)]
        limit = self.gpu_memory.currentData()
        if gbs and limit:
            gbs = [min(gb, float(limit)) for gb in gbs]
        if is_ltx(self._version()) and gbs and min(gbs) < STAGED_LTX_BIG_GB:
            tip += "\n" + tr("With kiyo-ltx on this GPU the video is written in steps, so Watch can take a while to turn on.")
        if self.watch_btn.toolTip() != tip:
            self.watch_btn.setToolTip(tip)

    def _end_watch(self, row: int, done: bool) -> None:
        from kukkiri.watch import playlist_path

        job, index, self._watch_index = self.jobs[row], self._watch_index, None
        self._clean_leftovers()
        if not job.output:
            return
        part = partial_path(job.output)
        playlist = playlist_path(part)
        files = [playlist, playlist.with_name(playlist.name + ".tmp")] + ([] if self._part_kept else [part])
        if done and id(job) in self._watched and index is not None and index.part == part and part.exists():
            self._leftovers += files
            try:
                index.write(playlist, finished=True)
            except OSError:
                pass
            return
        self._leftovers += files
        self._clean_leftovers()

    def _clean_leftovers(self) -> None:
        keep = []
        for p in self._leftovers:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                keep.append(p)
        self._leftovers = keep

    def _watch(self, row: int | None, how: str = "") -> None:
        playlist = self._watchable(row)
        if playlist is None:
            return
        part = partial_path(self.jobs[row].output)
        if how == "folder":
            try:
                _show_in_folder(part)
            except OSError as e:
                self.log.appendPlainText(str(e))
            return
        self._watched.add(id(self.jobs[row]))
        player = find_player()
        if how == "" and player is not None:
            QProcess.startDetached(player[0], player[1:] + [str(playlist)])
            return
        try:
            _open_with(part, int(self.winId()))
        except OSError as e:
            self.log.appendPlainText(str(e))

    def closeEvent(self, e):
        if self.proc is not None:
            if QMessageBox.question(self, "kukkiri", tr("A video is still being restored. Stop it and quit?")) != (
                QMessageBox.StandardButton.Yes
            ):
                e.ignore()
                return
            self._cancel()
        self._save_queue()
        self._clean_leftovers()
        e.accept()


def main() -> None:
    from kukkiri import portable

    portable.setup()
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("kukkiri.app")
    if MAC:
        os.environ["PATH"] = os.pathsep.join([os.environ.get("PATH", ""), "/opt/homebrew/bin", "/usr/local/bin"])
    app = QApplication(sys.argv)
    app.setApplicationName("kukkiri")
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.png"))))
    win = MainWindow()
    win.load_queue()
    win.add_files(sys.argv[1:])
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
