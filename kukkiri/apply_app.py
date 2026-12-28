from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

from kukkiri import patch
from kukkiri.errors import Explained
from kukkiri.tools import tool


def patch_tag(file: Path) -> dict | None:
    try:
        proc = subprocess.run([tool("ffprobe"), "-v", "error", "-show_entries", "format_tags", "-of", "json", str(file)],
                              capture_output=True, encoding="utf-8", errors="replace")
        tags = {k.upper(): v for k, v in json.loads(proc.stdout)["format"].get("tags", {}).items()}
        meta = json.loads(tags[patch.PATCH_TAG]) if len(tags[patch.PATCH_TAG]) <= patch.TAG_MAX else None
        return meta if meta["format"] == patch.FORMAT else None
    except (OSError, ValueError, LookupError, TypeError, AttributeError):
        return None


def roles(files) -> tuple[Path, Path]:
    files = [Path(f) for f in files if str(f).strip()]
    if len(files) != 2:
        raise Explained("Two files are needed: the original video and the patch file")
    for f in files:
        if not f.is_file():
            raise Explained(f"{f} was not found")
    patches = [f for f in files if patch_tag(f) is not None]
    if len(patches) == 2:
        raise Explained("Both files are patch files: one of them must be the original video")
    if not patches:
        raise Explained(f"Neither file is a kukkiri patch file (its name ends in {patch.SUFFIX})")
    return next(f for f in files if f is not patches[0]), patches[0]


def made_with(meta: dict) -> str:
    from kukkiri.mux import settings_text

    return f"Patch made with {settings_text(meta)} (kukkiri {meta.get('kukkiri', '?')})"


def apply_files(files, dst: Path | None = None, progress=None) -> Path:
    from kukkiri.video_io import subtitle_codecs, subtitle_options

    original, file = roles(files)
    dst = Path(dst) if dst else patch.applied_path(file)
    if dst.exists():
        raise Explained(f"{dst} already exists: move or rename it, then apply again")
    codecs = subtitle_codecs(original)
    kept = bool(codecs) and subtitle_options(codecs, dst, 1)[1] < len(codecs)
    patch.apply(original, file, dst, ffmpeg=tool("ffmpeg"), subtitles=original if kept else None, progress=progress)
    return dst


class _Closed(Exception):
    pass


def _no_consoles() -> None:

    class Quiet(subprocess.Popen):
        def __init__(self, *args, **kw):
            kw.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
            super().__init__(*args, **kw)

    subprocess.Popen = Quiet


def _dark() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            return winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
    except OSError:
        return False


def _style(root, ttk) -> None:
    from kukkiri.theme import THEMES

    t = THEMES["dark" if _dark() else "light"]
    s = ttk.Style(root)
    s.theme_use("clam")
    root.configure(background=t["bg"])
    s.configure(".", background=t["bg"], foreground=t["text"], bordercolor=t["rule"], lightcolor=t["card"],
                darkcolor=t["rule"], troughcolor=t["code"], focuscolor=t["accent"], selectbackground=t["accent"],
                selectforeground="#ffffff", insertcolor=t["text"])
    s.configure("TEntry", fieldbackground=t["card"])
    s.configure("TButton", background=t["card"], padding=(10, 3))
    s.map("TButton", background=[("disabled", t["bg"]), ("active", t["code"])], foreground=[("disabled", t["muted"])])
    s.configure("Accent.TButton", background=t["accent"], foreground="#ffffff", bordercolor=t["accent"])
    s.map("Accent.TButton", background=[("disabled", t["rule"]), ("active", t["bar"])],
          foreground=[("disabled", t["muted"])])
    s.configure("Horizontal.TProgressbar", background=t["accent"], lightcolor=t["accent"], darkcolor=t["accent"])


def window(files) -> None:
    import tkinter as tk
    from tkinter import filedialog, ttk

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    root.title("kukkiri: apply a patch")
    root.resizable(True, False)
    try:
        root.iconbitmap(default=str(Path(getattr(sys, "_MEIPASS", "")) / "kukkiri.ico"))
    except tk.TclError:
        pass
    _style(root, ttk)
    box = ttk.Frame(root, padding=12)
    box.pack(fill="both", expand=True)
    box.columnconfigure(1, weight=1)
    paths = [tk.StringVar(), tk.StringVar()]
    kinds = [("Videos", "*.mp4 *.mkv *.mov *.m4v *.avi *.wmv *.ts *.webm"), ("Patch files", "*" + patch.SUFFIX)]
    state = {"busy": False, "closing": False, "done": 0, "frames": 0, "result": None}
    buttons = []

    def place(dropped) -> None:
        for f in dropped:
            meta = patch_tag(Path(f))
            paths[1 if meta is not None else 0].set(str(f))
            if meta is not None:
                say(made_with(meta))

    def browse(i: int) -> None:
        f = filedialog.askopenfilename(parent=root, filetypes=[kinds[i], ("All files", "*")])
        if f:
            place([f]) if patch_tag(Path(f)) is not None else paths[i].set(f)

    for i, label in enumerate(("Original video", "Patch file")):
        ttk.Label(box, text=label).grid(row=i, column=0, sticky="w", pady=3)
        ttk.Entry(box, textvariable=paths[i], width=60).grid(row=i, column=1, sticky="ew", padx=8, pady=3)
        buttons.append(ttk.Button(box, text="Browse...", command=lambda i=i: browse(i)))
        buttons[-1].grid(row=i, column=2, pady=3)
    bar = ttk.Progressbar(box, maximum=1000)
    bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 3))
    go = ttk.Button(box, text="Apply", style="Accent.TButton")
    go.grid(row=2, column=2, pady=(10, 3))
    buttons.append(go)
    status = ttk.Label(box, wraplength=560, justify="left",
                       text="Pick the original video and its patch file, or drop both here.")
    status.grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))

    def say(text: str) -> None:
        status.configure(text=text)

    def work(files: list[str]) -> None:
        def progress(done: int, frames: int) -> None:
            if state["closing"]:
                raise _Closed
            state["done"], state["frames"] = done, frames

        try:
            state["result"] = f"Done: {apply_files(files, progress=progress)}"
        except _Closed:
            state["result"] = ""
        except Exception as e:
            state["result"] = f"Could not apply the patch: {e}"

    def poll() -> None:
        if state["frames"]:
            bar.configure(value=1000 * state["done"] / state["frames"])
            say(f"Applying: {100 * state['done'] / state['frames']:.0f}%")
        if state["result"] is None:
            root.after(100, poll)
            return
        if state["closing"]:
            root.destroy()
            return
        if not state["result"].startswith("Done"):
            bar.configure(value=0)
        say(state["result"])
        state["busy"] = False
        for b in buttons:
            b.configure(state="normal")

    def start() -> None:
        state.update(busy=True, done=0, frames=0, result=None)
        for b in buttons:
            b.configure(state="disabled")
        bar.configure(value=0)
        say("Checking the files...")
        threading.Thread(target=work, args=([p.get() for p in paths],), daemon=True).start()
        poll()

    def close() -> None:
        if state["busy"]:
            state["closing"] = True
            say("Stopping...")
        else:
            root.destroy()

    def drop(event) -> str:
        if not state["busy"]:
            place(root.tk.splitlist(event.data))
        return event.action

    go.configure(command=start)
    root.protocol("WM_DELETE_WINDOW", close)
    try:
        from tkinterdnd2 import DND_FILES, TkinterDnD

        TkinterDnD.require(root)
        root.drop_target_register(DND_FILES)
        root.dnd_bind("<<Drop>>", drop)
    except Exception:
        pass
    place(files[:2])
    root.mainloop()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if sys.platform == "win32":
        _no_consoles()
    if args[:1] != ["--no-window"]:
        window(args)
        return 0
    try:
        dst = apply_files(args[1:3], args[3] if len(args) > 3 else None)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"done: {dst}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
