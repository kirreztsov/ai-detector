"""Windows launcher: start the checker and open it in the default browser.

Started by "AI Detector.vbs" with pythonw.exe (no console window). Runs the server
in this process on a free local port and opens the browser once it answers. The
server quits by itself about a minute after the page is closed (never mid-check).
Launching again while it runs just opens the browser at the running copy.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent          # ...\AI Detector\engine
ROOT = HERE.parent                              # ...\AI Detector


def state_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    d = Path(base) / "AI Detector"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _alive(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=2) as r:
            json.load(r)
        return True
    except Exception:
        return False


def running_port(sdir: Path, wait: float = 0) -> int | None:
    """port of an already running copy, from the lockfile, if it answers. A port file
    written in the last 2 minutes may belong to a copy that is still starting (double
    click): then wait up to `wait` seconds for it instead of starting a second one."""
    f = sdir / "port"
    try:
        port = int(f.read_text().strip())
        fresh = time.time() - f.stat().st_mtime < 120
    except (OSError, ValueError):
        return None
    deadline = time.time() + (wait if fresh else 0)
    while True:
        if _alive(port):
            return port
        if time.time() >= deadline:
            return None
        time.sleep(0.5)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    sdir = state_dir()
    port = running_port(sdir, wait=60)
    if port:
        webbrowser.open(f"http://127.0.0.1:{port}/")
        return

    # pythonw has no console: send all output to a log file
    log = open(sdir / "log.txt", "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = log

    port = free_port()
    (sdir / "port").write_text(str(port))
    os.environ.update({
        "AIDET_PORT": str(port),
        "AIDET_IDLE_EXIT": "1",
        "HF_HUB_OFFLINE": "1",
        "AIDET_MODEL_DIR": str(ROOT / "models"),
    })
    sys.path.insert(0, str(HERE))

    def open_when_up():
        for _ in range(600):
            if _alive(port):
                webbrowser.open(f"http://127.0.0.1:{port}/")
                return
            time.sleep(0.2)

    threading.Thread(target=open_when_up, daemon=True).start()
    import server
    sys.argv = [sys.argv[0], "--no-browser"]
    server.main()


if __name__ == "__main__":
    main()
