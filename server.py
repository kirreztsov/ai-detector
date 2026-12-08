"""Local web server for the AI detector. Open http://127.0.0.1:8765 after starting."""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = int(os.environ.get("AIDET_PORT", "8765"))
MAX_UPLOAD = 200 * 1024 * 1024  # 200 MB file cap; pasted text has no cap

state = {"ready": False, "stage": "starting", "error": None, "device": None}  # stage: a key the UI translates
loaded = threading.Event()  # set when models finished loading (or failed)
detector = None
jobs: dict[str, dict] = {}
last_ping = time.time()  # the page pings while open (Windows: quit when it is closed)
last_bye = None          # set when the page says it is closing


def load_models():
    global detector
    try:
        state["stage"] = "loading"
        from detector import Detector
        detector = Detector(use_binoculars=os.environ.get("AIDET_FAST") != "1")
        state.update(ready=True, stage="ready", device=str(detector.device))
        loaded.set()
        print(f"[ai-detector] ready on {detector.device}", flush=True)
    except Exception as e:  # surfaced in the UI
        traceback.print_exc()
        state.update(error=f"{type(e).__name__}: {e}", stage="load_failed")
        loaded.set()


def run_job(jid: str, text: str, ui_lang: str = "en"):
    job = jobs[jid]
    # a check clicked during startup waits here and starts as soon as models are ready
    if not loaded.is_set():
        job.update(stage="waiting_models")
        loaded.wait()
    if state["error"]:
        job.update(result={"error": state["error"]}, finished=True)
        return

    def progress(stage, done, total):
        job.update(stage=stage, done=done, total=total)

    try:
        job["result"] = detector.analyze(text, progress=progress, ui_lang=ui_lang)
    except Exception as e:
        traceback.print_exc()
        job["result"] = {"error": f"{type(e).__name__}: {e}"}
    job["finished"] = True


def extract_text(name: str, data: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".docx":
        import docx
        d = docx.Document(io.BytesIO(data))
        return "\n\n".join(p.text for p in d.paragraphs if p.text.strip())
    if ext == ".pdf":
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(data))
        return "\n\n".join((pg.extract_text() or "") for pg in r.pages)
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):  # UTF-16 only with a BOM: without one it
        return data.decode("utf-16")             # "decodes" almost any Russian cp1251 file
    for enc in ("utf-8-sig", "cp1251", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "ignore")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            raise ValueError("File too large (200 MB max).")
        return self.rfile.read(n)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (HERE / "ui.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/status":
            self._json(state)
        elif self.path.startswith("/api/job/"):
            job = jobs.get(self.path.rsplit("/", 1)[-1])
            if not job:
                return self._json({"error": "unknown job"}, 404)
            self._json(job)
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        # Only accept same-origin requests from the local UI.
        origin = self.headers.get("Origin")
        if origin and origin not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            return self._json({"error": "forbidden"}, 403)
        try:
            if self.path == "/api/analyze":
                if state["error"]:
                    return self._json({"error": state["error"]}, 503)
                req = json.loads(self._body() or b"{}")
                text = req.get("text", "")
                ui_lang = "ru" if req.get("lang") == "ru" else "en"
                jid = uuid.uuid4().hex[:12]
                jobs[jid] = {"stage": "queued", "done": 0, "total": 1, "finished": False}
                threading.Thread(target=run_job, args=(jid, text, ui_lang), daemon=True).start()
                self._json({"job": jid})
            elif self.path == "/api/ping":
                global last_ping
                last_ping = time.time()
                self._json({"ok": True})
            elif self.path == "/api/bye":
                global last_bye
                last_bye = time.time()
                self._json({"ok": True})
            elif self.path == "/api/extract":
                name = self.headers.get("X-Filename", "upload.txt")
                self._json({"text": extract_text(name, self._body())})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            self._json({"error": f"{type(e).__name__}: {e}"}, 400)


def watch_parent():
    """When launched by the Mac app, exit if the app goes away so models don't linger in RAM."""
    parent = int(os.environ.get("AIDET_PARENT_PID", "0"))
    if not parent or os.name == "nt":  # on Windows os.kill(pid, 0) would kill the parent
        return
    while True:
        time.sleep(2)
        try:
            os.kill(parent, 0)
        except OSError:
            os._exit(0)


def should_exit(now: float, last_ping: float, jobs_running: int, timeout: float,
                bye: float | None = None, bye_grace: float = 60) -> bool:
    """Windows has no app to quit. Stop about a minute after the page says goodbye (tab
    closed) unless it pings again (a reload), or after `timeout` without any ping (browser
    killed). The long timeout covers background tabs, whose timers browsers slow down to
    once a minute, and laptop sleep. Never stop in the middle of a check."""
    if jobs_running:
        return False
    if bye is not None and bye >= last_ping and now - bye > bye_grace:
        return True
    return now - last_ping > timeout


def idle_watch(timeout: float = 1800):
    while True:
        time.sleep(5)
        running = sum(1 for j in list(jobs.values()) if not j.get("finished"))
        if should_exit(time.time(), last_ping, running, timeout, last_bye):
            print("[ai-detector] page closed, exiting", flush=True)
            os._exit(0)


def main():
    threading.Thread(target=watch_parent, daemon=True).start()
    if os.environ.get("AIDET_IDLE_EXIT") == "1":
        threading.Thread(target=idle_watch, daemon=True).start()
    threading.Thread(target=load_models, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"[ai-detector] open {url}", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
