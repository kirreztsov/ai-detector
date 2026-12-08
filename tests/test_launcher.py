import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import launcher  # noqa: E402
from server import should_exit  # noqa: E402


def test_should_exit_after_timeout_when_idle():
    assert should_exit(now=200, last_ping=100, jobs_running=0, timeout=60)


def test_should_not_exit_while_page_pings():
    assert not should_exit(now=130, last_ping=100, jobs_running=0, timeout=60)


def test_should_not_exit_mid_job():
    assert not should_exit(now=500, last_ping=100, jobs_running=1, timeout=60)


def _stub_server():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"ready": True}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_running_instance_found_from_lockfile(tmp_path):
    srv = _stub_server()
    try:
        (tmp_path / "port").write_text(str(srv.server_address[1]))
        assert launcher.running_port(tmp_path) == srv.server_address[1]
    finally:
        srv.shutdown()


def test_stale_lockfile_ignored(tmp_path):
    srv = _stub_server()
    port = srv.server_address[1]
    srv.shutdown(); srv.server_close()
    (tmp_path / "port").write_text(str(port))
    assert launcher.running_port(tmp_path) is None


def test_no_lockfile(tmp_path):
    assert launcher.running_port(tmp_path) is None
