"""Regression tests for the final review findings (2026-11-27)."""
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import launcher  # noqa: E402
from detector import Detector, split_sentences  # noqa: E402
from lang import detect_language  # noqa: E402
from server import extract_text, should_exit  # noqa: E402

GERMAN = ("Die Schule ist ein wichtiger Ort für Kinder und Jugendliche. Dort lernen sie nicht nur "
          "Lesen, Schreiben und Rechnen, sondern auch, wie man mit anderen Menschen umgeht. Viele "
          "Schüler verbringen dort mehr Zeit als zu Hause, deshalb ist die Atmosphäre so wichtig.")


# --- 2: paragraph scores must cover the whole paragraph, not the first 512 tokens
class _Tok:
    def tokenize(self, t):
        return t.split()


def test_paragraph_score_covers_whole_paragraph():
    det = object.__new__(Detector)
    det.backends = {"ru": (_Tok(), None, "seqcls")}
    det.load_lock = threading.Lock()
    det.classify = lambda texts, **kw: [1.0 if "ИИ" in t else 0.0 for t in texts]
    human = [f"Человек пишет предложение номер {i} про свою жизнь и дела." for i in range(60)]
    ai = [f"ИИ пишет предложение номер {i} про важные вызовы и решения." for i in range(60)]
    sents = split_sentences(" ".join(human + ai))       # one paragraph, ~1200 words
    p = det.paragraph_scores(sents, "ru")
    assert set(p) == {0}
    assert 0.4 < p[0] < 0.8      # ~half (one boundary chunk mixes both); was 0.0 = first chunk only


# --- 3: server must not quit while the page is open but its timers are throttled
def test_no_exit_during_long_idle_with_open_page():
    assert not should_exit(now=1000, last_ping=100, jobs_running=0, timeout=1800)


def test_exit_soon_after_page_says_bye():
    assert should_exit(now=200, last_ping=100, jobs_running=0, timeout=1800, bye=120, bye_grace=60)


def test_bye_then_reload_keeps_running():
    assert not should_exit(now=300, last_ping=200, jobs_running=0, timeout=1800, bye=150, bye_grace=60)


# --- 4: Russian Windows "ANSI" (cp1251) .txt files
def test_cp1251_txt_decodes_as_russian():
    text = "это обычный русский текст, сохранённый в блокноте в кодировке анси, без заглавных букв"
    raw = text.encode("cp1251")
    if len(raw) % 2:
        raw += b" "               # even length: UTF-16 without BOM happily "decodes" it
    raw.decode("utf-16")          # precondition: the bug is reachable with these bytes
    assert extract_text("a.txt", raw).startswith("это обычный")


def test_utf16_with_bom_still_works():
    assert extract_text("a.txt", "Привет, мир".encode("utf-16")) == "Привет, мир"


# --- 5: double-click race: a just-written port file whose server is still starting
def test_waits_for_server_that_is_starting(tmp_path):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers()
            self.wfile.write(b"{}")

    port = launcher.free_port()
    (tmp_path / "port").write_text(str(port))
    srv = []

    def start_late():
        time.sleep(1.0)
        s = ThreadingHTTPServer(("127.0.0.1", port), H)
        srv.append(s)
        s.serve_forever()

    threading.Thread(target=start_late, daemon=True).start()
    try:
        assert launcher.running_port(tmp_path, wait=10) == port
    finally:
        srv and srv[0].shutdown()


def test_old_dead_port_file_does_not_wait(tmp_path):
    (tmp_path / "port").write_text(str(launcher.free_port()))
    old = time.time() - 3600
    os.utime(tmp_path / "port", (old, old))
    t0 = time.time()
    assert launcher.running_port(tmp_path, wait=10) is None
    assert time.time() - t0 < 5


# --- 6: other Latin-script languages get the warning
def test_german_is_unsupported():
    assert detect_language(GERMAN) == ("en", False)


def test_longer_english_still_supported():
    t = ("I think the school is an important place for children and teenagers. They learn to read, "
         "write and count there, and also how to get along with other people. Many students spend "
         "more time there than at home, so the atmosphere really matters to them.")
    assert detect_language(t) == ("en", True)


# --- 9: Russian dialogue and Ukrainian capitals split into sentences
def test_russian_dialogue_splits():
    s = split_sentences("Она сказала: «Нет.» Мы замолчали. «Почему?» — спросил он.")
    assert len(s) >= 3


def test_ukrainian_capitals_split():
    assert len(split_sentences("Це було давно. Є багато причин. Інші не погодились.")) == 3
