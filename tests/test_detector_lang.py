import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detector import Calibration, _normalize_ru  # noqa: E402


def _write(tmp_path, d):
    p = tmp_path / "calibration.json"
    p.write_text(json.dumps(d))
    return p


def test_english_load_unchanged(tmp_path):
    p = _write(tmp_path, {"a": 1.5, "b": -3.0, "c": 2.0, "ru": {"a": 9.0}})
    cal = Calibration.load("en", path=p)
    assert (cal.a, cal.b, cal.c) == (1.5, -3.0, 2.0)


def test_russian_section_used(tmp_path):
    p = _write(tmp_path, {"a": 1.5, "ru": {"a": 9.0, "b": -1.0, "c": 0.5, "sentence_mode": "paragraph"}})
    cal = Calibration.load("ru", path=p)
    assert (cal.a, cal.b, cal.c) == (9.0, -1.0, 0.5)
    assert cal.sentence_mode == "paragraph"


def test_russian_never_falls_back_to_english(tmp_path):
    p = _write(tmp_path, {"a": 1.5, "b": -3.0, "c": 2.0})
    with pytest.raises(KeyError, match="no Russian calibration"):
        Calibration.load("ru", path=p)


def test_normalize_ru():
    assert _normalize_ru("«Ёлка» — это​ ёж…") == '"Елка" - это еж...'
