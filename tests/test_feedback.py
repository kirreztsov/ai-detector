import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detector import split_sentences  # noqa: E402
from feedback import analyze_style, count_phrases  # noqa: E402

RU = ("Важно отметить, что образование играет ключевую роль в современном мире. "
      "Кроме того, оно способствует развитию личности. Таким образом, данный вопрос "
      "является неотъемлемой частью общественной жизни. Более того, широкий спектр "
      "возможностей открывается перед молодыми людьми. В заключение следует подчеркнуть, "
      "что образование не только развивает человека, но и формирует общество.")
EN = ("It is important to note that education plays a crucial role in today's world. "
      "Furthermore, it fosters personal growth. Moreover, a wide range of opportunities "
      "opens up for young people. In conclusion, education is a testament to progress.")


def _sents(text):
    return [(s.start, s.end, s.text) for s in split_sentences(text)]


def test_russian_phrases_found():
    assert count_phrases(RU, "ru") >= 8
    assert count_phrases(RU, "en") == 0


def test_russian_tips_in_russian_interface():
    fb = analyze_style(RU, _sents(RU), [True] * 5, lang="ru", ui_lang="ru")
    ids = [t["id"] for t in fb["tips"]]
    assert "phrases" in ids and "transitions" in ids and "flagged" in ids
    for t in fb["tips"]:
        assert re.search("[а-яА-Я]", t["title"]), t["title"]
    sugg = [p["suggestion"] for p in fb["phrases"]]
    assert all(re.search("[а-яА-Я]", s) for s in sugg)


def test_russian_text_english_interface():
    fb = analyze_style(RU, _sents(RU), None, lang="ru", ui_lang="en")
    t = next(t for t in fb["tips"] if t["id"] == "phrases")
    assert not re.search("[а-яА-Я]", t["title"])


def test_english_unchanged():
    fb = analyze_style(EN, _sents(EN), None)
    t = next(t for t in fb["tips"] if t["id"] == "phrases")
    assert t["title"].startswith("Replace ")
    assert count_phrases(EN) == count_phrases(EN, "en") >= 6


def test_no_contraction_logic_for_russian():
    long_ru = " ".join([RU] * 4)  # voice tip needs 150+ words
    fb = analyze_style(long_ru, _sents(long_ru), None, lang="ru", ui_lang="ru")
    assert "voice" in [t["id"] for t in fb["tips"]]  # no first person in RU → voice tip, no crash
