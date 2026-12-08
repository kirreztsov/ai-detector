import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lang import detect_language  # noqa: E402


def test_russian():
    assert detect_language("Привет, это обычный текст о погоде и о жизни.") == ("ru", True)


def test_english():
    assert detect_language("This is an ordinary English sentence about the weather.") == ("en", True)


def test_ukrainian_goes_to_russian_pipeline_with_warning():
    assert detect_language("Привіт, це український текст і їжак, який їсть яблука.") == ("ru", False)


def test_chinese_unsupported_falls_back_to_english():
    assert detect_language("这是中文文本，没有拉丁字母。") == ("en", False)


def test_russian_with_some_english_words():
    text = ("Вчера я прочитал статью про machine learning и нейросети. "
            "Автор пишет, что модели вроде GPT меняют работу журналистов.")
    assert detect_language(text) == ("ru", True)


def test_english_with_a_russian_quote():
    text = ("The article quotes a Russian proverb, «без труда не выловишь рыбку из пруда», "
            "and then explains at length why hard work matters for students today.")
    assert detect_language(text) == ("en", True)


def test_empty_text():
    assert detect_language("") == ("en", True)
