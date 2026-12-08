"""Which checker a text needs: English or Russian.

Counts letters, not words: a Russian essay that mentions "machine learning" is still
Russian, an English essay quoting a Russian proverb is still English.
"""
from __future__ import annotations

import re

_LATIN = re.compile(r"[A-Za-z]")
_CYRILLIC = re.compile(r"[Ѐ-ӿ]")
# letters other Cyrillic languages use and Russian doesn't (Ukrainian, Belarusian,
# Kazakh, Serbian, Macedonian...). Their texts go to the Russian checker (closest)
# but with an "unsupported language" warning.
_NON_RUSSIAN = re.compile(r"[іїєґўәңұүөһјљњћђџІЇЄҐЎӘҢҰҮӨҺЈЉЊЋЂЏ]")
_LETTER = re.compile(r"[^\W\d_]")
_DIACRITIC = re.compile(r"[À-ÖØ-öø-ÿĀ-ſ]")   # é ü ß ñ ą ł ř ... : Latin letters English doesn't use
_EN_WORDS = frozenset("""the and of to a in is that it for was on are with as i be this have they you
not but at by from or we he she his her their there an my so do more than also how what all can will
would which about people them if has had were been our its your when one who""".split())


def detect_language(text: str) -> tuple[str, bool]:
    """-> ("en" | "ru", supported). Unsupported texts still get a pipeline:
    other Cyrillic languages the Russian one, everything else the English one."""
    letters = len(_LETTER.findall(text))
    if not letters:
        return "en", True
    lat = len(_LATIN.findall(text))
    cyr = len(_CYRILLIC.findall(text))
    if lat + cyr < 0.5 * letters:
        return "en", False
    if cyr >= lat:
        foreign = len(_NON_RUSSIAN.findall(text))
        return "ru", foreign <= 0.003 * cyr
    # mostly Latin letters: English, or German / French / Spanish ... (scored by the English
    # checker, but flagged as unsupported)
    words = re.findall(r"[^\W\d_]+", text.lower())
    if len(_DIACRITIC.findall(text)) > 0.01 * letters:
        return "en", False
    if len(words) >= 20 and sum(w in _EN_WORDS for w in words) < 0.08 * len(words):
        return "en", False
    return "en", True
