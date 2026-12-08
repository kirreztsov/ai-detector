"""Writing tips: what makes a text read as machine-written, and what to change.

Pure text analysis (no models): stock AI phrases, uniform sentence rhythm,
transition-word overuse, lists of three, lack of concrete detail and personal
voice. Returns tips plus phrase positions the UI underlines.

Two languages of text (English, Russian: different phrase lists and patterns) and two
interface languages (tip text in English or Russian).
"""
from __future__ import annotations

import re
import statistics

# phrase -> plainer alternative / what to do instead
PHRASES = {
    r"\bdelve[sd]? into\b": "look at / dig into, or just state the point",
    r"\bplays? an? (?:crucial|vital|pivotal|key|significant|important) role\b": "say what it actually does",
    r"\b(?:a )?testament to\b": "shows / proves",
    r"\bin today'?s (?:fast-paced |modern |digital |ever-changing )?(?:world|society|age)\b": "cut it, or name the actual time/place",
    r"\bever-(?:evolving|changing)\b": "changing (or cut)",
    r"\bit is (?:important|worth|essential|crucial) to (?:note|mention|remember|recognize|acknowledge) that\b": "cut it and just say the thing",
    r"\bin conclusion\b": "end with your own final thought instead of announcing it",
    r"\bin summary\b": "cut it",
    r"\bto sum up\b": "cut it",
    r"\bultimately\b": "cut it or use a more specific word",
    r"\bfurthermore\b": "also / and / start a new sentence",
    r"\bmoreover\b": "also / and / cut",
    r"\badditionally\b": "also / cut",
    r"\bnevertheless\b": "but / still",
    r"\bthus\b": "so",
    r"\bhence\b": "so",
    r"\bnumerous\b": "many / a number (better: the actual number)",
    r"\ba (?:wide|broad|diverse) (?:range|array|variety) of\b": "many / name two examples",
    r"\bmultifaceted\b": "complex / name the facets",
    r"\bunderscores?\b": "shows",
    r"\bhighlights? the importance of\b": "shows why X matters (say why)",
    r"\bserves? as an? \b": "is a",
    r"\bfoster(?:s|ing|ed)?\b": "build / encourage",
    r"\benhanc(?:e|es|ing|ed)\b": "improve / boost",
    r"\bleverag(?:e|es|ing|ed)\b": "use",
    r"\butiliz(?:e|es|ing|ed)\b": "use",
    r"\bfacilitat(?:e|es|ing|ed)\b": "help / make easier",
    r"\bnavigat(?:e|es|ing) (?:the )?(?:complexities|challenges|world)\b": "deal with",
    r"\btapestry\b": "mix / cut the metaphor",
    r"\brealm\b": "area / field",
    r"\blandscape\b": "situation / field (or cut)",
    r"\bpivotal\b": "key / turning-point (or cut)",
    r"\bprofound(?:ly)?\b": "big / deep, or show the effect",
    r"\bunprecedented\b": "new / never-before (only if literally true)",
    r"\bseamless(?:ly)?\b": "smooth / cut",
    r"\brobust\b": "strong",
    r"\bcomprehensive\b": "full / complete",
    r"\bshowcas(?:e|es|ing|ed)\b": "show",
    r"\bcrucial\b": "important / key (or show why)",
    r"\bvital\b": "needed / important",
    r"\bsignificant(?:ly)?\b": "big / a lot / give the number",
    r"\bnot only\b[^.]{0,80}\bbut also\b": "split into two plain statements",
    r"\bwhether it'?s\b": "rephrase directly",
    r"\bon the other hand\b": "but",
    r"\bin addition\b": "also",
    r"\bas a result\b": "so",
    r"\boverall\b": "cut, or say what exactly",
    r"\bembark(?:s|ed|ing)? on\b": "start",
    r"\bjourney\b": "process / experience (if not a literal trip)",
}

# Russian: канцелярит and the stock phrases chatbots lean on, with plainer options
PHRASES_RU = {
    r"\b(?:важно|стоит|следует|необходимо) (?:отметить|подчеркнуть|понимать|учитывать|помнить|упомянуть)(?:,)? что\b": "уберите и просто скажите мысль",
    r"\b(?:стоит|следует) (?:отметить|подчеркнуть)\b": "уберите",
    r"\bв (?:современном|сегодняшнем|нашем быстро меняющемся) (?:мире|обществе)\b": "уберите или назовите конкретное время и место",
    r"\bв наше время\b": "уберите или скажите конкретно когда",
    r"\bна сегодняшний день\b": "сейчас",
    r"\bигра(?:ет|ют|л|ла|ли) (?:ключевую|важную|решающую|значительную|огромную|важнейшую|центральную) роль\b": "скажите, что именно это делает",
    r"\bявля(?:ется|ются) неотъемлемой частью\b": "входит в / нужен для",
    r"\bне только\b[^.]{0,80}\bно и\b": "разбейте на два простых утверждения",
    r"\bтаким образом\b": "значит / так что, или уберите",
    r"\bв заключение\b": "закончите своей мыслью, не объявляя вывод",
    r"\bподводя итог(?:и)?\b": "уберите",
    r"\bрезюмируя\b": "уберите",
    r"\bкроме того\b": "ещё / и, или уберите",
    r"\bболее того\b": "и / уберите",
    r"\bпомимо этого\b": "ещё / уберите",
    r"\bтем не менее\b": "но / всё же",
    r"\bвместе с тем\b": "но / при этом",
    r"\bследовательно\b": "поэтому / значит",
    r"\bв свою очередь\b": "уберите",
    r"\bданн(?:ый|ая|ое|ые|ого|ой|ом|ым|ую|ых)\b": "этот / эта / это",
    r"\bспособству(?:ет|ют|ющ\w*)\b": "помогает",
    r"\bосуществля(?:ть|ет|ют|ется|ются)\b": "делать / проводить",
    r"\bшироки(?:й|м|е) (?:спектр|круг|выбор)\w*\b": "много / назовите два примера",
    r"\bмногогранн\w*\b": "сложный / назовите стороны",
    r"\bзначительн\w*\b": "большой / дайте число",
    r"\bсущественн\w*\b": "большой / дайте число",
    r"\bподч[её]ркива(?:ет|ют)\b": "показывает",
    r"\bпозволя(?:ет|ют)\b": "даёт / помогает",
    r"\bобеспечива(?:ет|ют|ть)\b": "даёт",
    r"\bуникальн\w*\b": "особый / уберите",
    r"\bключев(?:ой|ая|ое|ые|ого|ую|ым|ых)\b": "главный",
    r"\bнеоценим\w*\b": "покажите эффект на примере",
    r"\bв рамках\b": "в / при",
    r"\bс точки зрения\b": "для / по мнению",
    r"\bв первую очередь\b": "сначала / уберите",
    r"\bв контексте\b": "в / при",
    r"\bкомплексн\w*\b": "полный / назовите части",
    r"\bоптимальн\w*\b": "лучший / подходящий",
    r"\bдинамично развивающ\w*\b": "быстро растущий / уберите",
    r"\bогромн\w* значени\w*\b": "покажите, почему это важно",
    r"\b(?:безусловно|несомненно|вне всякого сомнения)\b": "уберите или докажите",
    r"\bглубок\w* понимани\w*\b": "уберите / скажите, что именно понятно",
    r"\bраскры(?:ть|вать|вает) (?:свой |их |его |её )?потенциал\b": "развивать",
    r"\bв целом\b": "уберите или скажите, что именно",
    r"\bпо сути\b": "уберите",
    r"\bэффективн\w*\b": "назовите результат",
}

_RX = {lang: [(re.compile(p, re.I), s) for p, s in d.items()]
       for lang, d in (("en", PHRASES), ("ru", PHRASES_RU))}

_TRANSITIONS = {
    "en": re.compile(r"^(?:however|furthermore|moreover|additionally|in addition|consequently|"
                     r"therefore|thus|overall|ultimately|in conclusion|similarly|meanwhile|"
                     r"nevertheless|as a result|on the other hand)\b", re.I),
    "ru": re.compile(r"^(?:однако|кроме того|более того|помимо этого|также|таким образом|"
                     r"следовательно|в заключение|в целом|тем не менее|вместе с тем|в итоге|"
                     r"итак|подводя итог|наконец|во-первых|во-вторых|в-третьих)\b", re.I),
}
_WRAPUP = {
    "en": re.compile(r"^(?:in conclusion|overall|ultimately|in summary|to sum up)\b", re.I),
    "ru": re.compile(r"^(?:в заключение|в целом|таким образом|подводя итог|в итоге|итак|резюмируя)\b", re.I),
}
_TRIPLET = {
    "en": re.compile(r"\b[\w-]+(?: [\w-]+){0,2}, [\w-]+(?: [\w-]+){0,2},? and [\w-]+", re.I),
    "ru": re.compile(r"\b[\w-]+(?: [\w-]+){0,2}, [\w-]+(?: [\w-]+){0,2},? и [\w-]+", re.I),
}
_FIRST_PERSON = {
    "en": re.compile(r"\b(?:I|I'm|I've|I'd|me|my|mine|we|our|us)\b"),
    "ru": re.compile(r"\b(?:я|мне|меня|мной|мой|моя|моё|мое|мои|моих|мы|нам|нас|нами|наш|наша|наше|наши)\b", re.I),
}
_SPECIFIC = {
    "en": re.compile(r"\b\d[\d,.%]*\b|\"[^\"]{3,}\"|“[^”]{3,}”|\b[A-Z][a-z]+ [A-Z][a-z]+\b"),
    "ru": re.compile(r"\b\d[\d,.%]*\b|\"[^\"]{3,}\"|«[^»]{3,}»|“[^”]{3,}”|\b[А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+\b"),
}
_CONTRACTION = re.compile(r"\b\w+'(?:s|t|re|ve|ll|d|m)\b", re.I)
_WORD = {"en": re.compile(r"[A-Za-z']+"), "ru": re.compile(r"[^\W\d_]+")}

# tip text in the interface language
T = {
    "en": {
        "phrases_title": "Replace {n} stock phrase{s}",
        "phrases_detail": "These words show up far more in AI text than in student writing. "
                          "Use plainer words or say the specific thing. {examples}.",
        "rhythm_title": "Vary your sentence length",
        "rhythm_detail": "Most sentences are about {mean} words long (variation {cv:.2f}; human writing "
                         "is usually above 0.45). Mix in some short, punchy sentences and the occasional "
                         "long one. Right now {short} of {total} sentences are short.",
        "transitions_title": "{n} sentences start with a transition word",
        "transitions_detail": "Starting sentence after sentence with However / Furthermore / Moreover / "
                              "Additionally is a strong AI pattern. Drop most of them; the ideas usually "
                              "connect fine without them.",
        "transitions_detail_ru": "Starting sentence after sentence with «Кроме того» / «Более того» / "
                                 "«Таким образом» / «Однако» is a strong AI pattern. Drop most of them; the "
                                 "ideas usually connect fine without them.",
        "triplets_title": "{n} lists of three",
        "triplets_detail": "“X, Y, and Z” lists everywhere read as generated. Keep the one that matters "
                           "most, or give one example in detail instead.",
        "specifics_title": "Add specific details",
        "specifics_detail": "The text stays general. Add real names, dates, numbers, quotes from your "
                            "sources, or an example from class or your own experience. Specifics are the "
                            "hardest thing for AI to fake and make writing stronger anyway.",
        "voice_title": "Let your own voice in",
        "voice_detail": "No first person and no contractions anywhere. If the assignment allows it, say "
                        "what you think and why, in your own words. Otherwise keep it formal but add your "
                        "own reasoning, not just general statements.",
        "voice_detail_ru": "No first person anywhere. If the assignment allows it, say what you think and "
                           "why, in your own words. Otherwise keep it formal but add your own reasoning, "
                           "not just general statements.",
        "wrapup_title": "Rewrite the summary sentence{s}",
        "wrapup_detail": "Sentences that open with In conclusion / Overall / Ultimately and restate "
                         "everything are typical AI endings. End on your own final point, question or "
                         "consequence instead.",
        "flagged_title": "Rewrite the {n} highlighted sentence{s} in your own words",
        "flagged_detail": "The detector is most confident about these. Swapping single words rarely "
                          "changes the score: rework the sentence around your own point, example or wording.",
    },
    "ru": {
        "phrases_title": "Замените шаблонные фразы: {n}",
        "phrases_detail": "Эти слова встречаются в тексте нейросетей намного чаще, чем у людей. "
                          "Пишите проще или говорите конкретно. {examples}.",
        "rhythm_title": "Сделайте предложения разной длины",
        "rhythm_detail": "Большинство предложений примерно по {mean} слов (разброс {cv:.2f}; у людей "
                         "обычно больше 0.45). Добавьте короткие, рубленые фразы и иногда длинные. "
                         "Сейчас коротких предложений {short} из {total}.",
        "transitions_title": "Предложений, начинающихся со связки: {n}",
        "transitions_detail": "Когда предложение за предложением начинается с However / Furthermore / "
                              "Moreover, это сильный признак текста нейросети. Уберите большинство: мысли "
                              "обычно и так связаны.",
        "transitions_detail_ru": "Когда предложение за предложением начинается с «Кроме того», «Более того», "
                                 "«Таким образом», «Однако», это сильный признак текста нейросети. Уберите "
                                 "большинство: мысли обычно и так связаны.",
        "triplets_title": "Перечислений из трёх: {n}",
        "triplets_detail": "Перечисления «X, Y и Z» повсюду выглядят сгенерированными. Оставьте главное "
                           "или разберите один пример подробно.",
        "specifics_title": "Добавьте конкретику",
        "specifics_detail": "Текст слишком общий. Добавьте имена, даты, числа, цитаты из источников или "
                            "пример из жизни или с урока. Конкретику нейросети подделывают хуже всего, и "
                            "текст от неё становится сильнее.",
        "voice_title": "Добавьте свой голос",
        "voice_detail": "Нигде нет первого лица и сокращений (I'm, don't). Если задание позволяет, скажите, "
                        "что думаете вы и почему, своими словами. Иначе оставьте формальный стиль, но "
                        "добавьте свои рассуждения, а не только общие утверждения.",
        "voice_detail_ru": "Нигде нет первого лица (я, мы, мой). Если задание позволяет, скажите, что "
                           "думаете вы и почему, своими словами. Иначе оставьте формальный стиль, но "
                           "добавьте свои рассуждения, а не только общие утверждения.",
        "wrapup_title": "Перепишите итоговые предложения",
        "wrapup_detail": "Предложения, которые начинаются с «В заключение», «В целом», «Таким образом» и "
                         "пересказывают всё сказанное, типичны для нейросетей. Закончите своей мыслью, "
                         "вопросом или следствием.",
        "flagged_title": "Перепишите своими словами выделенные предложения: {n}",
        "flagged_detail": "В них детектор уверен больше всего. Замена отдельных слов почти не меняет оценку: "
                          "перестройте предложение вокруг своей мысли, примера или формулировки.",
    },
}


def count_phrases(text: str, lang: str = "en") -> int:
    """number of stock AI phrases in a piece of text (a feature of the sentence model)"""
    return sum(len(rx.findall(text)) for rx, _ in _RX.get(lang, _RX["en"]))


def analyze_style(text: str, sentences: list[tuple[int, int, str]], ai_flags: list[bool] | None = None,
                  lang: str = "en", ui_lang: str = "en") -> dict:
    """sentences: (start, end, text) in reading order. ai_flags: detector label per sentence.
    lang: language of the text (which patterns); ui_lang: language of the tip text."""
    lang = lang if lang in _RX else "en"
    tr = T.get(ui_lang, T["en"])
    plural = (lambda n: "s" if n != 1 else "") if ui_lang != "ru" else (lambda n: "")
    words = _WORD[lang].findall(text)
    n_words = max(len(words), 1)
    tips = []
    phrases = []

    # 1) stock phrases
    for rx, sug in _RX[lang]:
        for m in rx.finditer(text):
            phrases.append({"start": m.start(), "end": m.end(), "phrase": m.group(0), "suggestion": sug})
    phrases.sort(key=lambda p: p["start"])
    dedup, last = [], -1
    for p in phrases:  # drop overlaps
        if p["start"] >= last:
            dedup.append(p); last = p["end"]
    phrases = dedup
    if phrases:
        top = {}
        for p in phrases:
            top.setdefault(p["phrase"].lower(), p["suggestion"])
        examples = "; ".join(f"“{k}” → {v}" for k, v in list(top.items())[:4])
        tips.append({"id": "phrases", "severity": "high" if len(phrases) * 100 / n_words > 1.5 else "medium",
                     "title": tr["phrases_title"].format(n=len(phrases), s=plural(len(phrases))),
                     "detail": tr["phrases_detail"].format(examples=examples),
                     "count": len(phrases)})

    # 2) sentence rhythm
    lens = [len(t.split()) for _, _, t in sentences if len(t.split()) >= 3]
    if len(lens) >= 5:
        mean = statistics.mean(lens)
        cv = statistics.pstdev(lens) / mean if mean else 0
        short = sum(l <= 8 for l in lens)
        if cv < 0.38:
            tips.append({"id": "rhythm", "severity": "high" if cv < 0.28 else "medium",
                         "title": tr["rhythm_title"],
                         "detail": tr["rhythm_detail"].format(mean=round(mean), cv=cv, short=short, total=len(lens)),
                         "count": len(lens)})

    # 3) transition openers
    openers = [t for _, _, t in sentences if _TRANSITIONS[lang].match(t.strip())]
    if len(sentences) >= 4 and len(openers) / len(sentences) > 0.15:
        tips.append({"id": "transitions", "severity": "medium",
                     "title": tr["transitions_title"].format(n=len(openers)),
                     "detail": tr["transitions_detail_ru" if lang == "ru" else "transitions_detail"],
                     "count": len(openers)})

    # 4) lists of three
    triplets = _TRIPLET[lang].findall(text)
    if len(triplets) >= 3 and len(triplets) * 100 / n_words > 0.8:
        tips.append({"id": "triplets", "severity": "low",
                     "title": tr["triplets_title"].format(n=len(triplets)),
                     "detail": tr["triplets_detail"],
                     "count": len(triplets)})

    # 5) concrete detail
    specifics = len(_SPECIFIC[lang].findall(text))
    if n_words >= 120 and specifics * 100 / n_words < 1.0:
        tips.append({"id": "specifics", "severity": "medium",
                     "title": tr["specifics_title"], "detail": tr["specifics_detail"],
                     "count": specifics})

    # 6) voice (contractions only exist in English)
    fp = len(_FIRST_PERSON[lang].findall(text))
    contractions = len(_CONTRACTION.findall(text)) if lang == "en" else 0
    if n_words >= 150 and fp == 0 and contractions == 0:
        tips.append({"id": "voice", "severity": "low",
                     "title": tr["voice_title"],
                     "detail": tr["voice_detail_ru" if lang == "ru" else "voice_detail"],
                     "count": 0})

    # 7) generic wrap-up sentences
    wraps = [t for _, _, t in sentences if _WRAPUP[lang].match(t.strip())]
    if wraps:
        tips.append({"id": "wrapup", "severity": "low",
                     "title": tr["wrapup_title"].format(s=plural(len(wraps))),
                     "detail": tr["wrapup_detail"],
                     "count": len(wraps)})

    if ai_flags and any(ai_flags):
        n = sum(ai_flags)
        tips.insert(0, {"id": "flagged", "severity": "high",
                        "title": tr["flagged_title"].format(n=n, s=plural(n)),
                        "detail": tr["flagged_detail"],
                        "count": n})

    order = {"high": 0, "medium": 1, "low": 2}
    tips.sort(key=lambda t: order[t["severity"]])
    return {"tips": tips, "phrases": phrases}
