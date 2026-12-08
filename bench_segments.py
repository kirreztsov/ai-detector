"""Tune and measure sentence-level precision on mixed human/AI documents.

Builds documents from paragraphs NOT used in calibration (fresh human essays,
unused HC3 answers, fresh LLM paragraphs), with known human/AI labels per
paragraph. Tunes the sentence settings on half of the documents and reports
accuracy on the other half (so the reported number is not tuned on itself).

Usage: .venv/bin/python bench_segments.py            # tune + write calibration.json
       .venv/bin/python bench_segments.py --report   # only report current settings
"""
from __future__ import annotations

import itertools
import json
import random
import re
import sys
import time
from dataclasses import replace

from calibrate import D, load as load_calibration_set
from detector import CALIB_PATH, Calibration, Detector, Sentence, label_sentences, sentence_windows, split_sentences

random.seed(11)
N_DOCS = 80
CONFIGS = [(c, pa) for c in (30, 60, 100) for pa in (False, True)]


def words(t):
    return len(t.split())


def clip(t, n=170):
    """one paragraph (no internal line breaks), cut to <= n words at a sentence end"""
    t = re.sub(r"\s*\n\s*", " ", t).strip()
    if words(t) <= n:
        return t
    out = ""
    for s in re.split(r"(?<=[.!?])\s+", t):
        if words(out + " " + s) > n:
            break
        out = (out + " " + s).strip()
    return out or " ".join(t.split()[:n])


def pools():
    used = {t for _, t in sum(load_calibration_set(), [])}
    human, ai = [], []
    for r in json.loads((D / "ivypanda_test.json").read_text())["rows"]:
        for p in re.split(r"\n\s*\n", r["row"]["TEXT"]):
            p = p.strip()
            if 45 <= words(p) <= 220 and not re.match(r"^(\d|Table of|References|Works Cited)", p):
                human.append(clip(p))
    for f in ["open_qa", "wiki_csai", "finance", "reddit_eli5"]:
        for line in (D / f"{f}.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            human += [clip(x) for x in r["human_answers"] if 45 <= words(x) and x not in used][:1]
            ai += [clip(x) for x in r["chatgpt_answers"] if 45 <= words(x) and x not in used][:1]
    ai += [clip(x) for x in json.loads((D / "ai_paragraphs_test.json").read_text())]
    random.shuffle(human); random.shuffle(ai)
    return human, ai


def make_docs(human, ai):
    docs, hi, ai_i = [], 0, 0
    for n in range(N_DOCS):
        kind = n % 8  # 0-1 all human, 2 all AI, rest mixed
        k = random.randint(3, 6)
        labels = [0] * k if kind < 2 else [1] * k if kind == 2 else [int(random.random() < 0.45) for _ in range(k)]
        if kind >= 3 and len(set(labels)) == 1:
            labels[random.randrange(k)] ^= 1
        paras = []
        for y in labels:
            if y:
                paras.append(ai[ai_i % len(ai)]); ai_i += 1
            else:
                paras.append(human[hi % len(human)]); hi += 1
        docs.append({"paras": paras, "labels": labels, "kind": "human" if kind < 2 else "ai" if kind == 2 else "mixed"})
    return docs


def featurize(det: Detector, docs):
    t0 = time.time()
    for n, d in enumerate(docs):
        text = "\n\n".join(d["paras"])
        sents = split_sentences(text)
        toks = det.binoculars_tokens(text)
        det.assign_bino(sents, toks)
        paras = det.paragraphs(sents)
        pclf = dict(zip(paras, det.classify(list(paras.values()))))
        pbino = det.paragraph_bino(sents, toks)
        d["sents"] = [{"words": s.words, "para": s.para, "bino": s.bino, "y": d["labels"][s.para]} for s in sents]
        d["para"] = {str(k): [pclf[k], pbino.get(k)] for k in pclf}
        d["clf"] = {}
        for c, pa in CONFIGS:
            d["clf"][f"{c}|{pa}"] = det.classify(sentence_windows(sents, c, pa), batch=16)
        if n % 10 == 0:
            print(f"  doc {n}/{len(docs)} {time.time() - t0:.0f}s", flush=True)


def evaluate(docs, cal: Calibration):
    err = tot = 0.0
    human_flags = human_docs = 0
    mae = []
    val = {"ai": 1.0, "mixed": 0.5, "human": 0.0}
    for d in docs:
        sents = [Sentence("", 0, 0, s["words"], clf=p, bino=s["bino"], para=s["para"])
                 for s, p in zip(d["sents"], d["clf"][f"{cal.context_words}|{cal.para_aware}"])]
        para_prob = {int(k): cal.combine(v[0], v[1]) for k, v in d["para"].items()}
        label_sentences(sents, para_prob, cal)
        w_all = sum(s.words for s in sents) or 1
        for s, t in zip(sents, d["sents"]):
            err += s.words * abs(val[s.label] - t["y"]); tot += s.words
        pred = sum(s.words * val[s.label] for s in sents) / w_all
        truth = sum(t["words"] * t["y"] for t in d["sents"]) / w_all
        mae.append(abs(pred - truth))
        if d["kind"] == "human":
            human_docs += 1
            human_flags += pred >= 0.20
    acc = 1 - err / tot
    fpr = human_flags / max(human_docs, 1)
    return {"word_accuracy": acc, "human_docs_flagged": fpr, "pct_error": sum(mae) / len(mae),
            "objective": acc - 0.5 * fpr}


def main():
    cache = D / "bench_features.json"
    if cache.exists():
        docs = json.loads(cache.read_text())
    else:
        human, ai = pools()
        print(f"pools: {len(human)} human paragraphs, {len(ai)} AI paragraphs", flush=True)
        docs = make_docs(human, ai)
        featurize(Detector(), docs)
        cache.write_text(json.dumps(docs))
    tune, test = docs[0::2], docs[1::2]
    cur = Calibration.load()
    base = replace(cur, context_words=60, para_aware=False, para_blend=0.0, smooth=0.4,
                   sent_ai_threshold=cur.ai_threshold, sent_mixed_threshold=cur.mixed_threshold)

    def show(tag, r):
        print(f"{tag:10s} word accuracy {r['word_accuracy']:.1%} | human docs flagged "
              f"{r['human_docs_flagged']:.0%} | AI-% error ±{100 * r['pct_error']:.1f} pts")

    show("original", evaluate(test, base))
    show("current", evaluate(test, cur))
    if "--report" in sys.argv:
        return

    best, best_r = None, None
    for (c, pa), blend, sm, thr, gap in itertools.product(
            CONFIGS, (0, .25, .5, .75), (0, .2, .4), [x / 100 for x in range(35, 90, 5)], (.15, .25)):
        cal = replace(cur, context_words=c, para_aware=pa, para_blend=blend, smooth=sm,
                      sent_ai_threshold=thr, sent_mixed_threshold=max(0.05, thr - gap))
        r = evaluate(tune, cal)
        if best_r is None or r["objective"] > best_r["objective"]:
            best, best_r = cal, r
    print(f"best: context={best.context_words} para_aware={best.para_aware} para_blend={best.para_blend} "
          f"smooth={best.smooth} ai>={best.sent_ai_threshold} mixed>={best.sent_mixed_threshold:.2f}")
    r = evaluate(test, best)
    show("tuned", r)

    d = json.loads(CALIB_PATH.read_text())
    d.update({k: getattr(best, k) for k in ("context_words", "para_aware", "para_blend", "smooth",
                                             "sent_ai_threshold", "sent_mixed_threshold")})
    d["segment_notes"] = {"held_out_word_accuracy": round(r["word_accuracy"], 4),
                          "held_out_human_docs_flagged": r["human_docs_flagged"],
                          "held_out_pct_error": round(r["pct_error"], 4),
                          "docs": len(docs), "date": time.strftime("%Y-%m-%d")}
    CALIB_PATH.write_text(json.dumps(d, indent=2))
    print("wrote", CALIB_PATH)


if __name__ == "__main__":
    main()
