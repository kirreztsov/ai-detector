"""Find single AI sentences hidden inside human paragraphs.

Benchmark: real human answers (HC3 finance + reddit_eli5, not used in calibration)
and human essay paragraphs, with 1-2 ChatGPT sentences *answering the same
question* inserted at random positions; plus the reverse (a human sentence inside
an AI paragraph), whole-paragraph mixes, fully human and fully AI documents.
Labels are per sentence.

Trains the per-sentence model (logistic regression over detector.SENT_FEATURES)
on half the documents and reports on the other half, against the previous method.
Writes it to calibration.json only if the held-out half improves.

Usage: .venv/bin/python bench_embedded.py
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import replace

import torch

from calibrate import D, load as load_calibration_set
from detector import (CALIB_PATH, SENT_FEATURES, Calibration, Detector, Sentence, label_sentences,
                      sentence_vector, split_sentences)

random.seed(23)
N_DOCS = 120
KINDS = ["embedded", "embedded", "embedded_rev", "embedded", "paragraphs",
         "human", "embedded", "human", "ai", "embedded"]


def clean(t):
    t = re.sub(r"\s*\n\s*", " ", t)
    t = re.sub(r"\s+([,.;:!?)])", r"\1", t)   # HC3 artefact: "word ," -> "word,"
    t = re.sub(r"([(])\s+", r"\1", t)
    return t.strip()


def sentences_of(t):
    return [s.text for s in split_sentences(t) if 6 <= s.words <= 60]


def pairs():
    """(human sentences, AI sentences) answering the same question"""
    used = {t for _, t in sum(load_calibration_set(), [])}
    out = []
    for f in ["finance", "reddit_eli5"]:
        for line in (D / f"{f}.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            hs = [h for h in r["human_answers"] if h not in used and 50 <= len(h.split()) <= 220]
            cs = [c for c in r["chatgpt_answers"] if c not in used]
            if hs and cs:
                h, c = sentences_of(clean(hs[0])), sentences_of(clean(cs[0]))
                if len(h) >= 3 and len(c) >= 3:
                    out.append((h, c))
    random.shuffle(out)
    return out


def essay_paras():
    out = []
    for r in json.loads((D / "ivypanda_test.json").read_text())["rows"]:
        for p in re.split(r"\n\s*\n", r["row"]["TEXT"]):
            p = clean(p)
            if 50 <= len(p.split()) <= 200 and not re.match(r"^(\d|Table of|References|Works Cited)", p):
                out.append(sentences_of(p))
    return [p for p in out if len(p) >= 3]


def make_docs():
    hc3 = pairs()
    essays = essay_paras()
    ai_paras = [sentences_of(clean(p)) for p in json.loads((D / "ai_paragraphs_test.json").read_text())]
    state = {"h": 0, "e": 0}

    def human_para():
        if random.random() < 0.5:
            state["h"] += 1
            h, c = hc3[state["h"] % len(hc3)]
            return [(s, 0) for s in h], c                   # donor: same-question AI sentences
        state["e"] += 1
        return [(s, 0) for s in essays[state["e"] % len(essays)]], None   # no same-topic AI text: left untouched

    def ai_para():
        if random.random() < 0.6:
            state["h"] += 1
            h, c = hc3[state["h"] % len(hc3)]
            return [(s, 1) for s in c], h
        return [(s, 1) for s in random.choice(ai_paras)], None

    def embed(para, donor, y):
        if not donor:
            return para
        k = 1 if random.random() < 0.6 else 2
        for s in random.sample(donor, min(k, len(donor))):
            para.insert(random.randint(1, len(para)), (s, y))   # never as the very first sentence
        return para

    docs = []
    for n in range(N_DOCS):
        kind = KINDS[n % len(KINDS)]
        paras = []
        for j in range(random.randint(2, 5)):
            if kind == "human":
                paras.append(human_para()[0])
            elif kind == "ai":
                paras.append(ai_para()[0])
            elif kind == "paragraphs":
                paras.append(ai_para()[0] if random.random() < 0.45 else human_para()[0])
            elif kind == "embedded":
                p, donor = human_para()
                paras.append(embed(p, donor, 1) if (j == 0 or random.random() < 0.6) else p)
            else:  # embedded_rev: a human sentence inside AI paragraphs
                p, donor = ai_para()
                paras.append(embed(p, donor, 0) if random.random() < 0.7 else p)
        docs.append({"kind": kind, "paras": paras})
    return docs


def make_essay_docs():
    """Real student-essay paragraphs with on-topic AI sentences inserted
    (embed_human_paras.json + embed_ai_sentences.json), plus an untouched
    paragraph from another essay for context."""
    paras = json.loads((D / "embed_human_paras.json").read_text())
    inserts = json.loads((D / "embed_ai_sentences.json").read_text())
    extra = essay_paras()
    rnd = random.Random(5)
    docs = []
    for i, (p, ins) in enumerate(zip(paras, inserts)):
        para = [(s, 0) for s in sentences_of(clean(p))]
        for s in rnd.sample(ins, 1 if rnd.random() < 0.6 else 2):
            para.insert(rnd.randint(1, len(para)), (s, 1))
        other = [(s, 0) for s in extra[(i * 7) % len(extra)]]
        docs.append({"kind": "essay_embedded", "paras": [para, other] if i % 2 else [other, para]})
    return docs


def featurize(det: Detector, docs, cal: Calibration):
    t0 = time.time()
    for n, d in enumerate(docs):
        text = "\n\n".join(" ".join(s for s, _ in p) for p in d["paras"])
        spans, pos = [], 0
        for p in d["paras"]:
            for s, y in p:
                a = text.index(s, pos); spans.append((a, a + len(s), y)); pos = a + len(s)
        sents = split_sentences(text)
        ys = [max(spans, key=lambda sp: min(s.end, sp[1]) - max(s.start, sp[0]))[2] for s in sents]
        toks = det.binoculars_tokens(text)
        det.assign_bino(sents, toks)
        det.score_sentences(sents, replace(cal, sent_model={"w": [], "b": 0}))
        paras = det.paragraphs(sents)
        pclf = dict(zip(paras, det.classify(list(paras.values()))))
        pbino = det.paragraph_bino(sents, toks)
        d["sents"] = [{"words": s.words, "para": s.para, "bino": s.bino, "clf": s.clf, "alone": s.clf_alone,
                       "win": s.clf_win, "loo": s.clf_loo, "phrases": s.phrases, "y": y,
                       "nll": s.nll, "top1": s.top1, "top10": s.top10}
                      for s, y in zip(sents, ys)]
        d["para"] = {str(k): [pclf[k], pbino.get(k)] for k in pclf}
        if n % 10 == 0:
            print(f"  doc {n}/{len(docs)} {time.time() - t0:.0f}s", flush=True)


def retoken(det: Detector, docs):
    """refresh only the language-model token signals on cached docs (classifier scores kept)"""
    for n, d in enumerate(docs):
        text = "\n\n".join(" ".join(s for s, _ in p) for p in d["paras"])
        sents = split_sentences(text)
        assert len(sents) == len(d["sents"])
        det.assign_bino(sents, det.binoculars_tokens(text))
        for s, c in zip(sents, d["sents"]):
            c.update(bino=s.bino, nll=s.nll, top1=s.top1, top10=s.top10)
        if n % 20 == 0:
            print(f"  retoken {n}/{len(docs)}", flush=True)


def rebuild(d):
    return [Sentence("", 0, 0, s["words"], clf=s["clf"], bino=s["bino"], para=s["para"],
                     clf_alone=s["alone"], clf_win=s["win"], clf_loo=s["loo"], phrases=s["phrases"],
                     nll=s.get("nll"), top1=s.get("top1"), top10=s.get("top10"))
            for s in d["sents"]]


def para_probs(d, cal):
    return {int(k): cal.combine(v[0], v[1]) for k, v in d["para"].items()}


def evaluate(docs, cal):
    val = {"ai": 1.0, "mixed": 0.5, "human": 0.0}
    err = tot = 0.0
    tp = fp = fn = 0            # hidden AI sentences ("embedded" docs)
    hflag = hdocs = 0
    for d in docs:
        sents = rebuild(d)
        label_sentences(sents, para_probs(d, cal), cal)
        for s, t in zip(sents, d["sents"]):
            err += s.words * abs(val[s.label] - t["y"]); tot += s.words
        if d["kind"] in ("embedded", "essay_embedded"):
            for s, t in zip(sents, d["sents"]):
                hit = s.label == "ai"
                tp += hit and t["y"] == 1; fp += hit and t["y"] == 0; fn += (not hit) and t["y"] == 1
        if d["kind"] == "human":
            hdocs += 1
            w = sum(s.words for s in sents)
            hflag += sum(s.words * val[s.label] for s in sents) / w >= 0.2
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    acc = 1 - err / tot
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    hf = hflag / max(hdocs, 1)
    return {"acc": acc, "prec": prec, "rec": rec, "f1": f1, "hfpr": hf, "objective": acc + 0.5 * f1 - 0.5 * hf}


def fit(docs, cal):
    X, Y = [], []
    for d in docs:
        sents = rebuild(d)
        pp = para_probs(d, cal)
        for i, t in enumerate(d["sents"]):
            X.append(sentence_vector(sents, i, pp)); Y.append(t["y"])
    X, Y = torch.tensor(X), torch.tensor(Y, dtype=torch.float32)
    pos = Y.mean()
    W = torch.where(Y == 1, 0.5 / pos, 0.5 / (1 - pos))       # class-balanced
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    Xs = (X - mu) / sd
    nets = []
    for seed in range(5):   # small ensemble: steadier than one net on ~1k sentences
        torch.manual_seed(seed)
        m = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
        opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=1e-3)
        for _ in range(1500):
            opt.zero_grad()
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(m(Xs).squeeze(-1), Y, reduction="none") * W).mean()
            loss.backward()
            opt.step()
        r = lambda t: [round(v, 5) for v in t.detach().flatten().tolist()]
        nets.append({"w1": [r(row) for row in m[0].weight], "b1": r(m[0].bias),
                     "w2": r(m[2].weight), "b2": round(m[2].bias.item(), 5)})
    return {"mu": [round(v, 5) for v in mu.tolist()], "sd": [round(v, 5) for v in sd.tolist()], "nets": nets}


def split(docs):
    """half/half within each document kind, so both halves have every kind"""
    tune, test, seen = [], [], {}
    for d in docs:
        k = seen[d["kind"]] = seen.get(d["kind"], 0) + 1
        (tune if k % 2 else test).append(d)
    return tune, test


def main():
    cur = Calibration.load()
    cache = D / "bench_embedded.json"
    if cache.exists():
        docs = json.loads(cache.read_text())
        if "nll" not in docs[0]["sents"][0]:
            retoken(Detector(use_binoculars=True), docs)
            cache.write_text(json.dumps(docs))
    else:
        docs = make_docs()
        featurize(Detector(), docs, cur)
        cache.write_text(json.dumps(docs))
    if not any(d["kind"] == "essay_embedded" for d in docs):
        essays = make_essay_docs()
        featurize(Detector(), essays, cur)
        docs += essays
        cache.write_text(json.dumps(docs))
    tune, test = split(docs)
    essay_test = [d for d in test if d["kind"] == "essay_embedded"]
    old = replace(cur, sent_model=None)

    def show(tag, r):
        print(f"{tag:7s} words right {r['acc']:.1%} | hidden AI sentences: found {r['rec']:.0%}, "
              f"precision {r['prec']:.0%} | human docs flagged {r['hfpr']:.0%}", flush=True)

    r_old = evaluate(test, old)
    show("before", r_old)
    model = fit(tune, cur)
    best, best_r = None, None
    for sm in (0, .15, .3):
        for thr in [x / 100 for x in range(40, 91, 5)]:
            for gap in (.1, .2):
                cal = replace(cur, sent_model=model, smooth=sm, sent_ai_threshold=thr,
                              sent_mixed_threshold=max(.05, thr - gap))
                r = evaluate(tune, cal)
                if best_r is None or r["objective"] > best_r["objective"]:
                    best, best_r = cal, r
    r = evaluate(test, best)
    show("after", r)
    show("essays before", evaluate(essay_test, old))
    show("essays after", evaluate(essay_test, best))
    print("features:", ", ".join(SENT_FEATURES))
    print(f"smooth={best.smooth} ai>={best.sent_ai_threshold} mixed>={best.sent_mixed_threshold:.2f}")

    if r["objective"] > r_old["objective"]:
        d = json.loads(CALIB_PATH.read_text())
        d.update({"sent_model": model, "smooth": best.smooth, "sent_ai_threshold": best.sent_ai_threshold,
                  "sent_mixed_threshold": best.sent_mixed_threshold})
        d["embedded_notes"] = {"held_out_words_right": round(r["acc"], 4), "hidden_found": round(r["rec"], 4),
                               "hidden_precision": round(r["prec"], 4), "human_docs_flagged": r["hfpr"],
                               "docs": len(docs), "date": time.strftime("%Y-%m-%d")}
        CALIB_PATH.write_text(json.dumps(d, indent=2))
        print("wrote", CALIB_PATH)
    else:
        print("no improvement on held-out docs; calibration unchanged")


if __name__ == "__main__":
    main()
