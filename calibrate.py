"""Fit the score-combining model on labelled human vs AI samples.

Data (calib_data/):
  - HC3 (Hello-SimpleAI/HC3): human answers vs ChatGPT answers, 4 domains
  - ivypanda.json: human-written student essays
  - ai_samples.json: modern LLM-written school essays

Writes calibration.json, used by detector.py. Re-run after changing models.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

from detector import CALIB_PATH, OBS_ID, PERF_ID, Detector, logit

D = Path(__file__).resolve().parent / "calib_data"
random.seed(7)
PER_SOURCE = int(sys.argv[1]) if len(sys.argv) > 1 else 30


def words(t):
    return len(t.split())


def trim(t, n=350):
    return " ".join(t.split()[:n]) if words(t) > n else t


def load():
    human, ai = [], []
    for f in ["open_qa", "wiki_csai", "finance", "reddit_eli5"]:
        h, a = [], []
        for line in (D / f"{f}.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # partial last line from ranged download
            h += [x for x in r["human_answers"] if words(x) >= 70]
            a += [x for x in r["chatgpt_answers"] if words(x) >= 70]
        random.shuffle(h); random.shuffle(a)
        human += [("hc3-" + f, trim(x)) for x in h[:PER_SOURCE]]
        ai += [("hc3-" + f, trim(x)) for x in a[:PER_SOURCE]]
    rows = json.loads((D / "ivypanda.json").read_text())["rows"]
    human += [("essay", trim(r["row"]["TEXT"])) for r in rows if words(r["row"]["TEXT"]) >= 120]
    ai += [("llm-essay", t) for t in json.loads((D / "ai_samples.json").read_text())]
    return human, ai


def auroc(pos, neg):
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def fit_logreg(X, y, w, iters=4000, lr=0.05, l2=1e-3):
    k = len(X[0])
    beta = [0.0] * (k + 1)
    for _ in range(iters):
        g = [0.0] * (k + 1)
        for xi, yi, wi in zip(X, y, w):
            z = beta[-1] + sum(b * v for b, v in zip(beta, xi))
            p = 1 / (1 + math.exp(-max(-60, min(60, z))))
            e = (p - yi) * wi
            for j in range(k):
                g[j] += e * xi[j]
            g[-1] += e
        n = sum(w)
        for j in range(k + 1):
            beta[j] -= lr * (g[j] / n + (l2 * beta[j] if j < k else 0))
    return beta


def main():
    human, ai = load()
    print(f"samples: {len(human)} human, {len(ai)} AI", flush=True)
    # cache per sample (keyed by text hash) so an interrupted run resumes
    cache_path = D / "features_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    det = None
    feats = []
    t0 = time.time()
    for label, group in ((0, human), (1, ai)):
        for i, (src, text) in enumerate(group):
            key = hashlib.sha1(f"{OBS_ID}|{PERF_ID}|{text}".encode()).hexdigest()
            if key not in cache:
                det = det or Detector()
                clf, bino = det.features(text)
                cache[key] = [clf, bino]
                cache_path.write_text(json.dumps(cache))
            clf, bino = cache[key]
            feats.append({"y": label, "src": src, "clf": clf, "bino": bino, "words": words(text)})
            if i % 10 == 0:
                print(f"  {'AI' if label else 'human'} {i}/{len(group)}  {time.time() - t0:.0f}s", flush=True)

    pos = [f for f in feats if f["y"] == 1]
    neg = [f for f in feats if f["y"] == 0]
    print(f"AUROC classifier: {auroc([f['clf'] for f in pos], [f['clf'] for f in neg]):.3f}")
    print(f"AUROC binoculars: {auroc([-f['bino'] for f in pos], [-f['bino'] for f in neg]):.3f}")

    # scale features so plain gradient descent converges; class-balanced weights
    X = [[logit(f["clf"]), f["bino"]] for f in feats]
    y = [f["y"] for f in feats]
    w = [0.5 / len(pos) if yi else 0.5 / len(neg) for yi in y]
    mu = sum(x[1] for x in X) / len(X)
    Xc = [[x[0] / 5, (x[1] - mu) * 10] for x in X]
    b = fit_logreg(Xc, y, w)
    a_, b_, c_ = b[0] / 5, b[1] * 10, b[2] - b[1] * 10 * mu

    def prob(f):
        z = a_ * logit(f["clf"]) + b_ * f["bino"] + c_
        return 1 / (1 + math.exp(-max(-60, min(60, z))))

    probs_h = sorted(prob(f) for f in neg)
    probs_a = [prob(f) for f in pos]
    print(f"AUROC combined:   {auroc(probs_a, probs_h):.3f}")
    print(f"weights: a={a_:.3f} b={b_:.3f} c={c_:.3f}")

    # choose AI threshold so that <=2% of human docs are flagged
    q = probs_h[min(len(probs_h) - 1, int(0.98 * len(probs_h)))]
    ai_thr = min(0.9, max(0.6, q + 1e-3))
    mixed_thr = max(0.35, ai_thr - 0.25)
    tpr = sum(p >= ai_thr for p in probs_a) / len(probs_a)
    fpr = sum(p >= ai_thr for p in probs_h) / len(probs_h)
    print(f"ai_threshold={ai_thr:.3f}  -> catches {tpr:.0%} of AI docs, flags {fpr:.0%} of human docs")

    # binoculars-only fallback: midpoint between class means, slope from spread
    mh = sum(f["bino"] for f in neg) / len(neg)
    ma = sum(f["bino"] for f in pos) / len(pos)
    bino_thr = (mh + ma) / 2
    bk = 4.0 / max(abs(mh - ma), 1e-3)

    for src in sorted({f["src"] for f in feats}):
        g = [f for f in feats if f["src"] == src]
        for yy in (0, 1):
            gg = [f for f in g if f["y"] == yy]
            if gg:
                print(f"  {src:18s} {'AI' if yy else 'human':5s} n={len(gg):3d} "
                      f"clf={sum(f['clf'] for f in gg) / len(gg):.2f} "
                      f"bino={sum(f['bino'] for f in gg) / len(gg):.3f} "
                      f"flagged={sum(prob(f) >= ai_thr for f in gg) / len(gg):.0%}")

    out = {"a": a_, "b": b_, "c": c_, "bk": bk, "bino_threshold": bino_thr,
           "ai_threshold": ai_thr, "mixed_threshold": mixed_thr,
           "notes": {"n_human": len(neg), "n_ai": len(pos), "doc_tpr": tpr, "doc_fpr": fpr,
                     "date": time.strftime("%Y-%m-%d")}}
    # keep sentence-level settings tuned by bench_segments.py
    prev = json.loads(CALIB_PATH.read_text()) if CALIB_PATH.exists() else {}
    prev.update(out)
    CALIB_PATH.write_text(json.dumps(prev, indent=2))
    print("wrote", CALIB_PATH)


if __name__ == "__main__":
    main()
