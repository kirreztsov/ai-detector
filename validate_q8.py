"""Check that int8-packed models (shareable app) score the same as the fp16 originals.

Usage: AIDET_MODEL_DIR=dist/bundle/models_q8 .venv/bin/python validate_q8.py
Compares against the fp16 features cached by calibrate.py.
"""
import hashlib
import json
import math
import time

from calibrate import D, auroc, load
from detector import Detector, Calibration, logit

cal = Calibration.load()
cache = json.loads((D / "features_cache.json").read_text())
human, ai = load()
det = Detector()
rows = []
t0 = time.time()
for label, group in ((0, human), (1, ai)):
    for i, (src, text) in enumerate(group):
        ref = cache[hashlib.sha1(f"Qwen/Qwen2.5-0.5B|Qwen/Qwen2.5-0.5B-Instruct|{text}".encode()).hexdigest()]
        clf, bino = det.features(text)
        rows.append({"y": label, "ref": ref, "new": [clf, bino]})
        if i % 40 == 0:
            print(f"  {'AI' if label else 'human'} {i}/{len(group)} {time.time() - t0:.0f}s", flush=True)


def prob(f):
    return 1 / (1 + math.exp(-max(-60, min(60, cal.a * logit(f[0]) + cal.b * f[1] + cal.c))))


for tag in ("ref", "new"):
    pos = [prob(r[tag]) for r in rows if r["y"] == 1]
    neg = [prob(r[tag]) for r in rows if r["y"] == 0]
    tpr = sum(p >= cal.ai_threshold for p in pos) / len(pos)
    fpr = sum(p >= cal.ai_threshold for p in neg) / len(neg)
    print(f"{'fp16 ' if tag == 'ref' else 'int8 '} AUROC={auroc(pos, neg):.4f}  catches {tpr:.1%} of AI  flags {fpr:.1%} of human")

dc = [abs(r["new"][0] - r["ref"][0]) for r in rows]
db = [abs(r["new"][1] - r["ref"][1]) for r in rows]
flips = sum((prob(r["new"]) >= cal.ai_threshold) != (prob(r["ref"]) >= cal.ai_threshold) for r in rows)
print(f"classifier |diff| mean={sum(dc) / len(dc):.4f} max={max(dc):.4f}")
print(f"binoculars |diff| mean={sum(db) / len(db):.4f} max={max(db):.4f}")
print(f"verdict flips: {flips}/{len(rows)}")
