"""Local AI-text detector engine.

Two independent signals, combined by a calibrated logistic model:

1. Classifier  - desklib/ai-text-detector-v1.01 (DeBERTa-v3-large fine-tuned on the
                 RAID benchmark). Outputs P(AI) for a chunk of text.
2. Binoculars  - zero-shot statistic (Hans et al., 2024). Ratio of the text's
                 perplexity under a "performer" LM to the cross-perplexity between an
                 "observer" and "performer" LM. Low ratio = machine-like.
                 Uses Qwen2.5-0.5B (observer) + Qwen2.5-0.5B-Instruct (performer).
                 (fp16, ~3 GB total incl. classifier; set AIDET_OBSERVER/AIDET_PERFORMER
                 to the 1.5B pair for slightly better accuracy at ~3x the memory)

No length limit: text is split into sentence-aligned chunks and every chunk is scored.
Everything runs on this machine. No API keys, no network after the first model download.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
import torch.nn as nn
from feedback import analyze_style
from lang import detect_language
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
)

HERE = Path(__file__).resolve().parent
CALIB_PATH = HERE / "calibration.json"

CLF_ID = os.environ.get("AIDET_CLF", "desklib/ai-text-detector-v1.01")
OBS_ID = os.environ.get("AIDET_OBSERVER", "Qwen/Qwen2.5-0.5B")
PERF_ID = os.environ.get("AIDET_PERFORMER", "Qwen/Qwen2.5-0.5B-Instruct")
# Russian texts: RuModernBERT-small fine-tuned on ~238k Russian human/LLM texts
RU_CLF_ID = os.environ.get("AIDET_RU_CLF", "toiletsandpaper/russian-ai-text-detector-modernbert")

# Self-contained app bundle: models shipped as local folders, no Hugging Face download.
_MODEL_DIR = os.environ.get("AIDET_MODEL_DIR")
if _MODEL_DIR:
    CLF_ID = os.path.join(_MODEL_DIR, "desklib-ai-text-detector-v1.01")
    OBS_ID = os.path.join(_MODEL_DIR, "qwen2.5-0.5b")
    PERF_ID = os.path.join(_MODEL_DIR, "qwen2.5-0.5b-instruct")
    RU_CLF_ID = os.path.join(_MODEL_DIR, "ru-ai-text-detector-modernbert")

CHUNK_TOKENS = 380        # classifier chunk size (model max is 512)
LM_CHUNK_TOKENS = 512     # binoculars chunk size
LM_OVERLAP = 64           # context tokens carried between binoculars chunks
MIN_WORDS_FOR_SCORE = 12  # shorter sentences skip their own (noisy) binoculars score
CPU_FULL_MAX_WORDS = int(os.environ.get("AIDET_CPU_FULL_MAX_WORDS", "1500"))  # see analyze()
CONTEXT_WORDS = 60        # classifier window around each sentence


def pick_device() -> torch.device:
    forced = os.environ.get("AIDET_DEVICE")  # e.g. "cpu" to simulate a Windows PC
    if forced:
        return torch.device(forced)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# Text clean-up the Russian model was trained with (its inference.json, Apache-2.0):
# markdown, odd spaces/quotes/dashes and ё are normalised before tokenizing.
_RU_NORMALIZE = [(re.compile(p, re.M), r) for p, r in [
    (r"[​‌‍‎‏⁠﻿­]", ""),
    (r"[  -   　\t\r\f\v]", " "),
    (r"^[ ]*(?:```|~~~).*$", ""),
    (r"^[ ]*(?:[-*_=][ ]*){3,}$", ""),
    (r"^[ ]*\|?(?:[ ]*:?-+:?[ ]*\|)+[ ]*(?::?-+:?)?[ ]*$", ""),
    (r"^[ ]*#{1,6}[ ]+", ""),
    (r"^[ ]*(?:>[ ]?)+", ""),
    (r"^[ ]*(?:[-*+•·▪●◦‣–—]|\d{1,3}[.)])[ ]+", ""),
    (r"!\[([^\]\n]*)\]\([^)\n]*\)", r"\1"),
    (r"\[([^\]\n]+)\]\([^)\n]*\)", r"\1"),
    (r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>\n]*)?/?>", " "),
    (r"\*+|~~|`+", ""),
    (r"(?<!\w)_+|_+(?!\w)", ""),
    (r"\|", " "),
    (r"[«»„“”‟″]", '"'),
    (r"[‘’‚‛′]", "'"),
    (r"[‐-―−]", "-"),
    (r"…", "..."),
    (r"ё", "е"),
    (r"Ё", "Е"),
    (r"\s+", " "),
]]


def _normalize_ru(text: str) -> str:
    for rx, rep in _RU_NORMALIZE:
        text = rx.sub(rep, text)
    return text.strip()


def _cpu_setup():
    """CPU (Windows PCs): use the physical cores, not hyper-threads."""
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))


def _cpu_prepare(model):
    """On CPU, optionally store Linear layers as int8 (AIDET_CPU_INT8=1): ~3x less RAM
    for the language models, usually faster on x86. Kept only if the benches agree."""
    if os.environ.get("AIDET_CPU_INT8") != "1":
        return model
    if "fbgemm" not in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = "qnnpack"   # ARM (Mac proxy runs)
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def _free():
    """Return cached GPU memory; without this the MPS allocator grows to swap."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- models
class DesklibAIDetectionModel(PreTrainedModel):
    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask=None):
        hidden = self.model(input_ids, attention_mask=attention_mask)[0]
        mask = attention_mask.unsqueeze(-1).expand(hidden.size()).to(hidden.dtype)
        pooled = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-4)).to(hidden.dtype)
        return self.classifier(pooled).squeeze(-1)


# --------------------------------------------------------------------------- text utils
_SENT_RE = re.compile(
    r"(?<=[.!?…])[\"'”’»)\]]*\s+(?=[\"'“‘«(\[—–]?\s?[A-Z0-9А-ЯЁІЄЇҐ])"  # end of sentence (also «…», — dialogue)
    r"|\n{2,}"                                               # paragraph break
    r"|\n(?=\s*[-•*\d])"                                      # list item
)


@dataclass
class Sentence:
    text: str
    start: int
    end: int
    words: int
    clf: float | None = None      # classifier P(AI) using sentence + neighbours
    bino: float | None = None     # binoculars score for the sentence's tokens
    prob: float = 0.0             # final P(AI)
    label: str = "human"
    para: int = 0                 # paragraph index
    clf_alone: float | None = None  # classifier on the sentence by itself
    clf_win: float | None = None    # ... with its same-paragraph neighbours
    clf_loo: float | None = None    # ... neighbours only (sentence left out)
    phrases: int = 0                # stock AI phrases in the sentence
    nll: float | None = None        # mean surprise of its words under the language model
    top1: float | None = None       # share of words that were the model's #1 guess
    top10: float | None = None      # share of words in the model's top 10 guesses


_PARA_RE = re.compile(r"\n\s*\n")


def split_sentences(text: str) -> list[Sentence]:
    out: list[Sentence] = []
    pos = 0
    for m in _SENT_RE.finditer(text):
        _add(out, text, pos, m.start())
        pos = m.end()
    _add(out, text, pos, len(text))
    breaks = [m.start() for m in _PARA_RE.finditer(text)]
    b = 0
    for s in out:
        while b < len(breaks) and breaks[b] < s.start:
            b += 1
        s.para = b
    return out


def sentence_windows(sents: list[Sentence], context_words: int, para_aware: bool) -> list[str]:
    """Text the classifier sees for each sentence: the sentence plus neighbours up to
    ~context_words. para_aware keeps the window inside the sentence's paragraph, so a
    human paragraph next to an AI one doesn't borrow its score."""
    out = []
    for i, s in enumerate(sents):
        ok = (lambda j: sents[j].para == s.para) if para_aware else (lambda j: True)
        lo, hi = i, i + 1
        while sum(x.words for x in sents[lo:hi]) < context_words:
            grew = False
            if lo > 0 and ok(lo - 1):
                lo -= 1; grew = True
            if hi < len(sents) and ok(hi) and sum(x.words for x in sents[lo:hi]) < context_words:
                hi += 1; grew = True
            if not grew:
                break
        out.append(" ".join(x.text for x in sents[lo:hi]))
    return out


def local_windows(sents: list[Sentence]) -> tuple[list[str], list[str], list[str | None]]:
    """Per sentence: the sentence alone, with its same-paragraph neighbours, and the
    neighbours WITHOUT it. If dropping a sentence makes its window look much more
    human, that sentence is the AI one: this finds single AI sentences inside a
    human paragraph, which wider windows and paragraph scores smear out."""
    alone, win, loo = [], [], []
    for i, s in enumerate(sents):
        prev = sents[i - 1].text if i > 0 and sents[i - 1].para == s.para else ""
        nxt = sents[i + 1].text if i + 1 < len(sents) and sents[i + 1].para == s.para else ""
        alone.append(s.text)
        win.append(" ".join(x for x in (prev, s.text, nxt) if x))
        rest = " ".join(x for x in (prev, nxt) if x)
        loo.append(rest if len(rest.split()) >= 6 else None)
    return alone, win, loo


SENT_FEATURES = ["alone", "window", "drop_delta", "context", "bino", "bino_missing",
                 "paragraph", "log_words", "stock_phrases", "neighbours_alone",
                 "surprise", "top1", "top10", "surprise_vs_paragraph"]


def sentence_vector(sents: list[Sentence], i: int, para_prob: dict) -> list[float]:
    """Inputs of the learned sentence model (see bench_embedded.py)."""
    s = sents[i]
    logit = _clip_logit  # classifier probabilities near 0/1 would dominate the model
    nb = [logit(sents[j].clf_alone) for j in (i - 1, i + 1)
          if 0 <= j < len(sents) and sents[j].para == s.para and sents[j].clf_alone is not None]
    return [
        logit(s.clf_alone),
        logit(s.clf_win),
        logit(s.clf_win) - logit(s.clf_loo) if s.clf_loo is not None else 0.0,
        logit(s.clf),
        (s.bino - 1.0) * 10 if s.bino is not None and s.words >= MIN_WORDS_FOR_SCORE else 0.0,
        0.0 if s.bino is not None and s.words >= MIN_WORDS_FOR_SCORE else 1.0,
        logit(para_prob.get(s.para, 0.5)),
        math.log(max(s.words, 1)),
        10 * s.phrases / max(s.words, 1),
        sum(nb) / len(nb) if nb else 0.0,
        s.nll if s.nll is not None else 3.0,
        s.top1 if s.top1 is not None else 0.4,
        s.top10 if s.top10 is not None else 0.7,
        # how much more predictable than the rest of its paragraph (an AI sentence
        # pasted into human writing stands out as unusually predictable)
        _para_mean(sents, s.para, "nll") - s.nll if s.nll is not None else 0.0,
    ]


def _clip_logit(p: float) -> float:
    return max(-4.0, min(4.0, logit(p)))


def _para_mean(sents, para, attr):
    vals = [getattr(x, attr) for x in sents if x.para == para and getattr(x, attr) is not None]
    return sum(vals) / len(vals) if vals else 3.0


def sentence_model_prob(model: dict, x: list[float]) -> float:
    """Small ensemble of 1-hidden-layer networks (trained by bench_embedded.py)."""
    xs = [(v - m) / s for v, m, s in zip(x, model["mu"], model["sd"])]
    out = 0.0
    for net in model["nets"]:
        h = [math.tanh(sum(w * v for w, v in zip(row, xs)) + b) for row, b in zip(net["w1"], net["b1"])]
        out += sum(w * v for w, v in zip(net["w2"], h)) + net["b2"]
    return sigmoid(out / len(model["nets"]))


def label_sentences(sents: list[Sentence], para_prob: dict, cal: "Calibration") -> None:
    """Final per-sentence P(AI) + label from the raw signals already on each sentence."""
    raw = []
    for i, s in enumerate(sents):
        if cal.sent_model and s.clf_alone is not None:
            x = sentence_vector(sents, i, para_prob)
            p = sentence_model_prob(cal.sent_model, x)
        else:
            p = cal.combine(s.clf, s.bino if s.words >= MIN_WORDS_FOR_SCORE else None)
            if cal.para_blend and s.para in para_prob:
                p = (1 - cal.para_blend) * p + cal.para_blend * para_prob[s.para]
        raw.append(p)
    for i, s in enumerate(sents):
        nb = raw[max(0, i - 1):i + 2]
        s.prob = (1 - cal.smooth) * raw[i] + cal.smooth * sum(nb) / len(nb)
        s.label = ("ai" if s.prob >= cal.sent_ai_threshold
                   else "mixed" if s.prob >= cal.sent_mixed_threshold else "human")


def _add(out, text, a, b):
    seg = text[a:b]
    lead = len(seg) - len(seg.lstrip())
    seg = seg.strip()
    if not seg:
        return
    s = a + lead
    out.append(Sentence(seg, s, s + len(seg), len(re.findall(r"\w+", seg))))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-60.0, min(60.0, x))))


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


# --------------------------------------------------------------------------- calibration
@dataclass
class Calibration:
    # P(AI) = sigmoid(a*logit(clf) + b*bino + c); fitted by calibrate.py
    a: float = 0.6
    b: float = -12.0
    c: float = 10.8
    # binoculars-only fallback: P(AI) = sigmoid(bk*(bino_threshold - bino))
    bk: float = 25.0
    bino_threshold: float = 0.90
    ai_threshold: float = 0.70      # whole document counted as AI at/above this
    mixed_threshold: float = 0.45
    # sentence-level settings, tuned on mixed human/AI documents by bench_segments.py
    context_words: int = 60         # classifier window around each sentence
    para_aware: bool = False        # keep windows inside the paragraph
    para_blend: float = 0.0         # weight of the whole-paragraph score
    smooth: float = 0.4             # weight of the neighbour average
    sent_ai_threshold: float = 0.60     # sentence counted as AI at/above this
    sent_mixed_threshold: float = 0.35  # sentence counted as half-AI at/above this
    sent_model: dict | None = None      # learned per-sentence model {"w": [...], "b": x}
    sentence_mode: str = "sentence"     # "paragraph" = no hidden-sentence search for this language
    notes: dict = field(default_factory=dict)
    segment_notes: dict = field(default_factory=dict)

    @classmethod
    def load(cls, lang: str = "en", path: Path | None = None) -> "Calibration":
        """English settings live at the top level of calibration.json, Russian ones in
        its "ru" section. Russian never borrows the English numbers."""
        path = path or CALIB_PATH
        d = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}
        if lang != "en":
            if lang not in d:
                raise KeyError(f"no {'Russian' if lang == 'ru' else lang} calibration")
            d = d[lang]
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def combine(self, clf: float | None, bino: float | None) -> float:
        if clf is None and bino is None:
            return 0.0
        if bino is None:
            return clf
        if clf is None:
            return sigmoid(self.bk * (self.bino_threshold - bino))
        return sigmoid(self.a * logit(clf) + self.b * bino + self.c)


# --------------------------------------------------------------------------- int8 storage
# The shareable app stores weights as 8-bit integers + fp16 scales (one scale per
# 64 values) to halve download size; they are expanded back to fp16 at load time.
Q8_FILE = "model.q8.safetensors"
Q8_GROUP = 64


def pack_q8(state_dict: dict, path: str, skip: set = frozenset()) -> None:
    from safetensors.torch import save_file
    out = {}
    for k, v in state_dict.items():
        if k in skip:
            continue
        if v.is_floating_point() and v.ndim == 2 and v.numel() >= 65536 and v.shape[1] % Q8_GROUP == 0:
            g = v.float().reshape(v.shape[0], -1, Q8_GROUP)
            s = (g.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-12)
            out[k + ".q8"] = (g / s).round().clamp(-127, 127).to(torch.int8).reshape(v.shape).contiguous()
            out[k + ".s"] = s.squeeze(-1).half().contiguous()
        else:
            out[k] = (v.half() if v.is_floating_point() else v).contiguous()
    save_file(out, path)


def unpack_q8(path: str, dtype) -> dict:
    from safetensors.torch import load_file
    raw = load_file(path)
    sd = {}
    for k, v in raw.items():
        if k.endswith(".q8"):
            name = k[:-3]
            # CPU expansion: tried MPS, it was far slower (graph compiles per shape)
            s = raw[name + ".s"].float()
            sd[name] = (v.float().reshape(v.shape[0], -1, Q8_GROUP) * s.unsqueeze(-1)).reshape(v.shape).to(dtype)
        elif not k.endswith(".s"):
            sd[k] = v.to(dtype) if v.is_floating_point() else v
    return sd


def load_model(cls, ident: str, dtype):
    """Load a model from a normal checkpoint, or from int8 storage if the folder has one."""
    packed = os.path.join(ident, Q8_FILE)
    if os.path.exists(packed):
        config = AutoConfig.from_pretrained(ident)
        if hasattr(cls, "_model_mapping"):  # Auto* classes need a path; use the concrete class
            cls = cls._model_mapping[type(config)]
        return cls.from_pretrained(None, config=config, state_dict=unpack_q8(packed, dtype), dtype=dtype)
    return cls.from_pretrained(ident, dtype=dtype)


# --------------------------------------------------------------------------- detector
class Detector:
    def __init__(self, use_binoculars: bool = True):
        self.device = pick_device()
        self.lock = threading.Lock()
        self.load_lock = threading.Lock()
        self.calib = Calibration.load()
        self.calibs = {"en": self.calib}
        self.dtype = dtype = torch.float16 if self.device.type != "cpu" else torch.float32

        # sequential on purpose: transformers' loading isn't thread-safe, and parallel
        # loading measured no faster (startup is ~4.5 s imports + ~5 s models)
        self.clf_tok = AutoTokenizer.from_pretrained(CLF_ID)
        self.clf = load_model(DesklibAIDetectionModel, CLF_ID, dtype).to(self.device).eval()
        # per-language classifier: (tokenizer, model, kind). Russian loads on first use.
        self.backends = {"en": (self.clf_tok, self.clf, "desklib")}

        self.use_bino = use_binoculars
        if use_binoculars:
            self.lm_tok = AutoTokenizer.from_pretrained(OBS_ID)
            self.observer = load_model(AutoModelForCausalLM, OBS_ID, dtype).to(self.device).eval()
            self.performer = load_model(AutoModelForCausalLM, PERF_ID, dtype).to(self.device).eval()
        if self.device.type == "cpu":
            _cpu_setup()
            self.clf = _cpu_prepare(self.clf)
            self.backends["en"] = (self.clf_tok, self.clf, "desklib")
            if use_binoculars:
                self.observer, self.performer = _cpu_prepare(self.observer), _cpu_prepare(self.performer)

    def backend(self, lang: str):
        """Classifier for a language; the small Russian one is loaded on first use."""
        with self.load_lock:
            if lang not in self.backends:
                if lang != "ru":
                    raise ValueError(f"unsupported language {lang}")
                tok = AutoTokenizer.from_pretrained(RU_CLF_ID)
                model = load_model(AutoModelForSequenceClassification, RU_CLF_ID, self.dtype).to(self.device).eval()
                if self.device.type == "cpu":
                    model = _cpu_prepare(model)
                self.backends["ru"] = (tok, model, "seqcls")
            return self.backends[lang]

    def calibration(self, lang: str) -> "Calibration":
        if lang not in self.calibs:
            self.calibs[lang] = Calibration.load(lang)  # KeyError if not calibrated yet
        return self.calibs[lang]

    # ------------------------------------------------------------ classifier
    @torch.no_grad()
    def classify(self, texts: list[str], batch: int = 8, progress=None, lang: str = "en") -> list[float]:
        tok, model, kind = self.backend(lang)
        if kind == "seqcls":
            texts = [_normalize_ru(t) for t in texts]
            ai_idx = int({v: k for k, v in model.config.id2label.items()}["ai"])
        out: list[float] = []
        for i in range(0, len(texts), batch):
            # pad to a multiple of 64 so MPS reuses compiled graphs instead of
            # recompiling for every new sequence length
            enc = tok(texts[i:i + batch], padding=True, truncation=True,
                      max_length=512, pad_to_multiple_of=64,
                      return_tensors="pt").to(self.device)
            if kind == "seqcls":
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits.float()
                out.extend(torch.softmax(logits, -1)[:, ai_idx].tolist())
            else:
                logits = model(enc["input_ids"], enc["attention_mask"]).float()
                out.extend(torch.sigmoid(logits).tolist())
            del enc, logits
            _free()
            if progress:
                progress(len(out), len(texts))
        return out

    # ------------------------------------------------------------ binoculars
    @torch.no_grad()
    def binoculars_tokens(self, text: str, progress=None):
        """Per-token (char_start, char_end, nll, xent) over the whole text, chunked."""
        enc = self.lm_tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        res = []
        step = LM_CHUNK_TOKENS - LM_OVERLAP
        starts = list(range(0, max(1, len(ids) - 1), step))
        for n, s in enumerate(starts):
            chunk = ids[s:s + LM_CHUNK_TOKENS]
            if len(chunk) < 2:
                break
            # right-pad to a multiple of 64 (fixed shapes for MPS); causal attention
            # means padding never changes the logits of real tokens
            pad = (-len(chunk)) % 64
            x = torch.tensor([chunk + [self.lm_tok.pad_token_id or 0] * pad], device=self.device)
            n_real = len(chunk)
            L = x.shape[1]
            lo = self.observer(x).logits[0, :L - 1]
            lp = self.performer(x).logits[0, :L - 1]
            tgt = x[0, 1:L]
            nll, xent, rank = [], [], []
            # full-vocab (152k) fp32 tensors are huge: work in slices of 64 positions.
            # Slices span the padded length (63 + k*64 rows) because a 1-row slice
            # trips an MPS assert on macOS 14; padded positions are dropped below.
            for k in range(0, L - 1, 64):
                logp_perf = torch.log_softmax(lp[k:k + 64].float(), -1)
                p_obs = torch.softmax(lo[k:k + 64].float(), -1)
                tl = logp_perf.gather(-1, tgt[k:k + 64, None])
                nll += (-tl.squeeze(-1)).tolist()                                        # log-ppl
                xent += (-(p_obs * logp_perf).sum(-1)).tolist()                          # cross-ppl
                rank += (logp_perf > tl).sum(-1).tolist()   # 0 = the model's top guess (GLTR)
                del logp_perf, p_obs, tl
            del lo, lp, x
            _free()
            first = 0 if s == 0 else LM_OVERLAP - 1                 # skip re-scored context
            for j in range(first, len(chunk) - 1):
                a, b = offs[s + j + 1]
                res.append((a, b, nll[j], xent[j], rank[j]))
            if progress:
                progress(n + 1, len(starts))
            if s + LM_CHUNK_TOKENS >= len(ids):
                break
        return res

    def features(self, text: str, lang: str = "en") -> tuple[float, float | None]:
        """Document-level (classifier P(AI), binoculars score). Used by calibrate.py."""
        sents = split_sentences(text)
        chunks = self._chunks(sents, lang)
        probs = self.classify([c for c, _ in chunks], lang=lang)
        w = [max(k, 1) for _, k in chunks]
        clf = sum(p * k for p, k in zip(probs, w)) / sum(w)
        bino = None
        if self.use_bino:
            toks = self.binoculars_tokens(text)
            if toks:
                bino = (sum(t[2] for t in toks) / len(toks)) / max(sum(t[3] for t in toks) / len(toks), 1e-6)
        return clf, bino

    # ------------------------------------------------------------ full analysis
    def analyze(self, text: str, progress=None, ui_lang: str = "en") -> dict:
        def report(stage, done, total):
            if progress:
                progress(stage, done, total)

        text = text.replace("\r\n", "\n")
        sents = split_sentences(text)
        total_words = sum(s.words for s in sents)
        if total_words < 30:
            return {"error": "too_short", "words": total_words}

        lang, supported = detect_language(text)
        try:
            cal = self.calibration(lang)
        except KeyError:
            return {"error": "no_calibration", "language": lang, "words": total_words}
        # Without a graphics chip (Windows PCs) the hidden-sentence search runs the big
        # classifier 4x per sentence: too slow for long texts, so they get the paragraph
        # method instead (same whole-text score, no single-sentence search).
        cpu_fast = (self.device.type == "cpu" and cal.sent_model is not None
                    and total_words > CPU_FULL_MAX_WORDS)
        if cpu_fast:
            cal = replace(cal, sent_model=None)
        with self.lock:
            # 1) classifier on a context window around every sentence, and (for the
            #    sentence model) on the sentence alone / with / without its neighbours
            self.score_sentences(sents, cal, progress=lambda d, t: report("scanning_sentences", d, t), lang=lang)

            # 2) classifier on whole-document chunks (+ whole paragraphs)
            chunks = self._chunks(sents, lang)
            pchunks = self._para_chunks(sents, lang) if (cal.para_blend or cal.sent_model) else []
            scored = self.classify([c for c, _ in chunks] + [t for _, t, _ in pchunks], lang=lang,
                                   progress=lambda d, t: report("scanning_document", d, t))
            chunk_clf = scored[:len(chunks)]
            para_clf = self._weighted(pchunks, scored[len(chunks):])

            # 3) binoculars per token -> per sentence, paragraph and document
            doc_bino = None
            para_bino = {}
            if self.use_bino:
                toks = self.binoculars_tokens(text, progress=lambda d, t: report("perplexity", d, t))
                self.assign_bino(sents, toks)
                para_bino = self.paragraph_bino(sents, toks) if (cal.para_blend or cal.sent_model) else {}
                if toks:
                    doc_bino = (sum(t[2] for t in toks) / len(toks)) / max(sum(t[3] for t in toks) / len(toks), 1e-6)

        # 4) combine signals per sentence, blend in its paragraph, smooth (AI text comes in runs)
        para_prob = {k: cal.combine(v, para_bino.get(k)) for k, v in para_clf.items()}
        label_sentences(sents, para_prob, cal)

        w = [max(k, 1) for _, k in chunks]
        doc_clf = sum(p * k for p, k in zip(chunk_clf, w)) / sum(w)
        doc_prob = cal.combine(doc_clf, doc_bino)

        ai_words = sum(s.words for s in sents if s.label == "ai")
        mixed_words = sum(s.words for s in sents if s.label == "mixed")
        ai_pct = round(100 * (ai_words + 0.5 * mixed_words) / max(total_words, 1))

        return {
            "ai_percent": ai_pct,
            "human_percent": 100 - ai_pct,
            "doc_probability": round(100 * doc_prob),
            "verdict": _verdict(ai_pct, doc_prob),
            "language": lang,
            "language_supported": supported,
            "sentence_mode": "sentence" if cal.sent_model else cal.sentence_mode,
            "cpu_fast": cpu_fast,
            "words": total_words,
            "chars": len(text),
            "sentences": len(sents),
            "signals": {
                "classifier": round(100 * doc_clf, 1),
                "binoculars": None if doc_bino is None else round(doc_bino, 4),
                "binoculars_threshold": cal.bino_threshold,
            },
            "feedback": analyze_style(text, [(s.start, s.end, s.text) for s in sents],
                                      [s.label == "ai" for s in sents], lang=lang, ui_lang=ui_lang),
            # tip text in both interface languages, so switching EN/RU re-labels a shown result
            "feedback_by_lang": {ul: analyze_style(text, [(s.start, s.end, s.text) for s in sents],
                                                   [s.label == "ai" for s in sents], lang=lang, ui_lang=ul)
                                 for ul in ("en", "ru")},
            "spans": [{"start": s.start, "end": s.end, "prob": round(100 * s.prob),
                       "label": s.label, "clf": None if s.clf is None else round(100 * s.clf),
                       "bino": None if s.bino is None else round(s.bino, 3)} for s in sents],
        }

    def score_sentences(self, sents, cal, progress=None, lang: str = "en", local: bool | None = None) -> None:
        """Fill s.clf (context window) and, when the sentence model is on (or local=True,
        for benchmarks), the alone / window / leave-one-out scores, in one batched pass."""
        from feedback import count_phrases
        local = bool(cal.sent_model) if local is None else local
        texts = sentence_windows(sents, cal.context_words, cal.para_aware)
        if local:
            alone, win, loo = local_windows(sents)
            loo_idx = [i for i, t in enumerate(loo) if t]
            texts = texts + alone + win + [loo[i] for i in loo_idx]
        probs = self.classify(texts, batch=16, progress=progress, lang=lang)
        n = len(sents)
        for i, s in enumerate(sents):
            s.clf = probs[i]
            s.phrases = count_phrases(s.text, lang)
        if local:
            for i, s in enumerate(sents):
                s.clf_alone, s.clf_win = probs[n + i], probs[2 * n + i]
            for k, i in enumerate(loo_idx):
                sents[i].clf_loo = probs[3 * n + k]

    def _para_chunks(self, sents, lang: str = "en") -> list[tuple[int, str, int]]:
        """(paragraph, chunk text, words) for paragraphs of 25+ words. A long paragraph is
        split like the document is, instead of being cut at the model's 512-token limit
        (which made a whole pasted essay with no blank lines score only its first ~300 words)."""
        by: dict[int, list] = {}
        for s in sents:
            by.setdefault(s.para, []).append(s)
        out = []
        for k, ss in by.items():
            if len(" ".join(s.text for s in ss).split()) < 25:
                continue
            out += [(k, text, w) for text, w in self._chunks(ss, lang)]
        return out

    @staticmethod
    def _weighted(pchunks, probs) -> dict:
        acc: dict[int, list[float]] = {}
        for (k, _, w), p in zip(pchunks, probs):
            a = acc.setdefault(k, [0.0, 0.0])
            a[0] += p * max(w, 1); a[1] += max(w, 1)
        return {k: a[0] / a[1] for k, a in acc.items()}

    def paragraph_scores(self, sents, lang: str = "en") -> dict:
        """paragraph index -> classifier P(AI), word-weighted over the paragraph's chunks"""
        pc = self._para_chunks(sents, lang)
        return self._weighted(pc, self.classify([t for _, t, _ in pc], lang=lang))

    @staticmethod
    def paragraphs(sents) -> dict:
        """paragraph index -> its text (paragraphs of 25+ words only; shorter ones are too noisy)"""
        out: dict[int, list[str]] = {}
        for s in sents:
            out.setdefault(s.para, []).append(s.text)
        return {k: " ".join(v) for k, v in out.items() if len(" ".join(v).split()) >= 25}

    @staticmethod
    def assign_bino(sents, toks) -> None:
        ti = 0
        for s in sents:
            nll = xe = 0.0
            k = top1 = top10 = 0
            while ti < len(toks) and toks[ti][0] < s.end:
                if toks[ti][1] > s.start:
                    nll += toks[ti][2]; xe += toks[ti][3]; k += 1
                    top1 += toks[ti][4] == 0; top10 += toks[ti][4] < 10
                ti += 1
            if k >= 4:
                s.bino = (nll / k) / max(xe / k, 1e-6)
                s.nll, s.top1, s.top10 = nll / k, top1 / k, top10 / k

    @staticmethod
    def paragraph_bino(sents, toks) -> dict:
        spans: dict[int, list[int]] = {}
        for s in sents:
            a = spans.setdefault(s.para, [s.start, s.end])
            a[1] = s.end
        out = {}
        for k, (a, b) in spans.items():
            sel = [t for t in toks if t[0] < b and t[1] > a]
            if len(sel) >= 20:
                out[k] = (sum(t[2] for t in sel) / len(sel)) / max(sum(t[3] for t in sel) / len(sel), 1e-6)
        return out

    def _chunks(self, sents, lang: str = "en"):
        tok = self.backend(lang)[0]
        out, cur, cur_tok, cur_w = [], [], 0, 0
        for s in sents:
            n = len(tok.tokenize(s.text))
            if cur and cur_tok + n > CHUNK_TOKENS:
                out.append((" ".join(cur), cur_w))
                cur, cur_tok, cur_w = [], 0, 0
            cur.append(s.text)
            cur_tok += n
            cur_w += s.words
        if cur:
            out.append((" ".join(cur), cur_w))
        return out


def _verdict(pct: int, p: float) -> str:
    """A key; the UI shows it in the interface language."""
    if pct >= 80 or p >= 0.9:
        return "very_likely_ai"
    if pct >= 50 or p >= 0.7:
        return "likely_lot_ai"
    if pct >= 20:
        return "some_ai"
    return "likely_human"
