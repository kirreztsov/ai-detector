# AI Detector (local, free, unlimited)

Checks English and Russian text for AI-generated writing (language detected automatically; EN/RU interface switch) and shows:

- **% of the text that looks AI-written** (by word count, like a Turnitin-style AI report)
- **Sentence highlights**: red = likely AI, amber = mixed/unsure. Hover any sentence for its score.
- Whole-document AI probability, plus the two raw signals behind it.

No account, no API keys, no tokens, no character limit. Runs 100% on your computer, works offline. Upload `.docx`, `.pdf`, `.txt` or paste text.

## Download (easiest)

Get the installer from the [**Releases**](../../releases/latest) page. Nothing else to install: Python, libraries and models are inside.

- **Mac** (Apple Silicon: M1, M2, M3, M4…): `AI-Detector.dmg`. Drag the app to Applications.
  The first time, macOS blocks it because it is not from the App Store: right-click the app → **Open**,
  or System Settings → Privacy & Security → **Open Anyway**. If it still says it can't be opened, run in Terminal:
  `xattr -dr com.apple.quarantine "/Applications/AI Detector.app"`
- **Windows**: `AI-Detector-Windows.zip`. Unzip, double-click `AI Detector.bat`. If Windows shows
  "Windows protected your PC", click **More info → Run anyway**. (Not yet tested on a real Windows PC.)

It uses about 4 GB of memory while open; the first check takes ~30 s while models load.

## Run from source

Needs Python 3.10+ (macOS or Linux; Apple Silicon uses the GPU).

```bash
./run.sh
```

Or double-click `AI Detector.command` on a Mac. The first run creates `.venv` and downloads the models (~8 GB, one time),
then open http://127.0.0.1:8765 in a browser.
`AIDET_FAST=1 ./run.sh` skips the Binoculars models: less RAM, slightly less accurate.

The native Mac wrapper is in `app/` (`app/build.sh`, installers via `app/make_dmg.sh` and `app/make_win.sh`).

## How it works

Two independent detectors, combined by a calibrated logistic model (`calibration.json`):

1. **Classifier**: [desklib/ai-text-detector-v1.01](https://huggingface.co/desklib/ai-text-detector-v1.01), a DeBERTa-v3-large fine-tuned on the RAID benchmark.
2. **Binoculars** (Hans et al., 2024): compares how "surprising" the text is to an AI language model vs. how surprising AI text would normally be. Uses Qwen2.5-0.5B + Qwen2.5-0.5B-Instruct (fp16). Lower score = more machine-like.

Long text is split into sentence-aligned chunks; every chunk is scored, so there is no length cap (it just takes longer).

Each sentence is scored with ~60 words of surrounding context, then smoothed with its neighbours. The headline % counts AI sentences fully and "mixed" sentences as half.

## Re-calibrate

```bash
.venv/bin/python calibrate.py 30
```

Uses human vs ChatGPT answers from HC3, human student essays, and LLM-written essays in `calib_data/` (not included in this repo; bring your own). Add your own known-human / known-AI texts there to tune it. The AI threshold is set so that at most ~2% of human documents in the calibration set get flagged.

## Limits (read this)

No AI detector is proof, including paid ones. Expect errors:

- Formal, formulaic or very polished human writing (lab reports, ESL writing, templates) can score high.
- AI text that was paraphrased, "humanized" or heavily edited can score low.
- Under ~150 words results are unreliable.
- English and Russian only. Other Cyrillic languages (Ukrainian...) use the Russian checker with a warning; anything else uses the English one with a warning.
- Russian: whole paragraphs are highlighted, not single hidden sentences. Human poems often get false highlights (their whole-text score is fine).

Use the score as a hint, not a verdict about anyone.

## Notes

- `torch` is pinned to 2.9.1: newer builds crash on Apple GPU (MPS) under macOS 14.
- App log: `~/Library/Logs/AI Detector.log`.
- Models are cached in `~/.cache/huggingface`.

## Russian (added 2026-11-26)

Russian texts use [toiletsandpaper/russian-ai-text-detector-modernbert](https://huggingface.co/toiletsandpaper/russian-ai-text-detector-modernbert)
(RuModernBERT-small, Apache-2.0) plus the same Binoculars models, with their own settings in `calibration.json["ru"]`
(fitted by `calibrate_ru.py` on LLMTrace Russian validation/test texts, which the model never trained on).

Held-out results: 234 texts, AUROC 0.986, AI texts caught 94%, human texts flagged 1%.
Mixed texts (188): paragraph highlights find 76% of AI passages, 68% precision, 0% of human prose texts highlighted.
A per-sentence model was tried and rejected: it highlighted something in a third of human texts.

## Windows

`app/make_win.sh` builds `dist/AI-Detector-Windows.zip` (Windows Python + CPU torch + models, ~1.5 GB).
Unzip, double-click `AI Detector.bat`; it opens the browser and stops ~1 minute after the tab closes.
**Never tested on a real Windows PC.** The launcher was run end-to-end on this Mac (start, second start, self-exit). On this Mac's CPU as a stand-in: 750 English words ~37 s, peak RAM ~6 GB.
English texts over 1,500 words skip the hidden-sentence search on CPU for speed
(benchmark cost: words labelled right 94% -> 88%, hidden AI sentences found 57% -> 20%; the overall score is unchanged).
int8 CPU quantization was tried and rejected (changed English results on 9 of 24 texts).

## Tests

```bash
.venv/bin/python -m pytest tests -q
```
