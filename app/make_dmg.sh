#!/bin/bash
# Builds a self-contained, shareable dist/AI-Detector.dmg:
# the app carries its own Python, libraries, engine and models (works offline,
# nothing to install). Apple Silicon Macs only (torch has no Intel build).
#
# Needs dist/bundle/ prepared once:
#   dist/bundle/python  - python-build-standalone 3.12 + pinned libs (see README)
#   dist/bundle/models_q8 - desklib, qwen2.5-0.5b, qwen2.5-0.5b-instruct, ru-ai-text-detector-modernbert packed to int8
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$APP_DIR")"
BUNDLE="$ROOT/dist/bundle"
STAGE="$ROOT/dist/stage"
DMG="$ROOT/dist/AI-Detector.dmg"
MODELS="$BUNDLE/models_q8"   # int8-packed weights (see validate_q8.py); half the size of fp16
for d in "$BUNDLE/python/bin/python3" "$MODELS/qwen2.5-0.5b" "$MODELS/desklib-ai-text-detector-v1.01" "$MODELS/ru-ai-text-detector-modernbert"; do
  [ -e "$d" ] || { echo "missing $d"; exit 1; }
done

"$APP_DIR/build.sh" --no-install
rm -rf "$STAGE"; mkdir -p "$STAGE"
APP="$STAGE/AI Detector.app"
ditto "$APP_DIR/build/AI Detector.app" "$APP"
RES="$APP/Contents/Resources"

echo "copying python, models, engine…"
ditto "$BUNDLE/python" "$RES/python"
ditto "$MODELS" "$RES/models"
mkdir -p "$RES/engine"
cp "$ROOT/detector.py" "$ROOT/feedback.py" "$ROOT/lang.py" "$ROOT/server.py" "$ROOT/ui.html" "$ROOT/calibration.json" "$RES/engine/"

# no path from this Mac in the shared copy
/usr/libexec/PlistBuddy -c "Delete :AIDetectorHome" "$APP/Contents/Info.plist" || true

# precompile so the first launch is fast (the app runs Python with -B, so it never writes here)
# (-s/-p: no path from this Mac inside the bytecode)
"$RES/python/bin/python3" -m compileall -q -j 0 -s "$RES" -p "/Applications/AI Detector.app/Contents/Resources" \
  "$RES/python/lib/python3.12" "$RES/engine" >/dev/null || true

xattr -cr "$APP"
echo "signing (ad-hoc)…"
codesign --force --deep -s - "$APP"
codesign --verify --deep "$APP" && echo "signature ok"

cat > "$STAGE/READ ME FIRST - ПРОЧТИ МЕНЯ.txt" <<'TXT'
AI Detector - free, offline AI-text checker (English and Russian)

INSTALL
1. Drag "AI Detector" onto the Applications folder.
2. Open it from Applications or Spotlight.

FIRST OPEN (macOS blocks apps not from the App Store)
- If macOS says it "cannot verify the developer" or "can't be opened":
  open System Settings > Privacy & Security, scroll down, click "Open Anyway",
  then confirm. You only do this once.
- If there is no "Open Anyway" button, or it still says "can't be opened":
  open the Terminal app, paste this line and press Return, then open the app again:
      xattr -dr com.apple.quarantine "/Applications/AI Detector.app"
  (it removes the "downloaded from the internet" mark from this one app)

USING IT
- Paste text or upload a .docx / .pdf / .txt, then click "Check for AI".
- English and Russian texts are detected automatically. EN/RU switch at the top.
- It shows what % of the text looks AI-written and highlights passages.
- Everything runs on your Mac. No account, no internet, no limits.
- It uses about 4 GB of memory while open. Quit it (Cmd+Q) to free it.

NEEDS
- A Mac with Apple Silicon (M1, M2, M3, M4...). It will not run on Intel Macs.
- About 4 GB of free disk space.

Scores are estimates, not proof. Formal human writing can score high and
edited AI text can score low. Results under ~150 words are unreliable.


AI Detector — бесплатная офлайн-проверка текста на ИИ (русский и английский)

УСТАНОВКА
1. Перетащите «AI Detector» в папку «Программы» (Applications).
2. Откройте её из «Программ» или через Spotlight.

ПЕРВЫЙ ЗАПУСК (macOS блокирует программы не из App Store)
- Если macOS пишет, что «не удаётся проверить разработчика» или программу
  «не удаётся открыть»: Системные настройки → Конфиденциальность и безопасность,
  прокрутите вниз, нажмите «Всё равно открыть» и подтвердите. Это нужно один раз.
- Если такой кнопки нет или снова пишет «не удаётся открыть»:
  откройте программу «Терминал», вставьте эту строку, нажмите Return
  и снова откройте приложение:
      xattr -dr com.apple.quarantine "/Applications/AI Detector.app"
  (команда снимает отметку «скачано из интернета» только с этой программы)

КАК ПОЛЬЗОВАТЬСЯ
- Вставьте текст или загрузите .docx / .pdf / .txt и нажмите «Проверить на ИИ».
- Язык текста (русский или английский) определяется сам. Переключатель EN/RU вверху.
- Показывает, какая доля текста похожа на ИИ, и подсвечивает фрагменты.
- Всё работает на вашем Mac: без регистрации, без интернета, без лимитов.
- Пока открыта, использует около 4 ГБ памяти. Закройте (Cmd+Q), чтобы освободить.

ТРЕБОВАНИЯ
- Mac на Apple Silicon (M1, M2, M3, M4...). На Mac с Intel не работает.
- Около 4 ГБ свободного места.

Результат — оценка, а не доказательство. Официальный текст человека может
получить высокий балл, а отредактированный текст ИИ — низкий. Тексты короче
~150 слов оцениваются ненадёжно.
TXT
ln -s /Applications "$STAGE/Applications"

echo "building dmg (takes a few minutes)…"
rm -f "$DMG"
hdiutil create -volname "AI Detector" -srcfolder "$STAGE" -ov -format ULFO "$DMG" >/dev/null
du -h "$DMG"
