#!/bin/bash
# Builds dist/AI-Detector-Windows.zip on this Mac: a folder with its own Windows Python,
# CPU libraries, engine and models. Unzip anywhere on a 64-bit Windows 10/11 PC and
# double-click "AI Detector.bat". Never run on real Windows by the author: see README.
#
# Needs dist/bundle/models_q8 (English + Russian int8 models, see make_dmg.sh / README).
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$APP_DIR")"
W="$ROOT/dist/winbuild"
OUT="$ROOT/dist/AI-Detector-Windows.zip"
MODELS="$ROOT/dist/bundle/models_q8"
PBS_REL=20261026
PBS_FILE="cpython-3.12.16+${PBS_REL}-x86_64-pc-windows-msvc-install_only.tar.gz"
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_REL}"
PIP="$ROOT/.venv/bin/python -m pip"
for d in "$MODELS/desklib-ai-text-detector-v1.01" "$MODELS/qwen2.5-0.5b" "$MODELS/qwen2.5-0.5b-instruct" "$MODELS/ru-ai-text-detector-modernbert"; do
  [ -e "$d" ] || { echo "missing $d"; exit 1; }
done
mkdir -p "$W/cache"

# 1) Windows Python (checksum-verified)
if [ ! -f "$W/cache/$PBS_FILE" ]; then
  curl -fL --retry 3 -o "$W/cache/$PBS_FILE.part" "$PBS_URL/$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1]))' "$PBS_FILE")"
  mv "$W/cache/$PBS_FILE.part" "$W/cache/$PBS_FILE"
fi
curl -fsL --retry 3 -o "$W/cache/SHA256SUMS" "$PBS_URL/SHA256SUMS"
want=$(grep " $PBS_FILE\$" "$W/cache/SHA256SUMS" | awk '{print $1}')
have=$(shasum -a 256 "$W/cache/$PBS_FILE" | awk '{print $1}')
[ -n "$want" ] && [ "$want" = "$have" ] || { echo "checksum mismatch for $PBS_FILE"; exit 1; }
echo "python checksum ok"

STAGE="$W/AI Detector"
rm -rf "$STAGE"; mkdir -p "$STAGE"
tar -xzf "$W/cache/$PBS_FILE" -C "$STAGE"          # -> python/

# 2) libraries: Windows wheels, same versions as the Mac app (torch wheel is CPU-only)
SITE="$STAGE/python/Lib/site-packages"
$PIP install -q --target "$SITE" --upgrade --cache-dir "$W/cache/pip" \
  --platform win_amd64 --python-version 3.12 --implementation cp --only-binary=:all: \
  torch==2.9.1 transformers==5.24.1 tokenizers==0.23.3 safetensors==0.8.0 huggingface_hub==2.4.0 \
  numpy==2.5.5 regex==2026.11.25 sentencepiece==0.2.3 protobuf==7.36.2 \
  python-docx==1.2.0 lxml==6.1.3 pypdf==7.1.1
# not needed at runtime: C++ headers, tests, compile-time tools
rm -rf "$SITE/torch/include" "$SITE/torch/share/cmake" "$SITE/torch/test" "$SITE/bin"
# torch's DLLs need the C++ runtime (MSVCP140.dll), which PCs without the Visual C++
# redistributable lack. numpy ships Microsoft's DLL under a hashed name: copy it under the
# real one next to torch's DLLs and python.exe.
msvcp=$(ls "$SITE"/numpy.libs/msvcp140-*.dll | head -n 1)
[ -n "$msvcp" ] || { echo "no msvcp140 in numpy.libs"; exit 1; }
cp "$msvcp" "$SITE/torch/lib/msvcp140.dll"
cp "$msvcp" "$STAGE/python/msvcp140.dll"
# static link libraries and debug symbols (~130 MB): only the DLLs are used at runtime
find "$STAGE/python" \( -name "*.lib" -o -name "*.pdb" \) -type f -delete
find "$SITE" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "$SITE" -type d \( -name tests -o -name test \) -path "*/numpy/*" -prune -exec rm -rf {} +

# 3) engine + models
mkdir -p "$STAGE/engine"
cp "$ROOT/detector.py" "$ROOT/feedback.py" "$ROOT/lang.py" "$ROOT/server.py" "$ROOT/launcher.py" \
   "$ROOT/ui.html" "$ROOT/calibration.json" "$STAGE/engine/"
ditto "$MODELS" "$STAGE/models"
cp "$APP_DIR/win/AI Detector.bat" "$STAGE/"
cp "$APP_DIR/win/README.txt" "$STAGE/ПРОЧТИ МЕНЯ - READ ME FIRST.txt"

# 4) precompile with a Python 3.12 (bytecode is platform-independent); unchecked-hash
#    so Windows never re-validates it against zip-rounded timestamps
#    (-s/-p: no path from this Mac inside the bytecode)
"$ROOT/dist/bundle/python/bin/python3" -m compileall -q -j 0 --invalidation-mode unchecked-hash \
  -s "$W" -p "C:\\AI Detector" "$STAGE/python/Lib" "$STAGE/engine" >/dev/null || true

# Windows' classic 260-character path limit: report the longest path inside the folder
longest=$(cd "$W" && find "AI Detector" | awk 'length > m { m = length; p = $0 } END { print m, p }')
echo "longest path inside zip: $longest"

# 5) zip
# Python's zipfile marks non-ASCII names as UTF-8, so Windows shows the Russian README name
# correctly (ditto's zips show it garbled)
rm -f "$OUT"
"$ROOT/.venv/bin/python" - "$W" "$OUT" <<'PY'
import os, sys, zipfile
root, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for d, _, files in os.walk(os.path.join(root, "AI Detector")):
        for f in sorted(files):
            p = os.path.join(d, f)
            z.write(p, os.path.relpath(p, root))
PY
size=$(stat -f %z "$OUT")
echo "zip: $OUT ($((size / 1024 / 1024)) MB)"
[ "$size" -lt 2000000000 ] || { echo "zip is over 2 GB"; exit 1; }
