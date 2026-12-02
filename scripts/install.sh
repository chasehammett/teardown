#!/usr/bin/env bash
# Teardown installer for macOS / Linux. Creates .venv in the repo and installs everything.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3.11 python3.13 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
[ -n "$PY" ] || { echo "Python 3.10+ not found. Install it (brew install python@3.12) and re-run."; exit 1; }
"$PY" -c 'import sys; assert sys.version_info >= (3,10), "need Python 3.10+"'
echo "Using $("$PY" --version)"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo
  echo "!! ffmpeg not found. It's needed to read mp3/m4a/webm."
  if command -v brew >/dev/null 2>&1; then
    echo "   Installing with Homebrew..."; brew install ffmpeg
  else
    echo "   Install it (macOS: brew install ffmpeg, Ubuntu: sudo apt install ffmpeg) then re-run."
  fi
fi

"$PY" -m venv .venv
. .venv/bin/activate
python -m pip install -U pip wheel >/dev/null
echo "Installing Teardown + stems + MIDI + URL import (PyTorch is a big download)..."
pip install -e ".[all]"
pip install --no-deps "basic-pitch>=0.4"

echo
echo "Checking engines..."
python - <<'EOF'
from teardown.server import capabilities
c = capabilities()
for k in ("demucs", "basic_pitch", "url_import", "ffmpeg"):
    print(f"  {'ok ' if c[k] else 'MISSING'}  {k}")
print(f"  device: {c['device']}")
EOF

echo
echo "Done. Start it with:"
echo "  source .venv/bin/activate && teardown serve"
echo "Then open http://127.0.0.1:8765  (first song downloads the Demucs model, ~80 MB)"
