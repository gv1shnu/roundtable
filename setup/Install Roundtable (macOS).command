#!/bin/bash
# Roundtable installer for macOS (Apple silicon). Downloads Python, the libraries, Ollama, the
# AI models and the voices. Safe to run again: finished steps are skipped.
set -o pipefail
cd "$(dirname "$0")" || exit 1
ROOT="$(pwd)"
PY="$ROOT/runtime/python/bin/python3"
PY_URL="https://github.com/astral-sh/python-build-standalone/releases/download/20261211/cpython-3.12.16%2B20261211-aarch64-apple-darwin-install_only.tar.gz"
PY_SHA="d23c2f686408b109ed02e3ad3aa23cbd7dcc2da2cc98b52a7992f1b368a74d97"
export PYTHONNOUSERSITE=1

pause() { [ -n "$NO_PAUSE" ] || read -r -p "Press Return to close." _; }
fail() { echo; echo "Setup stopped: $1"; echo "Fix the problem and run this file again; finished steps are kept."; pause; exit 1; }

echo "== Roundtable installer =="
echo "Folder: $ROOT"
[ "$(uname -m)" = "arm64" ] || fail "this Mac has an Intel processor. The installer needs Apple silicon (M1 or newer)."
[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 14 ] || fail "this needs macOS 14 or newer."
mkdir -p "$ROOT/runtime"
xattr -dr com.apple.quarantine "$ROOT" 2>/dev/null

if [ ! -x "$PY" ]; then
  echo "- Downloading Python..."
  TAR="$ROOT/runtime/python.tar.gz"
  curl -fL --retry 3 --progress-bar -o "$TAR" "$PY_URL" || fail "could not download Python."
  echo "$PY_SHA  $TAR" | shasum -a 256 -c - >/dev/null || { rm -f "$TAR"; fail "the Python download is damaged."; }
  tar -xzf "$TAR" -C "$ROOT/runtime" || fail "could not unpack Python."
  rm -f "$TAR"
fi

echo "- Installing the libraries (several minutes)..."
"$PY" -m pip install -q --disable-pip-version-check --no-warn-script-location -r "$ROOT/setup/requirements-macos.txt" \
  || fail "could not install the libraries."
"$PY" "$ROOT/setup/setup_app.py" || fail "see the message above."

echo
echo "Installed. Next: double-click \"Start Roundtable (macOS).command\"."
pause
