#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/homebrew/bin:/Users/dad/.local/bin:$PATH"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR_DIR="$REPO_ROOT/.vendor/podcast-ad-tagger"
VENV_DIR="$REPO_ROOT/.venv-adtagger"

if [ ! -d "$VENDOR_DIR/.git" ]; then
  mkdir -p "$(dirname "$VENDOR_DIR")"
  git clone --depth 1 https://github.com/Q726kbXuN/podcast-ad-tagger.git "$VENDOR_DIR"
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python /opt/homebrew/bin/python3.12 "$VENV_DIR"
  else
    /opt/homebrew/bin/python3.12 -m venv "$VENV_DIR"
  fi
fi

# Apple Silicon CommandLineTools environments lack the standalone `metal` CLI;
# build llama-cpp-python against Accelerate/NEON so installation succeeds cleanly.
export CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_ACCELERATE=ON"
export FORCE_CMAKE=1

if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$VENV_DIR/bin/python" -e "$VENDOR_DIR/python"
else
  "$VENV_DIR/bin/pip" install -e "$VENDOR_DIR/python"
fi

"$VENV_DIR/bin/adstrip" --help >/dev/null
echo "podcast-ad-tagger installed cleanly in $VENV_DIR"
