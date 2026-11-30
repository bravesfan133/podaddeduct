#!/bin/sh
# Run PodAdDeduct natively on Apple Silicon (Metal/MLX GPU + Homebrew FFmpeg).
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
cd "$DIR"
exec "$DIR/.venv/bin/python" -m podaddeduct "$@"
