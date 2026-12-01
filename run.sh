#!/usr/bin/env bash
set -euo pipefail

# Portable launcher for live-cc.
# Works from any directory or USB drive; prefers uv if available,
# otherwise falls back to a local .venv or system python3.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

USE_PORTABLE=0
EXTRA_ARGS=()
INSTALL_CUDA=0

for arg in "$@"; do
    case "$arg" in
        --cuda)
            INSTALL_CUDA=1
            ;;
        --portable)
            USE_PORTABLE=1
            EXTRA_ARGS+=("$arg")
            ;;
        *)
            EXTRA_ARGS+=("$arg")
            ;;
    esac
done

if [[ "$USE_PORTABLE" -eq 1 ]]; then
    export LIVE_CC_PORTABLE=1
fi

if command -v uv >/dev/null 2>&1; then
    if [[ "$INSTALL_CUDA" -eq 1 ]]; then
        exec uv run --extra cuda live-cc "${EXTRA_ARGS[@]}"
    else
        exec uv run live-cc "${EXTRA_ARGS[@]}"
    fi
elif [[ -x "$SCRIPT_DIR/.venv/bin/live-cc" ]]; then
    exec "$SCRIPT_DIR/.venv/bin/live-cc" "${EXTRA_ARGS[@]}"
elif [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    exec "$SCRIPT_DIR/.venv/bin/python" -m live_cc "${EXTRA_ARGS[@]}"
else
    exec python3 -m live_cc "${EXTRA_ARGS[@]}"
fi
