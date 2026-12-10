#!/usr/bin/env bash
set -euo pipefail

# Cross-platform launcher & zero-friction bootstrapper for live-cc (Linux + macOS).
# Works from any directory or USB drive; auto-repairs foreign-OS .venv copies and
# compiles the native macOS ScreenCaptureKit audio helper when needed.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

USE_PORTABLE=0
INSTALL_CUDA=0
SETUP_ONLY=0
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --cuda)
            INSTALL_CUDA=1
            ;;
        --portable)
            USE_PORTABLE=1
            EXTRA_ARGS+=("$arg")
            ;;
        --setup)
            SETUP_ONLY=1
            ;;
        *)
            EXTRA_ARGS+=("$arg")
            ;;
    esac
done

if [[ "$USE_PORTABLE" -eq 1 ]]; then
    export LIVE_CC_PORTABLE=1
fi

OS_NAME="$(uname -s)"

find_tk_python() {
    local candidates=(
        "$HOME/.local/bin/python3.11"
        "$HOME/.local/bin/python3.12"
        "$HOME/.local/bin/python3.13"
        "/opt/homebrew/bin/python3.13"
        "/opt/homebrew/bin/python3.12"
        "/opt/homebrew/bin/python3.11"
        "/usr/local/bin/python3.12"
        "/usr/local/bin/python3.11"
        "$(command -v python3.12 2>/dev/null || true)"
        "$(command -v python3.11 2>/dev/null || true)"
        "$(command -v python3 2>/dev/null || true)"
    )
    local py
    for py in "${candidates[@]}"; do
        [[ -n "$py" && -x "$py" ]] || continue
        if "$py" -c "import sys, tkinter; assert sys.version_info >= (3, 10)" >/dev/null 2>&1; then
            echo "$py"
            return 0
        fi
    done
    return 1
}

venv_is_healthy() {
    local vpy="$SCRIPT_DIR/.venv/bin/python"
    [[ -x "$vpy" ]] || return 1
    "$vpy" -c "import sys, tkinter, live_cc, faster_whisper; assert sys.version_info >= (3, 10)" >/dev/null 2>&1
}

ensure_macos_helper() {
    [[ "$OS_NAME" == "Darwin" ]] || return 0
    local src="$SCRIPT_DIR/src/live_cc/native/macos_system_audio.swift"
    local bin="$SCRIPT_DIR/bin/live-cc-macos-audio"
    [[ -f "$src" ]] || return 0
    if [[ -x "$bin" && "$bin" -nt "$src" ]]; then
        return 0
    fi
    if ! command -v swiftc >/dev/null 2>&1; then
        return 0
    fi
    mkdir -p "$SCRIPT_DIR/bin"
    local clang_cache
    clang_cache="$(mktemp -d "${TMPDIR:-/tmp}/live-cc-clang-cache.XXXXXX")"
    echo "[live-cc] Compiling native macOS desktop audio helper..."
    local build_status=0
    swiftc -O \
        -module-cache-path "$clang_cache" \
        -parse-as-library \
        "$src" \
        -framework ScreenCaptureKit \
        -framework CoreMedia \
        -framework AudioToolbox \
        -framework AVFoundation \
        -o "$bin" || build_status=$?
    rm -rf "$clang_cache"
    if [[ "$build_status" -ne 0 ]]; then
        return "$build_status"
    fi
    chmod +x "$bin"
}

bootstrap_venv() {
    local py
    py="$(find_tk_python)" || {
        echo "Error: Python 3.10+ with tkinter is required." >&2
        if [[ "$OS_NAME" == "Darwin" ]]; then
            echo "Install with Homebrew: brew install python@3.13 python-tk@3.13" >&2
        fi
        exit 1
    }

    if [[ -d "$SCRIPT_DIR/.venv" ]]; then
        echo "[live-cc] Replacing incompatible or incomplete .venv using $py..."
        rm -rf "$SCRIPT_DIR/.venv"
    else
        echo "[live-cc] Creating local .venv using $py..."
    fi

    "$py" -m venv "$SCRIPT_DIR/.venv"
    "$SCRIPT_DIR/.venv/bin/python" -m pip install --upgrade pip >/dev/null
    if [[ "$INSTALL_CUDA" -eq 1 && "$OS_NAME" != "Darwin" ]]; then
        "$SCRIPT_DIR/.venv/bin/python" -m pip install -e ".[cuda]"
    else
        "$SCRIPT_DIR/.venv/bin/python" -m pip install -e .
    fi
}

if [[ "$OS_NAME" == "Darwin" ]]; then
    ensure_macos_helper
fi

if command -v uv >/dev/null 2>&1 && [[ "$SETUP_ONLY" -eq 0 ]]; then
    if venv_is_healthy || uv run python -c "import tkinter" >/dev/null 2>&1; then
        if [[ "$INSTALL_CUDA" -eq 1 && "$OS_NAME" != "Darwin" ]]; then
            exec uv run --extra cuda live-cc ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
        else
            exec uv run live-cc ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
        fi
    fi
fi

if ! venv_is_healthy; then
    bootstrap_venv
fi

if [[ "$SETUP_ONLY" -eq 1 ]]; then
    echo "[live-cc] Setup complete."
    exit 0
fi

if [[ -x "$SCRIPT_DIR/.venv/bin/live-cc" ]]; then
    exec "$SCRIPT_DIR/.venv/bin/live-cc" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
else
    exec "$SCRIPT_DIR/.venv/bin/python" -m live_cc ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi
