# Live-CC on macOS

This guide covers setup, ScreenCaptureKit permissions, native desktop audio capture, and macOS-specific behavior for **Live-CC**.

> For Linux instructions, see [LINUX.md](LINUX.md).

## System Requirements

- **OS**: **macOS 13 (Ventura) or later** (required for native `ScreenCaptureKit` desktop audio capture on both Apple Silicon and Intel Macs).
- **Python & `tkinter`**: Python **3.10+** with Tk support (e.g., `brew install python@3.13 python-tk@3.13`).
- **Xcode Command Line Tools**: Provides `swiftc` to compile the bundled native ScreenCaptureKit helper (`src/live_cc/native/macos_system_audio.swift`):
  ```bash
  xcode-select --install
  ```
- **FFmpeg (for microphones or virtual loopback devices)**:
  ```bash
  brew install ffmpeg
  ```

## Quick Start

### Option 1: Finder Double-Click

Double-click **`Live-CC.command`** in Finder (it runs `./run.sh` in Terminal).

> If macOS blocks a downloaded `.command` file, right-click **`Live-CC.command`** → **Open**, or run `./run.sh` from Terminal.

### Option 2: Terminal (`./run.sh`)

```bash
# Auto-setup .venv, compile bin/live-cc-macos-audio, and launch Live-CC:
./run.sh

# Pre-build/setup only without opening the window:
./run.sh --setup

# Portable mode (keeps config.json, models/, and transcripts/ inside this folder):
./run.sh --portable
```

### Manual `pip` / `venv` Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
live-cc
```

When launched via `live-cc` outside `./run.sh`, [`macos_audio.py`](../src/live_cc/macos_audio.py) compiles `live-cc-macos-audio` automatically on first Desktop Audio capture and stores it in `bin/live-cc-macos-audio` (or `~/.cache/live-cc/bin/live-cc-macos-audio`). You can also override the binary path with `LIVE_CC_MACOS_AUDIO_BIN`.

## Native Audio Capture & macOS Permissions

### System / Desktop Audio (Zero Virtual Driver Required)

- On **macOS 13+**, **Desktop Audio (Auto)** uses the native Swift helper [`macos_system_audio.swift`](../src/live_cc/native/macos_system_audio.swift) via Apple's **ScreenCaptureKit** framework (`SCStream`) to capture `16 kHz` mono PCM system audio while excluding Live-CC's own process. No BlackHole or Soundflower install is required.
- The first time you press **▶ Start** with **Desktop Audio (Auto)**, macOS prompts for **Screen & System Audio Recording** permission:
  1. Open **System Settings → Privacy & Security → Screen & System Audio Recording**.
  2. Enable the toggle for your terminal app (e.g., **Terminal**, **iTerm2**, **Ghostty**, or IDE).
  3. Restart the terminal/Live-CC so macOS applies the permission.

### Microphones & Virtual Loopback Devices

- Microphones (and optional virtual audio drivers such as BlackHole, Soundflower, or VB-Cable) are discovered via `ffmpeg -f avfoundation -list_devices true -i ""` (or optional `sounddevice`).
- Grant **Microphone** permission to your terminal app in **System Settings → Privacy & Security → Microphone** when capturing from a mic.
- If `swiftc` is unavailable, Live-CC falls back to any detected AVFoundation loopback device (such as BlackHole) via `ffmpeg`.
- Inspect detected sources from Terminal:

```bash
./run.sh --list-sources
```

## Inference & Hardware Notes on macOS

- **CPU (`int8`) inference**: `CTranslate2` (used by `faster-whisper`) is not compiled with Apple Silicon Metal (`mps`) support, so macOS runs Whisper inference on CPU (`int8`) on both Apple Silicon and Intel Macs. Choosing `mps` in the `Device` dropdown safely falls back to `cpu`.
- For lowest latency on CPU, `small` (default) or `base` in **Fast English CC Only** mode is recommended.

## Storage Locations

- **Standard mode (default)**:
  - Config: `~/.config/live-cc/config.json` (respects `XDG_CONFIG_HOME`)
  - Whisper model cache: `~/.cache/live-cc/models/` (respects `XDG_CACHE_HOME`)
  - Saved transcripts: `~/.local/share/live-cc/transcripts/` (respects `XDG_DATA_HOME`)
- **Portable mode** (`--portable`, `LIVE_CC_PORTABLE=1`, or a `.portable` file in the repo root):
  - Keeps `config.json`, `models/`, and `transcripts/` directly in the application directory.

## macOS Limitations & Troubleshooting

- **macOS 13+ required for native desktop audio**: Earlier macOS versions lack ScreenCaptureKit audio capture and require a virtual loopback device (e.g., `brew install blackhole-2ch`) with `ffmpeg`.
- **No GPU/MPS acceleration**: Apple Silicon GPU (`mps`) acceleration is not available in upstream `CTranslate2`; large models (`medium`, `large-v3`) may lag behind real time.
- **No audio captured after granting Screen Recording permission**: Fully quit and reopen Terminal / Live-CC after toggling **Screen & System Audio Recording** in System Settings.
- **Only `Desktop Audio (Auto)` appears / no mics listed**: Install `ffmpeg` (`brew install ffmpeg`) so AVFoundation device enumeration is available.
- **`Error: Python 3.10+ with tkinter is required`**: Install Homebrew Python with Tk (`brew install python@3.13 python-tk@3.13`) and re-run `./run.sh`.
