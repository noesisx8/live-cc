# Live-CC on Linux

This guide covers setup, desktop audio capture, NVIDIA CUDA acceleration, and Linux-specific behavior for **Live-CC**.

> For macOS instructions, see [MACOS.md](MACOS.md).

## System Requirements

- **OS / Audio Stack**: Linux with **PipeWire** (`pipewire-pulse`) or **PulseAudio** providing `pactl` and `parec` (typically via `pulseaudio-utils`), or `ffmpeg` with PulseAudio input support.
- **Python & GUI**: Python **3.10+** with `tkinter` installed (for example `sudo apt install python3-tk` on Debian/Ubuntu, or `python3-tkinter` on Fedora).
- **Optional GPU**: NVIDIA GPU with up-to-date Linux drivers supporting CUDA 12 if using `--cuda`.

## Quick Start (`./run.sh`)

From the repository root:

```bash
# Auto-setup .venv (CPU mode) & launch Live-CC:
./run.sh

# Pre-create .venv without opening the GUI:
./run.sh --setup

# Enable NVIDIA GPU acceleration (installs CUDA 12 runtime wheels, ~1.3 GB):
./run.sh --cuda

# Portable mode (keeps config.json, models/, and transcripts/ inside this folder):
./run.sh --portable
```

`./run.sh` uses `uv` if installed, or bootstraps a local `.venv` using a Python 3.10+ interpreter with `tkinter` support (automatically replacing an incompatible `.venv`, such as one copied from macOS on a shared USB drive).

### Manual `pip` / `venv` Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .            # CPU mode
# or:
pip install -e ".[cuda]"    # NVIDIA GPU mode (CUDA 12 runtime wheels)
live-cc
```

## Desktop Audio & Microphone Capture

1. Live-CC calls `pactl get-default-sink` (falling back to `pactl info`) and `pactl -f json list sources` (falling back to `pactl list sources`) to discover output monitors (`<sink>.monitor`) and microphones.
2. When **Desktop Audio (Auto)** is selected, Live-CC streams `16 kHz` mono `s16le` PCM from `<default_sink>.monitor` (or `@DEFAULT_MONITOR@`).
3. Audio capture uses `parec` when available, falling back to `ffmpeg -f pulse`, and finally the optional `sounddevice` backend (`pip install -e ".[sounddevice]"`).
4. Inspect detected sources from the terminal at any time:

```bash
./run.sh --list-sources
```

## NVIDIA GPU Acceleration (`--cuda`)

- Installing the `[cuda]` extra downloads `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` runtime wheels directly inside the virtual environment.
- At startup, [`cuda_loader.py`](../src/live_cc/cuda_loader.py) preloads those `.so` libraries with `RTLD_GLOBAL`, so no system-wide CUDA toolkit install or manual `LD_LIBRARY_PATH` export is required.
- When CUDA and cuBLAS/cuDNN load successfully, Whisper runs on `cuda` (`float16`); if CUDA initialization fails or libraries are missing, Live-CC automatically falls back to `cpu` (`int8`).

## Storage Locations

- **Standard mode (default)**:
  - Config: `~/.config/live-cc/config.json` (respects `XDG_CONFIG_HOME`)
  - Whisper model cache: `~/.cache/live-cc/models/` (respects `XDG_CACHE_HOME`)
  - Saved transcripts: `~/.local/share/live-cc/transcripts/` (respects `XDG_DATA_HOME`)
- **Portable mode** (`--portable`, `LIVE_CC_PORTABLE=1`, or a `.portable` file in the repo root):
  - Keeps `config.json`, `models/`, and `transcripts/` directly in the application directory.

## Linux Limitations & Troubleshooting

- **Wayland vs. X11 window behavior**: Under some Wayland compositors, Tkinter `Pin` (`-topmost`), borderless `Overlay` (`overrideredirect`), and window coordinate placement (`window_geometry`) may be restricted or behave differently than under X11 / XWayland.
- **`Error: Python 3.10+ with tkinter is required`**: Install your distribution's Tk bindings (`python3-tk` / `tk`), then re-run `./run.sh`.
- **No desktop audio sources listed**: Verify your audio server is running (`pactl info`) and `parec` (from `pulseaudio-utils`) or `ffmpeg` is on your `PATH`.
- **Slow inference on CPU**: Use `--model tiny` or `--model base`, or switch mode to **Fast English CC Only** (single-pass translation instead of two-pass transcribe + translate).
