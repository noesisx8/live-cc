# Live-CC

Portable, 100% local real-time **voice transcription & English translation** closed-caption overlay for desktop audio (streams, cams, videos) and microphones.

## Features

- **Desktop Audio Loopback (Zero Setup on PipeWire/PulseAudio)**: Automatically detects your default audio output monitor (`<default_sink>.monitor`) via `pactl`/`parec`, plus any other monitors or microphones.
- **Automatic Language Detection & English Translation**:
  - **Translate -> EN (+ Original)**: Speaks English? Displays clean English captions. Speaks Spanish, Japanese, Korean, Russian, Romanian, French, etc.? Automatically detects the language and displays the **English translation** plus the **original spoken text** underneath.
  - **Fast English CC Only**: Single-pass speech-to-English translation (great for CPU-only machines).
  - **Transcribe / Dictate Only**: Same-language transcription without translating.
- **Floating Closed-Caption Overlay**:
  - Always-on-top pin toggle (`Pin`), adjustable opacity, font sizing (`A-`/`A+`), and a draggable borderless `Overlay` mode.
  - Live audio level bar & speech activity indicator.
  - Copy to clipboard or export timestamped `.txt` transcripts.
- **100% On-Device & Private**: Powered locally by `faster-whisper` (`CTranslate2`) + Silero VAD. No API keys, no cloud audio uploads.
- **Portable**: Run directly from any folder or USB drive with `--portable` (or `LIVE_CC_PORTABLE=1`, or by creating a `.portable` file in this directory) to keep `config.json`, `models/`, and `transcripts/` self-contained inside the folder.

## Quick Start

### Using `uv` (recommended, zero manual venv setup)

```bash
# CPU mode (smallest footprint, ~105 MB dependencies):
./run.sh

# NVIDIA GPU acceleration (CUDA 12 runtime wheels, ~1.3 GB):
./run.sh --cuda

# Self-contained portable mode (keeps config & downloaded models in ./):
./run.sh --portable
```

### Using standard `pip` / `venv`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .            # or `pip install -e ".[cuda]"` for NVIDIA GPU
live-cc
```

## CLI Options

- `--portable`: Store `config.json`, `models/`, and `transcripts/` in the app folder.
- `--offline`: Only load locally cached Whisper models (no HuggingFace network download).
- `--autostart`: Start capturing desktop audio immediately on launch.
- `--model {tiny,base,small,medium,large-v3}`: Override model size (`small` is the default).
- `--list-sources`: Print detected desktop audio monitors and microphones and exit.

## System Requirements

- **Linux (PipeWire / PulseAudio)**: `pactl` and `parec` (usually pre-installed via `pulseaudio-utils` / `pipewire-pulse`), or `ffmpeg`, and Python `tkinter`.
- **Other OS / Fallback**: Install optional `sounddevice` (`pip install -e ".[sounddevice]"`) with a loopback/virtual audio device.

## Dependency & Security Verification

Run the test suite and vulnerability audit locally:

```bash
uv run --extra dev pytest -v
uv run --extra dev pip-audit
```

See [SECURITY_AUDIT.md](SECURITY_AUDIT.md) for the dependency audit details.
