<img width="857" height="242" alt="live-cc-bannerrdme" src="https://github.com/user-attachments/assets/6b920129-abc7-4ebc-bcad-0cbc04f2cc3a" />

# Live-CC

Portable, 100% local real-time **speech transcription & English translation** closed-caption overlay for desktop audio (streams, calls, videos) and microphones on Linux and macOS.

## What It Does

Live-CC captures live audio from your system output or microphone, segments speech locally, runs OpenAI Whisper inference via [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (`CTranslate2`), and renders live captions in a dark floating `tkinter` overlay window:

1. **Audio Capture (`16 kHz` mono PCM)**:
   - **Linux**: PipeWire / PulseAudio monitor & microphone capture via `pactl` + `parec` (or `ffmpeg` fallback) — see [docs/LINUX.md](docs/LINUX.md).
   - **macOS (13+)**: Driverless system audio via the bundled native **ScreenCaptureKit** Swift helper (`live-cc-macos-audio`), plus `ffmpeg` (`avfoundation`) for microphones and virtual loopback devices — see [docs/MACOS.md](docs/MACOS.md).
   - **Fallback**: Optional `sounddevice` backend (`pip install -e ".[sounddevice]"`) for systems with a configured loopback/virtual input device.
2. **Streaming Speech Segmentation**:
   - Uses an adaptive RMS energy Voice Activity Detector (`StreamingVADSegmenter`) with a `180 ms` pre-roll, periodic interim caption previews while someone is speaking, and pause-based finalization (plus Silero VAD filtering on finalized segments).
3. **Local Whisper Transcription & English Translation**:
   - **Translate -> EN (+ Original)** *(default)*: Detects the spoken language and transcribes it; if high-confidence ASCII English is detected, it displays the English caption directly. For non-English speech, it runs a second Whisper pass to translate into English and displays the **English translation** with the **original spoken text** underneath.
   - **Fast English CC Only**: Single-pass speech-to-English translation (lower latency and CPU load; omits foreign-language original lines).
   - **Transcribe / Dictate Only**: Single-pass transcription in the spoken or selected language without translating.
4. **Floating Overlay & Export**:
   - Always-on-top `Pin` toggle, draggable borderless `Overlay` mode, adjustable opacity (`0.50`–`1.00`), font sizing (`A-`/`A+`), live RMS audio level bar, clipboard `Copy`, and timestamped `.txt` export (`Save TXT`).
   - **Portable Mode**: Pass `--portable` (or set `LIVE_CC_PORTABLE=1`, or create a `.portable` file in the repo root) to store `config.json`, `models/`, and `transcripts/` in the project folder instead of `~/.config/live-cc/`, `~/.cache/live-cc/`, and `~/.local/share/live-cc/`.

## Platform Guides (Linux & macOS)

Platform setup, audio permissions, hardware acceleration, and troubleshooting are documented separately for each OS:

- **Linux Guide**: [docs/LINUX.md](docs/LINUX.md) — PipeWire/PulseAudio setup, `./run.sh --cuda` NVIDIA acceleration, XDG/portable paths, and Wayland/X11 notes.
- **macOS Guide**: [docs/MACOS.md](docs/MACOS.md) — macOS 13+ ScreenCaptureKit setup, `Live-CC.command`, Privacy & Security permissions, `ffmpeg` mics/BlackHole, and Apple Silicon CPU notes.

### Quick Launch Summary

- **Linux**:
  ```bash
  ./run.sh            # CPU mode
  ./run.sh --cuda     # NVIDIA GPU (CUDA 12 runtime wheels)
  ```
- **macOS**:
  ```bash
  ./run.sh            # Builds native ScreenCaptureKit helper & launches
  ```
  Or double-click **`Live-CC.command`** in Finder (see [docs/MACOS.md](docs/MACOS.md) for permissions).

## Performance Update

For recent caption performance changes, model observations, and a playback checklist, see [Live caption performance update](docs/PERFORMANCE.md).

## CLI Options

- `--portable`: Store `config.json`, `models/`, and `transcripts/` inside the app directory.
- `--offline`: Only load locally cached Whisper models (blocks HuggingFace Hub network requests).
- `--autostart`: Start capturing desktop audio immediately on launch.
- `--model {tiny,base,small,medium,large-v3}`: Override Whisper model size (`small` is the default).
- `--list-sources`: Print detected desktop audio monitors and microphones and exit.

## Limitations

- **English-only translation target**: Whisper's `translate` task translates speech **into English only**; it cannot translate English into other languages or translate between two non-English languages. The `Stream Lang` selector exposes 20 curated spoken languages plus `Auto-detect`.
- **Hardware acceleration limits**:
  - **Linux**: NVIDIA GPU acceleration (`cuda` / `float16`) requires a compatible NVIDIA GPU and CUDA 12 runtime wheels (`./run.sh --cuda`). CPU-only Linux machines run `int8`.
  - **macOS**: `CTranslate2` does not ship with Apple Silicon MPS support, so macOS runs inference on CPU (`int8`); selecting `mps` safely falls back to `cpu`. Larger models (`medium`, `large-v3`) may lag behind real time on CPU.
- **First-run model download**: All audio capture and inference happen locally with no cloud APIs, but Whisper model weights are downloaded from HuggingFace Hub on first run for a given model size unless already cached and launched with `--offline`.
- **Streaming latency & chunking trade-offs**:
  - `Translate -> EN (+ Original)` runs **two Whisper passes** on non-English speech (transcribe then translate), roughly doubling inference time compared to `Fast English CC Only`.
  - Audio is segmented on silence pauses (`silence_ms`, default `550 ms`) and force-split at `max_utterance_s` (default `9.0 s`), so long uninterrupted speech can split mid-sentence. The default preview interval is `1.4 s`. Pending previews can be replaced or skipped as speech continues, and their wording can change before finalizing.
  - Advanced VAD/timing parameters (`silence_ms`, `max_utterance_s`, `interim_interval_s`, `energy_threshold`, `offline_only`) are edited in `config.json` rather than exposed as GUI controls.
- **Single-stream transcription & Whisper accuracy**: There is no speaker diarization—overlapping speakers are transcribed together without speaker labels. Background music, heavy noise, overlapping voices, accents, slang, or proper nouns can reduce accuracy or occasionally produce Whisper hallucinations (even with Silero VAD and boilerplate/repetition filtering).
- **Platform & window-manager caveats**:
  - **Linux**: Requires PipeWire/PulseAudio (`pactl` + `parec`, or `ffmpeg`) and `tkinter`. On some Wayland compositors, `Pin` (`-topmost`) and borderless `Overlay` (`overrideredirect`) positioning behave differently than on X11. See [docs/LINUX.md](docs/LINUX.md).
  - **macOS**: Native driverless system audio requires macOS 13+, Xcode Command Line Tools (`swiftc`), and **Screen & System Audio Recording** permission; microphone capture requires `ffmpeg` (or `sounddevice`) and **Microphone** permission. See [docs/MACOS.md](docs/MACOS.md).
  - **Windows**: Not natively supported out of the box (`run.sh` is Linux/macOS bash, and there is no built-in WASAPI loopback backend). Windows usage is untested and would require a manual Python setup with `pip install -e ".[sounddevice]"` and a virtual loopback device (such as VB-Cable or Stereo Mix).

## Dependency & Security Verification

Run the test suite and vulnerability audit locally:

```bash
uv run --extra dev pytest -v
uv run --extra dev pip-audit
```

See [SECURITY_AUDIT.md](SECURITY_AUDIT.md) for the dependency audit and security hardening summary.

## License

Licensed under the [MIT License](LICENSE).

Core dependencies (`faster-whisper`, `ctranslate2`, `onnxruntime`, and OpenAI Whisper model weights) are MIT-licensed; see package metadata for transitive dependencies. Installing the optional `[cuda]` extra downloads NVIDIA CUDA runtime libraries (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) subject to NVIDIA's license terms.
