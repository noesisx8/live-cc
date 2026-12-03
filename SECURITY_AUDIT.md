# Dependency & Security Audit (`live-cc`)

**Audit Date:** 2026-12-02  
**Tooling:** `pip-audit 2.10.1` against PyPI vulnerability database (`uv run --extra dev pip-audit`)

## Core Runtime Dependencies

| Package | Version | Purpose | Audit Result |
| --- | --- | --- | --- |
| `faster-whisper` | `1.2.1` | Local Whisper ASR & translation (`CTranslate2`) + Silero VAD | 0 known vulnerabilities |
| `numpy` | `2.5.5` | PCM audio buffer & RMS energy calculations | 0 known vulnerabilities |
| `ctranslate2` (transitive) | `4.9.1` | C++ inference engine | 0 known vulnerabilities |
| `onnxruntime` (transitive) | `1.32.0` | Local Silero VAD inference | 0 known vulnerabilities |
| `av` (transitive) | `19.0.2` | Audio/media decoding support required by `faster-whisper` | 0 known vulnerabilities |
| `huggingface-hub` (transitive) | `2.5.0` | Model download/cache management (`--offline` disables network) | 0 known vulnerabilities |
| `tokenizers` (transitive) | `0.23.3` | Whisper tokenizer | 0 known vulnerabilities |

## Optional Extras Audited

- **`[cuda]`**: `nvidia-cublas-cu12` (`12.9.3.13`), `nvidia-cudnn-cu12` (`9.28.1.4`), `nvidia-cuda-nvrtc-cu12` (`12.9.86`) — **0 known vulnerabilities**.
- **`[dev]`**: `pytest` (`9.2.0`), `pip-audit` (`2.10.1`) — **0 known vulnerabilities**.
- **GUI**: Uses Python standard library `tkinter` (`0` third-party GUI dependencies).
- **Audio Capture**: Uses system `pactl` / `parec` (Linux), the local `live-cc-macos-audio` ScreenCaptureKit helper (compiled via `swiftc` on macOS 13+), or `ffmpeg` (`pulse` / `avfoundation`) invoked via `subprocess` with explicit argument arrays (`shell=False`), plus optional `sounddevice`.

## Privacy & Hardening Summary

- **100% Local Processing**: Spoken audio and transcribed/translated text never leave the local machine; no third-party translation APIs or telemetry are used.
- **No Shell Execution**: All external audio/build commands (`pactl`, `parec`, `ffmpeg`, `swiftc`, `live-cc-macos-audio`) use argument-list `subprocess` invocations without a shell.
- **Offline Support**: Pass `--offline` after downloading a model once to block all HuggingFace Hub network requests.
- **Atomic & Private Temp Writes**: `config.json` and the compiled macOS audio helper are written via temporary files + atomic rename (`replace()`), and Swift compiler module caches use private `mktemp -d` / `tempfile.TemporaryDirectory()` directories rather than fixed `/tmp` paths.
