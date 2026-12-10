"""Desktop audio and microphone capture backends for Live-CC."""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_MS = 30
FRAME_SAMPLES = (SAMPLE_RATE * FRAME_MS) // 1000  # 480 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # s16le = 2 bytes per sample
MAX_CAPTURE_AGE_S = 0.5


@dataclass(frozen=True)
class CapturedFrame:
    samples: np.ndarray
    captured_at: float
    sequence: int


@dataclass(frozen=True)
class AudioSource:
    """Represents an audio capture source (desktop monitor or microphone)."""

    name: str
    description: str
    is_monitor: bool
    is_default_desktop: bool = False

    @property
    def display_label(self) -> str:
        if self.name == "auto":
            return f"Desktop Audio (Auto) - {self.description}"
        prefix = "Desktop" if self.is_monitor else "Mic"
        return f"[{prefix}] {self.description}"


def _run_cmd(args: list[str], timeout: float = 3.0) -> Optional[str]:
    """Execute a command safely without a shell and return stdout, or None on error."""
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def get_default_sink() -> Optional[str]:
    """Return the default PulseAudio/PipeWire sink name, if available."""
    if not shutil.which("pactl"):
        return None
    out = _run_cmd(["pactl", "get-default-sink"])
    if out:
        sink = out.strip()
        if sink:
            return sink
    info = _run_cmd(["pactl", "info"])
    if info:
        for line in info.splitlines():
            if line.startswith("Default Sink:"):
                return line.split(":", 1)[1].strip()
    return None


def parse_pactl_sources_json(raw_json: str, default_sink: Optional[str]) -> list[AudioSource]:
    """Parse `pactl -f json list sources` output into AudioSource objects."""
    try:
        items = json.loads(raw_json)
    except ValueError:
        return []
    if not isinstance(items, list):
        return []

    default_monitor = f"{default_sink}.monitor" if default_sink else None
    sources: list[AudioSource] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        desc = str(item.get("description") or name).strip()
        monitor_of = str(item.get("monitor_source") or "").strip()
        is_monitor = name.endswith(".monitor") or bool(monitor_of)
        is_default_desktop = bool(default_monitor and name == default_monitor)
        sources.append(
            AudioSource(
                name=name,
                description=desc,
                is_monitor=is_monitor,
                is_default_desktop=is_default_desktop,
            )
        )
    return sources


def parse_pactl_sources_text(raw_text: str, default_sink: Optional[str]) -> list[AudioSource]:
    """Fallback parser for `pactl list sources` text output on older PulseAudio."""
    default_monitor = f"{default_sink}.monitor" if default_sink else None
    sources: list[AudioSource] = []
    current_name: Optional[str] = None
    current_desc: Optional[str] = None
    current_monitor_of: Optional[str] = None

    def flush() -> None:
        if not current_name:
            return
        is_monitor = current_name.endswith(".monitor") or bool(current_monitor_of)
        sources.append(
            AudioSource(
                name=current_name,
                description=current_desc or current_name,
                is_monitor=is_monitor,
                is_default_desktop=bool(default_monitor and current_name == default_monitor),
            )
        )

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if line.startswith("Source #"):
            flush()
            current_name = None
            current_desc = None
            current_monitor_of = None
        elif line.startswith("Name:"):
            current_name = line.split(":", 1)[1].strip()
        elif line.startswith("Description:"):
            current_desc = line.split(":", 1)[1].strip()
        elif line.startswith("Monitor of Sink:"):
            val = line.split(":", 1)[1].strip()
            if val and val.lower() != "n/a":
                current_monitor_of = val
    flush()
    return sources


def list_audio_sources() -> list[AudioSource]:
    """Discover available desktop-audio monitor and microphone sources."""
    sources: list[AudioSource] = []
    if shutil.which("pactl"):
        default_sink = get_default_sink()
        json_out = _run_cmd(["pactl", "-f", "json", "list", "sources"])
        if json_out:
            sources = parse_pactl_sources_json(json_out, default_sink)
        if not sources:
            text_out = _run_cmd(["pactl", "list", "sources"])
            if text_out:
                sources = parse_pactl_sources_text(text_out, default_sink)

        if sources:
            sources.sort(key=lambda s: (not s.is_default_desktop, not s.is_monitor, s.description.lower()))
            default_src = next((s for s in sources if s.is_default_desktop), None)
            auto_desc = default_src.description if default_src else "System Default Monitor"
            auto_entry = AudioSource(
                name="auto",
                description=auto_desc,
                is_monitor=True,
                is_default_desktop=True,
            )
            return [auto_entry, *sources]

    # Optional cross-platform fallback if sounddevice is installed.
    try:
        import sounddevice as sd  # type: ignore[import-not-found]

        devices = sd.query_devices()
        for idx, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) > 0:
                name = str(dev.get("name", f"Device {idx}"))
                is_mon = "monitor" in name.lower() or "loopback" in name.lower()
                sources.append(
                    AudioSource(
                        name=f"sd:{idx}",
                        description=name,
                        is_monitor=is_mon,
                        is_default_desktop=False,
                    )
                )
    except Exception:
        pass

    if not sources:
        sources.append(
            AudioSource(
                name="auto",
                description="Default System Audio",
                is_monitor=True,
                is_default_desktop=True,
            )
        )
    return sources


def resolve_capture_target(source_name: str) -> Optional[str]:
    """Resolve `'auto'` to the current default sink monitor name when possible."""
    if source_name and source_name != "auto":
        return source_name
    default_sink = get_default_sink()
    if default_sink:
        return f"{default_sink}.monitor"
    return "@DEFAULT_MONITOR@"


class AudioCaptureStream:
    """Streams 16 kHz mono float32 audio frames from desktop audio or mic."""

    def __init__(
        self,
        source_name: str = "auto",
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.source_name = source_name
        self.on_error = on_error
        self.frame_queue: queue.Queue[CapturedFrame] = queue.Queue(
            maxsize=int(MAX_CAPTURE_AGE_S * 1000 / FRAME_MS)
        )
        self._next_sequence = 0
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._sd_stream: object = None
        self.backend_name: str = "uninitialized"

    def start(self) -> None:
        """Start capturing audio frames in a background reader thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()

        target = resolve_capture_target(self.source_name)
        if target and target.startswith("sd:"):
            self._start_sounddevice(int(target.split(":", 1)[1]))
            return

        if shutil.which("parec"):
            self._start_subprocess(
                [
                    "parec",
                    f"--device={target}",
                    f"--rate={SAMPLE_RATE}",
                    f"--channels={CHANNELS}",
                    "--format=s16le",
                    "--latency-msec=30",
                    "--raw",
                ],
                backend="parec",
            )
            return

        if shutil.which("ffmpeg"):
            self._start_subprocess(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "pulse",
                    "-i",
                    target or "default",
                    "-ac",
                    str(CHANNELS),
                    "-ar",
                    str(SAMPLE_RATE),
                    "-f",
                    "s16le",
                    "pipe:1",
                ],
                backend="ffmpeg",
            )
            return

        self._start_sounddevice(None)

    def _start_subprocess(self, cmd: list[str], backend: str) -> None:
        self.backend_name = backend
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=FRAME_BYTES * 4,
        )
        self._thread = threading.Thread(
            target=self._read_subprocess_loop,
            name=f"audio-{backend}",
            daemon=True,
        )
        self._thread.start()

    def _read_subprocess_loop(self) -> None:
        proc = self._proc
        assert proc is not None
        stdout = proc.stdout
        if stdout is None:
            return

        buf = bytearray()
        while not self._stop_event.is_set():
            try:
                chunk = stdout.read(FRAME_BYTES)
            except Exception as exc:
                if not self._stop_event.is_set() and self.on_error:
                    self.on_error(f"Audio read error ({self.backend_name}): {exc}")
                break

            if not chunk:
                if not self._stop_event.is_set():
                    err_msg = ""
                    if proc.stderr is not None and proc.poll() is not None:
                        try:
                            err_msg = proc.stderr.read().decode("utf-8", errors="replace").strip()
                        except Exception:
                            err_msg = ""
                    if self.on_error:
                        detail = err_msg or f"{self.backend_name} exited unexpectedly"
                        self.on_error(f"Audio stream stopped: {detail}")
                break

            buf.extend(chunk)
            while len(buf) >= FRAME_BYTES:
                raw_frame = bytes(buf[:FRAME_BYTES])
                del buf[:FRAME_BYTES]
                samples = np.frombuffer(raw_frame, dtype=np.int16).astype(np.float32) / 32768.0
                self._enqueue_frame(samples)

    def _start_sounddevice(self, device_index: Optional[int]) -> None:
        try:
            import sounddevice as sd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "No supported audio backend found. Install PipeWire/PulseAudio `parec` "
                "(pulseaudio-utils) or install optional `sounddevice` support."
            ) from exc

        self.backend_name = "sounddevice"

        def callback(indata: np.ndarray, frames: int, _time: object, status: object) -> None:
            if self._stop_event.is_set():
                return
            if getattr(status, "input_overflow", False):
                self._next_sequence += 1
            mono = indata[:, 0].astype(np.float32, copy=True)
            self._enqueue_frame(mono)

        stream = sd.InputStream(
            device=device_index,
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            callback=callback,
        )
        self._sd_stream = stream
        stream.start()

    def _enqueue_frame(self, samples: np.ndarray) -> None:
        frame = CapturedFrame(samples, time.monotonic(), self._next_sequence)
        self._next_sequence += 1
        try:
            self.frame_queue.put_nowait(frame)
        except queue.Full:
            # Drop oldest frame so latency never builds up under load.
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frame_queue.put_nowait(frame)
            except queue.Full:
                pass

    def stop(self) -> None:
        """Stop capturing audio and release resources cleanly."""
        self._stop_event.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            except ProcessLookupError:
                pass

        if self._sd_stream is not None:
            try:
                self._sd_stream.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            finally:
                self._sd_stream = None

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if proc is not None:
            if self._thread is None or not self._thread.is_alive():
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        pipe.close()
            self._proc = None
        self._thread = None
