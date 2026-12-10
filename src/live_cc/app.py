"""Application orchestration, real-time pipeline controller, and CLI entry point."""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Optional

from live_cc.audio import MAX_CAPTURE_AGE_S, AudioCaptureStream, AudioSource, list_audio_sources
from live_cc.config import AppConfig, AppPaths, load_config, resolve_paths, save_config
from live_cc.engine import CaptionResult, SpeechEngine
from live_cc.vad import SpeechSegment, StreamingVADSegmenter


@dataclass(frozen=True)
class StatusEvent:
    state: str  # "idle" | "loading" | "listening" | "speaking" | "translating" | "error"
    message: str


@dataclass(frozen=True)
class LevelEvent:
    rms: float
    speaking: bool


@dataclass(frozen=True)
class CaptionEvent:
    result: CaptionResult


@dataclass(frozen=True)
class ErrorEvent:
    message: str


@dataclass(frozen=True)
class GapEvent:
    pass


UIEvent = StatusEvent | LevelEvent | CaptionEvent | ErrorEvent | GapEvent


class InferenceBacklog:
    """Keep ordered finals and at most one pending preview."""

    MAX_FINALS = 8
    MAX_FINAL_AGE_S = 3.0
    MAX_PREVIEW_AGE_S = 1.4

    def __init__(self) -> None:
        self._ready = threading.Condition()
        self._finals: deque[tuple[float, SpeechSegment]] = deque()
        self._preview: Optional[tuple[float, SpeechSegment]] = None
        self._closed = False

    def put(self, segment: SpeechSegment, now: float) -> bool:
        """Return whether an older final had to be dropped."""
        with self._ready:
            if segment.is_final:
                self._preview = None
                dropped = len(self._finals) == self.MAX_FINALS
                if dropped:
                    self._finals.popleft()
                self._finals.append((now, segment))
            else:
                if self._finals:
                    return False
                self._preview = (now, segment)
                dropped = False
            self._ready.notify()
            return dropped

    def take(self) -> tuple[Optional[SpeechSegment], bool, bool]:
        with self._ready:
            self._ready.wait_for(lambda: self._finals or self._preview or self._closed)
            now = time.monotonic()
            dropped = False
            while self._finals:
                queued_at, segment = self._finals.popleft()
                if now - queued_at <= self.MAX_FINAL_AGE_S:
                    return segment, dropped, False
                dropped = True
            preview, self._preview = self._preview, None
            if preview is not None and now - preview[0] <= self.MAX_PREVIEW_AGE_S:
                return preview[1], dropped, False
            return None, dropped, self._closed

    def discard_preview(self) -> None:
        with self._ready:
            self._preview = None

    def has_final(self) -> bool:
        with self._ready:
            return bool(self._finals)

    def close(self) -> None:
        with self._ready:
            self._closed = True
            self._preview = None
            self._ready.notify_all()


@dataclass
class CaptureSession:
    config: AppConfig
    stop: threading.Event = field(default_factory=threading.Event)
    backlog: InferenceBacklog = field(default_factory=InferenceBacklog)
    speaking: bool = False
    discontinuities: int = 0


class PipelineController:
    """Serialize capture sessions and keep model loads and cleanup off the UI thread."""

    def __init__(self, config: AppConfig, paths: AppPaths) -> None:
        self.config = config
        self.paths = paths
        self.ui_queue: queue.Queue[UIEvent] = queue.Queue()
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._requested: Optional[CaptureSession] = None
        self._visible: Optional[CaptureSession] = None
        self._level: Optional[LevelEvent] = None
        self._gap_reported = False
        self._engine: Optional[SpeechEngine] = None
        self._loaded_signature: Optional[tuple[str, str, bool]] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._requested is not None

    def _emit(self, session: CaptureSession, event: UIEvent) -> None:
        with self._lock:
            if self._visible is not session:
                return
            if session.stop.is_set() and isinstance(event, (LevelEvent, StatusEvent)):
                return
            if isinstance(event, LevelEvent):
                self._level = event
            elif isinstance(event, GapEvent):
                if not self._gap_reported:
                    self._gap_reported = True
                    self.ui_queue.put_nowait(event)
            else:
                self.ui_queue.put_nowait(event)

    def take_level(self) -> Optional[LevelEvent]:
        with self._lock:
            level, self._level = self._level, None
            return level

    def list_sources(self) -> list[AudioSource]:
        return list_audio_sources()

    def update_live_settings(self, config: AppConfig) -> None:
        with self._lock:
            self.config = config
            if self._requested is not None:
                self._requested.config = replace(config)

    def start(self) -> None:
        with self._lock:
            if self._requested is not None:
                return
            session = CaptureSession(replace(self.config))
            self._requested = self._visible = session
            self._level = LevelEvent(0.0, False)
            self._gap_reported = False
            while True:
                try:
                    self.ui_queue.get_nowait()
                except queue.Empty:
                    break
            self.ui_queue.put_nowait(StatusEvent("loading", "Preparing capture..."))
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="pipeline", daemon=True)
                self._worker.start()

    def stop(self) -> None:
        """Request shutdown. The capture worker releases its own resources."""
        with self._lock:
            if self._requested is not None:
                self._requested.stop.set()
                self._requested = None
                self._level = LevelEvent(0.0, False)
                self.ui_queue.put_nowait(StatusEvent("idle", "Paused"))

    def wait_for_shutdown(self, timeout: float) -> None:
        with self._lock:
            worker = self._worker
        if worker is not None:
            worker.join(timeout)

    def _run(self) -> None:
        while True:
            with self._lock:
                session = self._requested
                if session is None:
                    self._worker = None
                    return
            try:
                self._run_session(session)
            except Exception as exc:
                self._fail_session(session, f"Pipeline error: {exc}")
            finally:
                with self._lock:
                    if self._requested is session:
                        self._requested = None

    def _fail_session(self, session: CaptureSession, message: str) -> None:
        session.stop.set()
        with self._lock:
            if self._requested is not session:
                return
            self._requested = None
            self._level = LevelEvent(0.0, False)
            self.ui_queue.put_nowait(StatusEvent("error", message))

    def _run_session(self, session: CaptureSession) -> None:
        config = session.config
        signature = (config.model_size, config.device, config.offline_only)
        engine = self._engine
        if engine is None or self._loaded_signature != signature:
            self._emit(session, StatusEvent("loading", f"Loading Whisper '{config.model_size}' ({config.device})..."))
            engine = SpeechEngine(
                model_size=config.model_size,
                device=config.device,
                model_cache_dir=self.paths.model_cache_dir,
                offline_only=config.offline_only,
            )
            engine.load()
            self._engine, self._loaded_signature = engine, signature
        if session.stop.is_set():
            return

        capture = threading.Thread(
            target=self._capture,
            args=(session, config.audio_source, engine),
            name="capture-and-vad",
            daemon=True,
        )
        capture.start()
        try:
            self._infer(session, engine)
        finally:
            session.stop.set()
            capture.join()

    def _capture(self, session: CaptureSession, source: str, engine: SpeechEngine) -> None:
        try:
            if session.stop.is_set():
                return
            stream = AudioCaptureStream(source_name=source, on_error=lambda msg: self._fail_session(session, msg))
            try:
                stream.start()
                self._emit(session, StatusEvent(
                    "listening",
                    f"Listening via {stream.backend_name} ({engine.active_device} {engine.active_compute_type})",
                ))
                self._segment_audio(session, stream)
            finally:
                stream.stop()
        except Exception as exc:
            self._fail_session(session, f"Audio capture error: {exc}")
        finally:
            session.backlog.close()

    def _segment_audio(self, session: CaptureSession, stream: AudioCaptureStream) -> None:
        config = session.config
        vad = StreamingVADSegmenter(
            energy_threshold=config.energy_threshold,
            silence_ms=config.silence_ms,
            max_utterance_s=config.max_utterance_s,
            interim_interval_s=config.interim_interval_s,
        )
        last_level_emit = 0.0
        expected_sequence = 0
        while not session.stop.is_set():
            try:
                frame = stream.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            now = time.monotonic()
            expired = now - frame.captured_at > MAX_CAPTURE_AGE_S
            if expired or frame.sequence != expected_sequence:
                vad.flush()
                session.speaking = False
                session.discontinuities += 1
                session.backlog.discard_preview()
                self._emit(session, GapEvent())
            expected_sequence = frame.sequence + 1
            if expired:
                continue

            if session.config is not config:
                config = session.config
                vad.update_params(
                    energy_threshold=config.energy_threshold,
                    silence_ms=config.silence_ms,
                    max_utterance_s=config.max_utterance_s,
                    interim_interval_s=config.interim_interval_s,
                )
            rms, segment = vad.process_frame(frame.samples)
            speaking = vad.is_speaking
            if now - last_level_emit >= 0.06 or speaking != session.speaking:
                self._emit(session, LevelEvent(rms, speaking))
                last_level_emit = now
            if speaking != session.speaking:
                session.speaking = speaking
                self._emit_activity(session)
            if segment is not None and session.backlog.put(segment, now):
                self._emit(session, GapEvent())

        trailing = vad.flush()
        if trailing is not None and session.backlog.put(trailing, time.monotonic()):
            self._emit(session, GapEvent())

    def _emit_activity(self, session: CaptureSession) -> None:
        if session.speaking:
            self._emit(session, StatusEvent("speaking", "Speech detected..."))
        else:
            self._emit(session, StatusEvent("listening", "Listening..."))

    def _infer(self, session: CaptureSession, engine: SpeechEngine) -> None:
        while True:
            if self._visible is not session:
                return
            segment, dropped, closed = session.backlog.take()
            if dropped:
                self._emit(session, GapEvent())
            if segment is None:
                if closed:
                    return
                continue
            if self._visible is not session:
                return
            if not segment.is_final and session.stop.is_set():
                continue
            if not session.stop.is_set():
                self._emit(session, StatusEvent("translating", "Transcribing / translating..."))
            config = session.config
            discontinuities = session.discontinuities
            try:
                result = engine.process_segment(segment, mode=config.mode, source_language=config.source_language)
            except Exception as exc:
                self._emit(session, ErrorEvent(f"Inference error: {exc}"))
                continue
            if result is not None and (
                segment.is_final or (
                    not session.stop.is_set()
                    and session.discontinuities == discontinuities
                    and not session.backlog.has_final()
                )
            ):
                self._emit(session, CaptionEvent(result))
            if not session.stop.is_set():
                self._emit_activity(session)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="live-cc",
        description="Real-time desktop audio & microphone speech transcription and English CC translator.",
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        default=None,
        help="Store config, models, and transcripts inside the app directory.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Only use locally cached Whisper models (no network download).",
    )
    parser.add_argument(
        "--autostart",
        action="store_true",
        help="Start listening immediately on launch.",
    )
    parser.add_argument(
        "--model",
        choices=("tiny", "base", "small", "medium", "large-v3"),
        help="Override Whisper model size.",
    )
    parser.add_argument(
        "--list-sources",
        action="store_true",
        help="List detected desktop audio monitors and microphones, then exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)

    if args.list_sources:
        for src in list_audio_sources():
            print(f"{src.name}\t{src.display_label}")
        return 0

    paths = resolve_paths(portable=args.portable)
    config = load_config(paths.config_file)
    if args.model:
        config.model_size = args.model
    if args.offline:
        config.offline_only = True
    config.sanitize()

    from live_cc.ui import LiveCCWindow

    controller = PipelineController(config=config, paths=paths)
    app = LiveCCWindow(
        controller=controller,
        config=config,
        paths=paths,
        autostart=args.autostart,
    )
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        controller.wait_for_shutdown(timeout=3.5)
        save_config(config, paths.config_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
