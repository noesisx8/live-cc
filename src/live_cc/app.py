"""Application orchestration, real-time pipeline controller, and CLI entry point."""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from live_cc.audio import AudioCaptureStream, AudioSource, list_audio_sources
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


UIEvent = StatusEvent | LevelEvent | CaptionEvent | ErrorEvent


class PipelineController:
    """Coordinates audio capture, VAD segmentation, and Whisper inference threads."""

    def __init__(self, config: AppConfig, paths: AppPaths) -> None:
        self.config = config
        self.paths = paths
        self.ui_queue: queue.Queue[UIEvent] = queue.Queue(maxsize=200)

        self._lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._audio_stream: Optional[AudioCaptureStream] = None
        self._engine: Optional[SpeechEngine] = None
        self._loaded_signature: Optional[tuple[str, str, bool]] = None

        self._segment_queue: queue.Queue[Optional[SpeechSegment]] = queue.Queue(maxsize=8)
        self._vad_thread: Optional[threading.Thread] = None
        self._infer_thread: Optional[threading.Thread] = None
        self._vad = StreamingVADSegmenter(
            energy_threshold=config.energy_threshold,
            silence_ms=config.silence_ms,
            max_utterance_s=config.max_utterance_s,
            interim_interval_s=config.interim_interval_s,
        )

    @property
    def is_running(self) -> bool:
        return self._running

    def _emit(self, event: UIEvent) -> None:
        try:
            self.ui_queue.put_nowait(event)
        except queue.Full:
            # Drop oldest LevelEvent if saturated, keep status/captions flowing.
            try:
                self.ui_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.ui_queue.put_nowait(event)
            except queue.Full:
                pass

    def list_sources(self) -> list[AudioSource]:
        return list_audio_sources()

    def update_live_settings(self, config: AppConfig) -> None:
        """Apply non-restart settings immediately while running."""
        self.config = config
        self._vad.update_params(
            energy_threshold=config.energy_threshold,
            silence_ms=config.silence_ms,
            max_utterance_s=config.max_utterance_s,
            interim_interval_s=config.interim_interval_s,
        )

    def start(self) -> None:
        """Load model (if needed) and begin capturing + transcribing in background."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()

        threading.Thread(target=self._startup_and_run, name="pipeline-start", daemon=True).start()

    def _startup_and_run(self) -> None:
        try:
            sig = (self.config.model_size, self.config.device, self.config.offline_only)
            if self._engine is None or self._loaded_signature != sig or not self._engine.is_loaded:
                self._emit(
                    StatusEvent(
                        "loading",
                        f"Loading Whisper '{self.config.model_size}' ({self.config.device})...",
                    )
                )
                engine = SpeechEngine(
                    model_size=self.config.model_size,
                    device=self.config.device,
                    model_cache_dir=self.paths.model_cache_dir,
                    offline_only=self.config.offline_only,
                )
                dev, ctype = engine.load()
                if self._stop_event.is_set():
                    return
                self._engine = engine
                self._loaded_signature = sig
                self._emit(StatusEvent("listening", f"Model ready ({dev} {ctype}) - Listening..."))

            self._vad = StreamingVADSegmenter(
                energy_threshold=self.config.energy_threshold,
                silence_ms=self.config.silence_ms,
                max_utterance_s=self.config.max_utterance_s,
                interim_interval_s=self.config.interim_interval_s,
            )

            # Clear any leftover queued segments from previous run.
            while not self._segment_queue.empty():
                try:
                    self._segment_queue.get_nowait()
                except queue.Empty:
                    break

            stream = AudioCaptureStream(
                source_name=self.config.audio_source,
                on_error=self._handle_audio_error,
            )
            stream.start()
            self._audio_stream = stream

            self._vad_thread = threading.Thread(
                target=self._vad_loop,
                name="vad-loop",
                daemon=True,
            )
            self._infer_thread = threading.Thread(
                target=self._inference_loop,
                name="inference-loop",
                daemon=True,
            )
            self._vad_thread.start()
            self._infer_thread.start()

            assert self._engine is not None
            self._emit(
                StatusEvent(
                    "listening",
                    f"Listening via {stream.backend_name} ({self._engine.active_device} {self._engine.active_compute_type})",
                )
            )
        except Exception as exc:
            self._running = False
            self._emit(ErrorEvent(f"Failed to start: {exc}"))
            self._emit(StatusEvent("error", f"Error: {exc}"))

    def _handle_audio_error(self, msg: str) -> None:
        if self._stop_event.is_set():
            return
        self._emit(ErrorEvent(msg))
        self.stop()

    def _enqueue_segment(self, seg: SpeechSegment) -> None:
        """Push speech segment, dropping stale interim segments if inference is busy."""
        if not seg.is_final and self._segment_queue.full():
            return
        if seg.is_final and self._segment_queue.full():
            # Drain oldest interim items to make room for final utterance.
            kept: list[Optional[SpeechSegment]] = []
            while not self._segment_queue.empty():
                try:
                    item = self._segment_queue.get_nowait()
                    if item is not None and item.is_final:
                        kept.append(item)
                except queue.Empty:
                    break
            for item in kept[-6:]:
                try:
                    self._segment_queue.put_nowait(item)
                except queue.Full:
                    break
        try:
            self._segment_queue.put_nowait(seg)
        except queue.Full:
            pass

    def _vad_loop(self) -> None:
        assert self._audio_stream is not None
        last_level_emit = 0.0
        was_speaking = False

        while not self._stop_event.is_set():
            try:
                frame = self._audio_stream.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            rms, segment = self._vad.process_frame(frame)
            now = time.monotonic()
            speaking = self._vad.is_speaking

            if now - last_level_emit >= 0.06 or speaking != was_speaking:
                last_level_emit = now
                self._emit(LevelEvent(rms=rms, speaking=speaking))
                if speaking != was_speaking:
                    was_speaking = speaking
                    if speaking:
                        self._emit(StatusEvent("speaking", "Speech detected..."))
                    else:
                        self._emit(StatusEvent("listening", "Listening..."))

            if segment is not None:
                self._enqueue_segment(segment)

        # Flush any trailing speech when stopping.
        trailing = self._vad.flush()
        if trailing is not None:
            self._enqueue_segment(trailing)
        try:
            self._segment_queue.put(None, timeout=0.5)
        except queue.Full:
            pass

    def _inference_loop(self) -> None:
        while True:
            try:
                seg = self._segment_queue.get(timeout=0.2)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue
            if seg is None:
                break

            # Coalesce multiple queued interim segments into the latest one.
            if not seg.is_final:
                while not self._segment_queue.empty():
                    try:
                        nxt = self._segment_queue.queue[0]
                    except IndexError:
                        break
                    if nxt is None or nxt.is_final:
                        break
                    try:
                        seg = self._segment_queue.get_nowait() or seg
                    except queue.Empty:
                        break

            engine = self._engine
            if engine is None:
                continue

            self._emit(StatusEvent("translating", "Transcribing / translating..."))
            try:
                result = engine.process_segment(
                    seg,
                    mode=self.config.mode,
                    source_language=self.config.source_language,
                )
            except Exception as exc:
                self._emit(ErrorEvent(f"Inference error: {exc}"))
                continue

            if result is not None:
                self._emit(CaptionEvent(result))

            if not self._stop_event.is_set():
                state = "speaking" if self._vad.is_speaking else "listening"
                msg = "Speech detected..." if state == "speaking" else "Listening..."
                self._emit(StatusEvent(state, msg))

    def stop(self) -> None:
        """Stop capturing and draining threads cleanly."""
        with self._lock:
            if not self._running and self._audio_stream is None:
                return
            self._running = False
            self._stop_event.set()

        if self._audio_stream is not None:
            self._audio_stream.stop()
            self._audio_stream = None

        if self._vad_thread is not None and self._vad_thread.is_alive():
            self._vad_thread.join(timeout=2.0)
        self._vad_thread = None

        if self._infer_thread is not None and self._infer_thread.is_alive():
            self._infer_thread.join(timeout=3.0)
        self._infer_thread = None

        self._emit(LevelEvent(rms=0.0, speaking=False))
        self._emit(StatusEvent("idle", "Paused"))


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
        save_config(config, paths.config_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
