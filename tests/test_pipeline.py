"""Regression coverage for caption scheduling and capture lifecycle."""

import queue
import threading
import time
from unittest.mock import Mock

import numpy as np

from live_cc.app import InferenceBacklog, PipelineController, StatusEvent
from live_cc.audio import FRAME_SAMPLES, AudioCaptureStream, CapturedFrame
from live_cc.config import AppConfig, resolve_paths
from live_cc.vad import SpeechSegment


def segment(utterance_id: int, *, final: bool = True) -> SpeechSegment:
    return SpeechSegment(utterance_id, np.zeros(FRAME_SAMPLES, dtype=np.float32), final, 0.03)


def test_backlog_prioritizes_finals_and_keeps_only_latest_preview() -> None:
    backlog = InferenceBacklog()
    now = time.monotonic()
    backlog.put(segment(1, final=False), now)
    latest = segment(2, final=False)
    backlog.put(latest, now)
    assert backlog.take() == (latest, False, False)

    backlog.put(segment(3, final=False), now)
    final = segment(3)
    backlog.put(final, now)
    backlog.put(segment(4, final=False), now)
    backlog.close()
    assert backlog.take() == (final, False, False)
    assert backlog.take() == (None, False, True)


def test_backlog_reports_dropped_and_expired_finals() -> None:
    backlog = InferenceBacklog()
    now = time.monotonic()
    for index in range(backlog.MAX_FINALS + 1):
        dropped = backlog.put(segment(index), now - backlog.MAX_FINAL_AGE_S - 1)
        assert dropped == (index == backlog.MAX_FINALS)
    latest = segment(100)
    assert backlog.put(latest, now)
    assert backlog.take() == (latest, True, False)


def test_capture_overrun_keeps_recent_frames_and_exposes_sequence_gap() -> None:
    stream = AudioCaptureStream()
    samples = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    for _ in range(stream.frame_queue.maxsize + 3):
        stream._enqueue_frame(samples)

    assert stream.frame_queue.get_nowait().sequence == 3
    assert stream.frame_queue.qsize() == stream.frame_queue.maxsize - 1


def test_restart_during_model_load_only_opens_latest_capture(monkeypatch, tmp_path) -> None:
    loading = threading.Event()
    release_model = threading.Event()
    started: queue.Queue[str] = queue.Queue()
    engine = Mock(active_device="cpu", active_compute_type="int8")

    def load() -> None:
        loading.set()
        assert release_model.wait(2)

    def capture(source_name, on_error):
        stream = Mock(backend_name="fake", frame_queue=queue.Queue())
        stream.start.side_effect = lambda: started.put_nowait(source_name)
        return stream

    engine.load.side_effect = load
    monkeypatch.setattr("live_cc.app.SpeechEngine", Mock(return_value=engine))
    monkeypatch.setattr("live_cc.app.AudioCaptureStream", capture)
    config = AppConfig(audio_source="old-source")
    controller = PipelineController(config, resolve_paths(True, tmp_path))
    controller.start()
    try:
        assert loading.wait(2)
        controller.stop()
        config.audio_source = "new-source"
        controller.start()
        release_model.set()
        assert started.get(timeout=2) == "new-source"
        assert started.empty()
        engine.load.assert_called_once()
    finally:
        release_model.set()
        controller.stop()
        controller.wait_for_shutdown(2)


def test_capture_error_stops_stream_from_capture_coordinator(monkeypatch, tmp_path) -> None:
    stream = Mock(backend_name="fake", frame_queue=queue.Queue())
    reader: threading.Thread

    def capture(source_name, on_error):
        nonlocal reader
        reader = threading.Thread(target=on_error, args=("capture failed",))
        stream.start.side_effect = reader.start
        stream.stop.side_effect = reader.join
        return stream

    engine = Mock(active_device="cpu", active_compute_type="int8")
    monkeypatch.setattr("live_cc.app.SpeechEngine", Mock(return_value=engine))
    monkeypatch.setattr("live_cc.app.AudioCaptureStream", capture)
    controller = PipelineController(AppConfig(), resolve_paths(True, tmp_path))
    controller.start()
    try:
        while True:
            event = controller.ui_queue.get(timeout=2)
            if event == StatusEvent("error", "capture failed"):
                break
        assert not controller.is_running
        controller.wait_for_shutdown(2)
        stream.stop.assert_called_once()
        assert not reader.is_alive()
    finally:
        controller.stop()
        controller.wait_for_shutdown(2)


def test_stop_returns_and_releases_capture_while_inference_is_blocked(monkeypatch, tmp_path) -> None:
    decoding = threading.Event()
    release_decode = threading.Event()
    capture_stopped = threading.Event()
    engine = Mock(active_device="cpu", active_compute_type="int8")

    def process(_segment, **_settings):
        decoding.set()
        assert release_decode.wait(3)

    engine.process_segment.side_effect = process
    frames: queue.Queue[CapturedFrame] = queue.Queue()
    for index in range(40):
        samples = np.full(FRAME_SAMPLES, 0.1 if index < 20 else 0, dtype=np.float32)
        frames.put(CapturedFrame(samples, time.monotonic(), index))
    stream = Mock(backend_name="fake", frame_queue=frames)
    stream.stop.side_effect = capture_stopped.set
    monkeypatch.setattr("live_cc.app.SpeechEngine", Mock(return_value=engine))
    monkeypatch.setattr("live_cc.app.AudioCaptureStream", Mock(return_value=stream))
    controller = PipelineController(AppConfig(), resolve_paths(True, tmp_path))
    controller.start()
    try:
        assert decoding.wait(2)
        stop_returned = threading.Event()

        def stop() -> None:
            controller.stop()
            stop_returned.set()

        threading.Thread(target=stop, daemon=True).start()
        assert stop_returned.wait(0.5)
        assert capture_stopped.wait(1)
        assert not controller.is_running
    finally:
        release_decode.set()
        controller.stop()
        controller.wait_for_shutdown(2)
