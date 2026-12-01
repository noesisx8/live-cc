"""Tests for streaming VAD segmentation."""

import numpy as np

from live_cc.audio import FRAME_SAMPLES
from live_cc.vad import StreamingVADSegmenter


def _tone(amp: float) -> np.ndarray:
    t = np.linspace(0, 0.03, FRAME_SAMPLES, endpoint=False, dtype=np.float32)
    return amp * np.sin(2.0 * np.pi * 440.0 * t)


def _silence() -> np.ndarray:
    return np.zeros(FRAME_SAMPLES, dtype=np.float32)


def test_silence_emits_nothing() -> None:
    vad = StreamingVADSegmenter(energy_threshold=0.01)
    for _ in range(40):
        _, seg = vad.process_frame(_silence())
        assert seg is None
    assert vad.flush() is None


def test_speech_interim_and_final_pause() -> None:
    vad = StreamingVADSegmenter(
        energy_threshold=0.01,
        silence_ms=300,
        interim_interval_s=0.6,
        max_utterance_s=5.0,
    )
    interims = []
    finals = []

    # ~1.0s of active speech (~34 frames at 30ms)
    for _ in range(34):
        _, seg = vad.process_frame(_tone(0.1))
        if seg is not None:
            (finals if seg.is_final else interims).append(seg)

    assert len(interims) >= 1
    assert len(finals) == 0

    # ~450ms of silence (15 frames) triggers final commit
    for _ in range(15):
        _, seg = vad.process_frame(_silence())
        if seg is not None:
            (finals if seg.is_final else interims).append(seg)

    assert len(finals) == 1
    assert finals[0].is_final is True
    assert finals[0].utterance_id == interims[0].utterance_id
    assert finals[0].duration_s > 0.9


def test_max_utterance_splits_cleanly() -> None:
    vad = StreamingVADSegmenter(
        energy_threshold=0.01,
        silence_ms=500,
        max_utterance_s=1.2,
        interim_interval_s=0.5,
    )
    finals = []
    for _ in range(90):  # 2.7s continuous speech
        _, seg = vad.process_frame(_tone(0.1))
        if seg is not None and seg.is_final:
            finals.append(seg)

    assert len(finals) >= 2
    assert finals[0].utterance_id != finals[1].utterance_id
