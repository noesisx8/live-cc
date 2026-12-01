"""Streaming Voice Activity Detection (VAD) and utterance segmenter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from live_cc.audio import FRAME_MS, SAMPLE_RATE


@dataclass(frozen=True)
class SpeechSegment:
    """An audio chunk emitted for interim preview or final subtitle commit."""

    utterance_id: int
    audio: np.ndarray
    is_final: bool
    duration_s: float


def frame_rms(frame: np.ndarray) -> float:
    """Compute root-mean-square energy of an audio frame."""
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float32))))


class StreamingVADSegmenter:
    """Adaptive energy VAD segmenter with pre-roll, interim previews, and pause commit.

    Designed for real-time stream/cam audio:
    - Keeps a short pre-roll buffer so initial consonants aren't clipped.
    - Tracks an adaptive background noise floor so quiet streams and louder rooms both work.
    - Emits periodic interim segments while someone is still speaking.
    - Finalizes cleanly after a natural silence pause or at `max_utterance_s`.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        frame_ms: int = FRAME_MS,
        energy_threshold: float = 0.012,
        silence_ms: int = 550,
        max_utterance_s: float = 9.0,
        interim_interval_s: float = 1.4,
        pre_roll_ms: int = 180,
        min_speech_ms: int = 240,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.energy_threshold = energy_threshold
        self.silence_limit_frames = max(1, silence_ms // frame_ms)
        self.max_frames = max(10, int((max_utterance_s * 1000) // frame_ms))
        self.interim_frames = max(5, int((interim_interval_s * 1000) // frame_ms))
        self.pre_roll_frames = max(1, pre_roll_ms // frame_ms)
        self.min_speech_frames = max(2, min_speech_ms // frame_ms)
        self.trigger_frames = 3  # 90 ms consecutive above-threshold to enter SPEAKING

        self._pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_frames)
        self._trigger_buf: list[np.ndarray] = []
        self._utterance_frames: list[np.ndarray] = []
        self._speaking = False
        self._active_frames = 0
        self._silence_frames = 0
        self._frames_since_interim = 0
        self._utterance_id = 0
        self._noise_floor = energy_threshold * 0.5

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def current_threshold(self) -> float:
        return max(self.energy_threshold, min(0.08, self._noise_floor * 2.4))

    def update_params(
        self,
        *,
        energy_threshold: Optional[float] = None,
        silence_ms: Optional[int] = None,
        max_utterance_s: Optional[float] = None,
        interim_interval_s: Optional[float] = None,
    ) -> None:
        """Update VAD sensitivity and timing parameters live."""
        if energy_threshold is not None:
            self.energy_threshold = energy_threshold
        if silence_ms is not None:
            self.silence_limit_frames = max(1, silence_ms // self.frame_ms)
        if max_utterance_s is not None:
            self.max_frames = max(10, int((max_utterance_s * 1000) // self.frame_ms))
        if interim_interval_s is not None:
            self.interim_frames = max(5, int((interim_interval_s * 1000) // self.frame_ms))

    def process_frame(self, frame: np.ndarray) -> tuple[float, Optional[SpeechSegment]]:
        """Process one audio frame and return `(rms_level, optional SpeechSegment)`."""
        rms = frame_rms(frame)
        threshold = self.current_threshold
        is_active = rms >= threshold

        if not self._speaking:
            if not is_active:
                # Slowly adapt noise floor downward/upward during quiet periods.
                self._noise_floor = (self._noise_floor * 0.96) + (rms * 0.04)
                self._trigger_buf.clear()
                self._pre_roll.append(frame)
                return rms, None

            self._trigger_buf.append(frame)
            if len(self._trigger_buf) < self.trigger_frames:
                return rms, None

            # Speech started: prepend pre-roll + trigger frames.
            self._speaking = True
            self._utterance_id += 1
            self._utterance_frames = list(self._pre_roll) + self._trigger_buf
            self._pre_roll.clear()
            self._trigger_buf.clear()
            self._active_frames = self.trigger_frames
            self._silence_frames = 0
            self._frames_since_interim = self.trigger_frames
            return rms, None

        # Currently inside an active utterance.
        self._utterance_frames.append(frame)
        self._frames_since_interim += 1

        if is_active:
            self._active_frames += 1
            self._silence_frames = 0
        else:
            self._silence_frames += 1

        # Case 1: Natural silence pause -> finalize utterance.
        if self._silence_frames >= self.silence_limit_frames:
            return rms, self._finalize(carry_overlap=False)

        # Case 2: Max utterance duration reached -> commit chunk and keep speaking seamlessly.
        if len(self._utterance_frames) >= self.max_frames:
            return rms, self._finalize(carry_overlap=True)

        # Case 3: Periodic interim update while speaker is actively talking.
        if (
            self._silence_frames == 0
            and self._frames_since_interim >= self.interim_frames
            and self._active_frames >= self.min_speech_frames
        ):
            self._frames_since_interim = 0
            audio = np.concatenate(self._utterance_frames).astype(np.float32, copy=False)
            return rms, SpeechSegment(
                utterance_id=self._utterance_id,
                audio=audio,
                is_final=False,
                duration_s=audio.size / self.sample_rate,
            )

        return rms, None

    def flush(self) -> Optional[SpeechSegment]:
        """Finalize any buffered speech (e.g. when pausing or stopping)."""
        if not self._speaking:
            self._trigger_buf.clear()
            self._pre_roll.clear()
            return None
        return self._finalize(carry_overlap=False)

    def _finalize(self, *, carry_overlap: bool) -> Optional[SpeechSegment]:
        frames = self._utterance_frames
        active = self._active_frames
        uid = self._utterance_id

        if carry_overlap:
            overlap = frames[-self.pre_roll_frames :]
            self._utterance_id += 1
            self._utterance_frames = list(overlap)
            self._active_frames = len(overlap)
            self._silence_frames = 0
            self._frames_since_interim = 0
            self._speaking = True
        else:
            self._utterance_frames = []
            self._active_frames = 0
            self._silence_frames = 0
            self._frames_since_interim = 0
            self._speaking = False

        if active < self.min_speech_frames or not frames:
            return None

        audio = np.concatenate(frames).astype(np.float32, copy=False)
        return SpeechSegment(
            utterance_id=uid,
            audio=audio,
            is_final=True,
            duration_s=audio.size / self.sample_rate,
        )
