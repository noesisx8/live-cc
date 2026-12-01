"""Speech recognition and English translation engine powered by faster-whisper."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from live_cc.cuda_loader import has_cuda_runtime, preload_nvidia_libs
from live_cc.vad import SpeechSegment

# Common Whisper broadcast/YouTube boilerplate hallucinations emitted on silence or music.
# Deliberately excludes normal conversational phrases like "thank you" or "hello".
_BOILERPLATE_HALLUCINATIONS: frozenset[str] = frozenset(
    {
        "thank you for watching",
        "thanks for watching",
        "thank you for watching!",
        "thanks for watching!",
        "please subscribe",
        "like and subscribe",
        "subtitles by the amara.org community",
        "untertitel der amara.org-community",
        "amara.org",
        "mbc 뉴스",
        "ご視聴ありがとうございました",
        "시청해주셔서 감사합니다",
        "sous-titrage st' 501",
        "all rights reserved",
        "music",
        "applause",
        "silence",
    }
)

_BRACKETED_TAG_RE = re.compile(r"^[\[\(\*♪\s]*(?:music|applause|laughter|silence|noise|inaudible)[\]\)\*♪\s\.\!\?]*$", re.IGNORECASE)
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", re.UNICODE)


@dataclass(frozen=True)
class CaptionResult:
    """Result emitted for UI display after transcription/translation."""

    utterance_id: int
    is_final: bool
    source_language: str
    language_probability: float
    original_text: str
    english_text: str
    translated: bool
    inference_ms: float


def _has_repetition_loop(text: str, min_repeats: int = 5) -> bool:
    """Detect degenerate Whisper decoding loops (e.g. 'ok ok ok ok ok')."""
    words = re.findall(r"\w+", text.lower())
    if len(words) < min_repeats:
        return False
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run >= min_repeats:
                return True
        else:
            run = 1
    return False


def clean_and_filter_text(text: str) -> str:
    """Normalize transcribed/translated text and drop non-speech hallucinations."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    if _PUNCT_ONLY_RE.match(cleaned):
        return ""
    if _BRACKETED_TAG_RE.match(cleaned):
        return ""
    normalized = cleaned.rstrip(".!?。！？… ").lower()
    if normalized in _BOILERPLATE_HALLUCINATIONS or cleaned.lower() in _BOILERPLATE_HALLUCINATIONS:
        return ""
    if _has_repetition_loop(cleaned):
        return ""
    return cleaned


def resolve_device_and_compute(requested_device: str) -> tuple[str, str]:
    """Select the safest and fastest `(device, compute_type)` pair."""
    req = (requested_device or "auto").lower()
    if req == "cpu":
        return "cpu", "int8"

    if has_cuda_runtime():
        return "cuda", "float16"

    if req == "cuda":
        # Requested CUDA explicitly, but runtime libs aren't available; fall back safely.
        return "cpu", "int8"
    return "cpu", "int8"


class SpeechEngine:
    """Thread-safe wrapper around `faster_whisper.WhisperModel`."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        model_cache_dir: Optional[Path] = None,
        offline_only: bool = False,
    ) -> None:
        self.model_size = model_size
        self.requested_device = device
        self.model_cache_dir = model_cache_dir
        self.offline_only = offline_only

        self.active_device = "cpu"
        self.active_compute_type = "int8"
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> tuple[str, str]:
        """Load the WhisperModel (downloading to cache dir if needed)."""
        preload_nvidia_libs()
        from faster_whisper import WhisperModel

        dev, ctype = resolve_device_and_compute(self.requested_device)
        cache_str = str(self.model_cache_dir) if self.model_cache_dir else None
        if self.model_cache_dir:
            self.model_cache_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=dev,
                    compute_type=ctype,
                    download_root=cache_str,
                    local_files_only=self.offline_only,
                )
                self.active_device = dev
                self.active_compute_type = ctype
            except Exception:
                if dev != "cuda":
                    raise
                # Graceful fallback to CPU int8 if CUDA kernel init fails on host driver.
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8",
                    download_root=cache_str,
                    local_files_only=self.offline_only,
                )
                self.active_device = "cpu"
                self.active_compute_type = "int8"
        return self.active_device, self.active_compute_type

    def _run_whisper(
        self,
        audio: np.ndarray,
        *,
        task: str,
        language: Optional[str],
        beam_size: int,
    ) -> tuple[str, str, float]:
        assert self._model is not None
        segments, info = self._model.transcribe(
            audio,
            task=task,
            language=language,
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 350,
                "speech_pad_ms": 150,
            },
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.2,
            temperature=0.0,
        )
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        joined = clean_and_filter_text(" ".join(parts))
        lang = str(getattr(info, "language", language or "en") or "en")
        prob = float(getattr(info, "language_probability", 1.0) or 0.0)
        return joined, lang, prob

    def process_segment(
        self,
        segment: SpeechSegment,
        *,
        mode: str = "auto_translate",
        source_language: str = "auto",
    ) -> Optional[CaptionResult]:
        """Transcribe and (when non-English) translate a speech segment."""
        if segment.audio.size == 0:
            return None

        lang_arg = None if (not source_language or source_language == "auto") else source_language
        beam = 2 if segment.is_final else 1
        t0 = time.perf_counter()

        with self._lock:
            if self._model is None:
                return None

            if mode == "direct_en":
                en_text, det_lang, prob = self._run_whisper(
                    segment.audio,
                    task="translate",
                    language=lang_arg,
                    beam_size=beam,
                )
                if not en_text:
                    return None
                return CaptionResult(
                    utterance_id=segment.utterance_id,
                    is_final=segment.is_final,
                    source_language=det_lang,
                    language_probability=prob,
                    original_text="" if det_lang != "en" else en_text,
                    english_text=en_text,
                    translated=(det_lang != "en"),
                    inference_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Pass 1: Transcribe in the spoken language (or detect language).
            orig_text, det_lang, prob = self._run_whisper(
                segment.audio,
                task="transcribe",
                language=lang_arg,
                beam_size=beam,
            )
            if not orig_text:
                return None

            if mode == "transcribe" or det_lang == "en":
                return CaptionResult(
                    utterance_id=segment.utterance_id,
                    is_final=segment.is_final,
                    source_language=det_lang,
                    language_probability=prob,
                    original_text=orig_text,
                    english_text=orig_text,
                    translated=False,
                    inference_ms=(time.perf_counter() - t0) * 1000.0,
                )

            # Pass 2 (auto_translate when language != 'en'): translate directly to English.
            en_text, _, _ = self._run_whisper(
                segment.audio,
                task="translate",
                language=det_lang,
                beam_size=beam,
            )
            if not en_text:
                en_text = orig_text
                translated = False
            else:
                translated = True

        return CaptionResult(
            utterance_id=segment.utterance_id,
            is_final=segment.is_final,
            source_language=det_lang,
            language_probability=prob,
            original_text=orig_text,
            english_text=en_text,
            translated=translated,
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )
