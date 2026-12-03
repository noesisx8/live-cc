"""Tests for Whisper transcription/translation engine and hallucination guard."""

from dataclasses import dataclass

import numpy as np

from live_cc.engine import SpeechEngine, clean_and_filter_text, resolve_device_and_compute
from live_cc.vad import SpeechSegment


@dataclass
class _FakeSeg:
    text: str


@dataclass
class _FakeInfo:
    language: str
    language_probability: float


class _FakeWhisperModel:
    def __init__(self, lang: str, orig: str, en: str) -> None:
        self.lang = lang
        self.orig = orig
        self.en = en
        self.calls: list[tuple[str, str | None]] = []

    def transcribe(self, audio, *, task: str, language=None, **_kwargs):
        self.calls.append((task, language))
        if task == "transcribe":
            return [_FakeSeg(self.orig)], _FakeInfo(self.lang, 0.97)
        return [_FakeSeg(self.en)], _FakeInfo(self.lang, 0.97)


def test_hallucination_filtering() -> None:
    assert clean_and_filter_text("Thank you for watching.") == ""
    assert clean_and_filter_text("Subtitles by the Amara.org community") == ""
    assert clean_and_filter_text("[Music]") == ""
    assert clean_and_filter_text("...") == ""
    assert clean_and_filter_text("ok ok ok ok ok ok") == ""
    # Real conversational phrases must remain intact
    assert clean_and_filter_text("Thank you!") == "Thank you!"
    assert clean_and_filter_text("  Hola,   ¿cómo estás? ") == "Hola, ¿cómo estás?"


def test_auto_translate_english_runs_single_pass() -> None:
    engine = SpeechEngine()
    fake = _FakeWhisperModel("en", "Hey chat, how is it going?", "Hey chat, how is it going?")
    engine._model = fake

    seg = SpeechSegment(utterance_id=1, audio=np.ones(1600, dtype=np.float32), is_final=True, duration_s=0.1)
    res = engine.process_segment(seg, mode="auto_translate", source_language="auto")

    assert res is not None
    assert res.translated is False
    assert res.source_language == "en"
    assert res.english_text == "Hey chat, how is it going?"
    assert fake.calls == [("transcribe", None)]


def test_auto_translate_foreign_runs_transcribe_then_translate() -> None:
    engine = SpeechEngine()
    fake = _FakeWhisperModel("es", "Hola amigo, gracias por venir", "Hello friend, thanks for coming")
    engine._model = fake

    seg = SpeechSegment(utterance_id=2, audio=np.ones(1600, dtype=np.float32), is_final=True, duration_s=0.1)
    res = engine.process_segment(seg, mode="auto_translate", source_language="auto")

    assert res is not None
    assert res.translated is True
    assert res.source_language == "es"
    assert res.original_text == "Hola amigo, gracias por venir"
    assert res.english_text == "Hello friend, thanks for coming"
    assert fake.calls == [("transcribe", None), ("translate", "es")]


def test_direct_en_runs_single_translate_pass() -> None:
    engine = SpeechEngine()
    fake = _FakeWhisperModel("ja", "こんにちは", "Hello")
    engine._model = fake

    seg = SpeechSegment(utterance_id=3, audio=np.ones(1600, dtype=np.float32), is_final=True, duration_s=0.1)
    res = engine.process_segment(seg, mode="direct_en", source_language="auto")

    assert res is not None
    assert res.translated is True
    assert res.english_text == "Hello"
    assert fake.calls == [("translate", None)]


def test_auto_translate_retries_low_confidence_or_non_ascii_en_detection() -> None:
    engine = SpeechEngine()
    fake = _FakeWhisperModel("en", "¿Cómo estás hoy?", "How are you today?")
    engine._model = fake

    seg = SpeechSegment(utterance_id=4, audio=np.ones(1600, dtype=np.float32), is_final=True, duration_s=0.1)
    res = engine.process_segment(seg, mode="auto_translate", source_language="auto")

    assert res is not None
    assert res.translated is True
    assert res.original_text == "¿Cómo estás hoy?"
    assert res.english_text == "How are you today?"
    assert fake.calls == [("transcribe", None), ("translate", None)]


def test_resolve_device_mps_and_fallback(monkeypatch) -> None:
    monkeypatch.setattr("live_cc.engine.has_mps_runtime", lambda: True)
    assert resolve_device_and_compute("mps") == ("mps", "float16")

    monkeypatch.setattr("live_cc.engine.has_mps_runtime", lambda: False)
    monkeypatch.setattr("live_cc.engine.has_cuda_runtime", lambda: False)
    assert resolve_device_and_compute("mps") == ("cpu", "int8")
    assert resolve_device_and_compute("cpu") == ("cpu", "int8")
