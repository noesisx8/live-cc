"""Configuration and portable path management for Live-CC."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

AVAILABLE_MODELS = ("tiny", "base", "small", "medium", "large-v3")
AVAILABLE_MODES = ("auto_translate", "direct_en", "transcribe")
AVAILABLE_DEVICES = ("auto", "cuda", "mps", "cpu")

# Curated common streamer / spoken languages (code -> display label).
# `auto` lets Whisper detect the language automatically per utterance.
SOURCE_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("auto", "Auto-detect"),
    ("en", "English"),
    ("es", "Spanish"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
    ("ru", "Russian"),
    ("uk", "Ukrainian"),
    ("fr", "French"),
    ("de", "German"),
    ("pt", "Portuguese"),
    ("it", "Italian"),
    ("ro", "Romanian"),
    ("pl", "Polish"),
    ("tr", "Turkish"),
    ("ar", "Arabic"),
    ("vi", "Vietnamese"),
    ("th", "Thai"),
    ("id", "Indonesian"),
    ("nl", "Dutch"),
    ("hi", "Hindi"),
)


def detect_app_root() -> Path:
    """Return the repository/app root when running from source, or cwd."""
    pkg_dir = Path(__file__).resolve().parent
    candidate = pkg_dir.parent.parent
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


def is_portable_mode(explicit: bool | None = None, app_root: Path | None = None) -> bool:
    """Determine whether portable self-contained paths should be used."""
    if explicit is not None:
        return explicit
    env_val = os.environ.get("LIVE_CC_PORTABLE", "").strip().lower()
    if env_val in {"1", "true", "yes", "on"}:
        return True
    root = app_root or detect_app_root()
    return (root / ".portable").exists()


@dataclass(frozen=True)
class AppPaths:
    """Resolved runtime directories and config file location."""

    portable: bool
    config_file: Path
    model_cache_dir: Path
    transcript_dir: Path


def resolve_paths(portable: bool | None = None, app_root: Path | None = None) -> AppPaths:
    """Resolve config, model cache, and transcript directories."""
    root = app_root or detect_app_root()
    use_portable = is_portable_mode(portable, root)
    if use_portable:
        return AppPaths(
            portable=True,
            config_file=root / "config.json",
            model_cache_dir=root / "models",
            transcript_dir=root / "transcripts",
        )

    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return AppPaths(
        portable=False,
        config_file=xdg_config / "live-cc" / "config.json",
        model_cache_dir=xdg_cache / "live-cc" / "models",
        transcript_dir=xdg_data / "live-cc" / "transcripts",
    )


@dataclass
class AppConfig:
    """Persisted user preferences for Live-CC."""

    model_size: str = "small"
    device: str = "auto"
    mode: str = "auto_translate"
    source_language: str = "auto"
    audio_source: str = "auto"
    show_original: bool = True
    always_on_top: bool = True
    compact_mode: bool = False
    opacity: float = 0.92
    font_size: int = 16
    window_geometry: str = "760x360+120+620"
    silence_ms: int = 550
    max_utterance_s: float = 9.0
    interim_interval_s: float = 1.4
    energy_threshold: float = 0.012
    offline_only: bool = False

    def sanitize(self) -> "AppConfig":
        """Clamp and normalize config values into safe bounds."""
        if self.model_size not in AVAILABLE_MODELS:
            self.model_size = "small"
        if self.device not in AVAILABLE_DEVICES:
            self.device = "auto"
        if self.mode not in AVAILABLE_MODES:
            self.mode = "auto_translate"
        valid_langs = {code for code, _ in SOURCE_LANGUAGES}
        if self.source_language not in valid_langs:
            self.source_language = "auto"
        self.opacity = max(0.45, min(1.0, float(self.opacity)))
        self.font_size = max(11, min(36, int(self.font_size)))
        self.silence_ms = max(250, min(2000, int(self.silence_ms)))
        self.max_utterance_s = max(3.0, min(20.0, float(self.max_utterance_s)))
        self.interim_interval_s = max(0.6, min(5.0, float(self.interim_interval_s)))
        self.energy_threshold = max(0.002, min(0.15, float(self.energy_threshold)))
        return self


def load_config(path: Path) -> AppConfig:
    """Load configuration from JSON, returning defaults if missing or invalid."""
    if not path.is_file():
        return AppConfig().sanitize()
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return AppConfig().sanitize()
        defaults = asdict(AppConfig())
        filtered = {k: v for k, v in raw.items() if k in defaults}
        return AppConfig(**filtered).sanitize()
    except (OSError, ValueError, TypeError):
        return AppConfig().sanitize()


def save_config(config: AppConfig, path: Path) -> None:
    """Persist configuration atomically to disk."""
    config.sanitize()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)
