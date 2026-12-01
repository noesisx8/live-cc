"""Tests for configuration and portable path resolution."""

from pathlib import Path

from live_cc.config import AppConfig, load_config, resolve_paths, save_config


def test_portable_paths_explicit(tmp_path: Path) -> None:
    paths = resolve_paths(portable=True, app_root=tmp_path)
    assert paths.portable is True
    assert paths.config_file == tmp_path / "config.json"
    assert paths.model_cache_dir == tmp_path / "models"
    assert paths.transcript_dir == tmp_path / "transcripts"


def test_portable_paths_marker_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LIVE_CC_PORTABLE", raising=False)
    (tmp_path / ".portable").write_text("", encoding="utf-8")
    paths = resolve_paths(portable=None, app_root=tmp_path)
    assert paths.portable is True
    assert paths.model_cache_dir == tmp_path / "models"


def test_xdg_paths_when_non_portable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LIVE_CC_PORTABLE", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    paths = resolve_paths(portable=False, app_root=tmp_path)
    assert paths.portable is False
    assert paths.config_file == tmp_path / "cfg" / "live-cc" / "config.json"
    assert paths.model_cache_dir == tmp_path / "cache" / "live-cc" / "models"
    assert paths.transcript_dir == tmp_path / "data" / "live-cc" / "transcripts"


def test_config_roundtrip_and_sanitize(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg = AppConfig(
        model_size="invalid-model",
        opacity=0.1,
        font_size=99,
        mode="bad",
        source_language="zz",
    )
    save_config(cfg, cfg_file)
    loaded = load_config(cfg_file)
    assert loaded.model_size == "small"
    assert loaded.opacity == 0.45
    assert loaded.font_size == 36
    assert loaded.mode == "auto_translate"
    assert loaded.source_language == "auto"


def test_load_corrupt_config_returns_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{not valid json", encoding="utf-8")
    loaded = load_config(cfg_file)
    assert loaded.model_size == "small"
    assert loaded.always_on_top is True
