"""macOS native ScreenCaptureKit desktop audio helper builder and locator."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from live_cc.config import detect_app_root

_HELPER_NAME = "live-cc-macos-audio"


def _swift_source_path() -> Path:
    return Path(__file__).resolve().parent / "native" / "macos_system_audio.swift"


def _candidate_bin_paths(app_root: Optional[Path] = None) -> list[Path]:
    candidates: list[Path] = []
    env_bin = os.environ.get("LIVE_CC_MACOS_AUDIO_BIN", "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    root = app_root or detect_app_root()
    candidates.append(root / "bin" / _HELPER_NAME)
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    candidates.append(xdg_cache / "live-cc" / "bin" / _HELPER_NAME)
    return candidates


def _is_up_to_date(bin_path: Path, src_path: Path) -> bool:
    if not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
        return False
    if not src_path.is_file():
        return True
    try:
        return bin_path.stat().st_mtime >= src_path.stat().st_mtime
    except OSError:
        return True


def find_macos_audio_helper(app_root: Optional[Path] = None) -> Optional[Path]:
    """Return an up-to-date compiled macOS desktop audio helper binary if present."""
    if sys.platform != "darwin":
        return None
    src_path = _swift_source_path()
    for candidate in _candidate_bin_paths(app_root):
        if _is_up_to_date(candidate, src_path):
            return candidate
    return None


def ensure_macos_audio_helper(app_root: Optional[Path] = None) -> Path:
    """Locate or compile the native macOS ScreenCaptureKit desktop audio helper."""
    if sys.platform != "darwin":
        raise RuntimeError("macOS audio helper is only supported on Darwin.")

    existing = find_macos_audio_helper(app_root)
    if existing is not None:
        return existing

    src_path = _swift_source_path()
    if not src_path.is_file():
        raise RuntimeError(f"Missing macOS audio helper source: {src_path}")

    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise RuntimeError(
            "Swift compiler (`swiftc`) not found. Install Xcode Command Line Tools "
            "(`xcode-select --install`) or install BlackHole (`brew install blackhole-2ch`)."
        )

    candidates = _candidate_bin_paths(app_root)
    # Skip env override when picking build destination unless it's the only target.
    build_targets = [p for p in candidates if str(p) != os.environ.get("LIVE_CC_MACOS_AUDIO_BIN", "").strip()]
    if not build_targets:
        build_targets = candidates

    last_error = "unknown error"
    with tempfile.TemporaryDirectory(prefix="live-cc-clang-cache-") as module_cache:
        for target in build_targets:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp_out = target.with_name(f".{target.name}.tmp.{os.getpid()}")
                proc = subprocess.run(
                    [
                        swiftc,
                        "-O",
                        "-module-cache-path",
                        module_cache,
                        "-parse-as-library",
                        str(src_path),
                        "-framework",
                        "ScreenCaptureKit",
                        "-framework",
                        "CoreMedia",
                        "-framework",
                        "AudioToolbox",
                        "-framework",
                        "AVFoundation",
                        "-o",
                        str(tmp_out),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                if proc.returncode == 0 and tmp_out.is_file():
                    os.chmod(tmp_out, 0o755)
                    tmp_out.replace(target)
                    return target
                last_error = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
                if tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)
            except (OSError, subprocess.SubprocessError) as exc:
                last_error = str(exc)

    raise RuntimeError(f"Failed to compile macOS desktop audio helper: {last_error}")
