"""Tests for PulseAudio/PipeWire audio source discovery."""

import json

from live_cc.audio import (
    parse_avfoundation_audio_devices,
    parse_pactl_sources_json,
    parse_pactl_sources_text,
)


def test_parse_pactl_sources_json() -> None:
    payload = json.dumps(
        [
            {
                "name": "alsa_output.pci.analog-stereo.monitor",
                "description": "Monitor of Built-in Audio",
                "monitor_source": "alsa_output.pci.analog-stereo",
            },
            {
                "name": "alsa_input.usb.mic",
                "description": "USB Mic",
                "monitor_source": "",
            },
        ]
    )
    sources = parse_pactl_sources_json(payload, "alsa_output.pci.analog-stereo")
    assert len(sources) == 2
    assert sources[0].is_monitor is True
    assert sources[0].is_default_desktop is True
    assert sources[1].is_monitor is False
    assert sources[1].is_default_desktop is False


def test_parse_pactl_sources_text() -> None:
    raw = """Source #1
\tName: alsa_output.hdmi.monitor
\tDescription: Monitor of HDMI
\tMonitor of Sink: alsa_output.hdmi

Source #2
\tName: alsa_input.mic
\tDescription: Webcam Mic
\tMonitor of Sink: n/a
"""
    sources = parse_pactl_sources_text(raw, "alsa_output.hdmi")
    assert len(sources) == 2
    assert sources[0].is_default_desktop is True
    assert sources[0].display_label.startswith("[Desktop]")
    assert sources[1].is_monitor is False
    assert sources[1].display_label.startswith("[Mic]")


def test_parse_avfoundation_audio_devices() -> None:
    raw = """[AVFoundation indev @ 0x7a8900c140] AVFoundation video devices:
[AVFoundation indev @ 0x7a8900c140] [0] MacBook Neo Camera
[AVFoundation indev @ 0x7a8900c140] [1] Capture screen 0
[AVFoundation indev @ 0x7a8900c140] AVFoundation audio devices:
[AVFoundation indev @ 0x7a8900c140] [0] MacBook Neo Microphone
[AVFoundation indev @ 0x7a8900c140] [1] BlackHole 2ch
[in#0 @ 0x7a8900c000] Error opening input: Input/output error
"""
    sources = parse_avfoundation_audio_devices(raw)
    assert len(sources) == 2
    assert sources[0].name == "avf:0"
    assert sources[0].description == "MacBook Neo Microphone"
    assert sources[0].is_monitor is False
    assert sources[0].display_label == "[Mic] MacBook Neo Microphone"
    assert sources[1].name == "avf:1"
    assert sources[1].description == "BlackHole 2ch"
    assert sources[1].is_monitor is True
    assert sources[1].display_label == "[Desktop] BlackHole 2ch"
