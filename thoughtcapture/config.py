"""Configuration for ThoughtCapture.

Everything runs on the local machine. The only network access in v0.1 is the
first-run download of the faster-whisper model (via Hugging Face) and the
request to the local Ollama server.
"""

from __future__ import annotations

import os
from pathlib import Path

from . import __version__

APP_NAME = "ThoughtCapture"
VERSION = __version__

# Audio capture
SAMPLE_RATE = 16_000
CHANNELS = 1

# Recordings shorter than this, or quieter than the silence threshold, are
# treated as empty and are not sent to transcription.
MIN_RECORDING_SECONDS = 0.25
SILENCE_PEAK_THRESHOLD = 1e-4  # about -80 dBFS on float32 samples in [-1, 1]

# Transcription: faster-whisper Small, CPU, INT8
WHISPER_MODEL = "small"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"
WHISPER_BEAM_SIZE = 5

# Formatting: local Ollama REST API
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma3:1b"
OLLAMA_TIMEOUT = (3.05, 120.0)  # (connect, read) seconds
# Keep the model loaded briefly after a request to avoid cold starts, without
# occupying GPU memory forever. Ollama accepts Go duration strings or seconds;
# "0" unloads immediately, "-1" keeps it loaded until Ollama stops.
DEFAULT_OLLAMA_KEEP_ALIVE = "5m"

# Tray application (v0.2)
DEFAULT_HOTKEY = "Ctrl+Shift+Space"
DEFAULT_MAX_RECORDING_SECONDS = 300.0  # five minutes
MIN_MAX_RECORDING_SECONDS = 5.0
MAX_MAX_RECORDING_SECONDS = 3600.0  # one hour
CONFIG_FILENAME = "config.json"

# Temporary audio files older than this are treated as orphans from a crashed
# run and removed at startup. Active transcriptions finish long before this.
ORPHAN_AUDIO_PREFIX = "thoughtcapture-"
ORPHAN_AUDIO_SUFFIX = ".wav"
ORPHAN_AUDIO_MAX_AGE_SECONDS = 3600.0


def data_dir() -> Path:
    """Return %LOCALAPPDATA%\\ThoughtCapture (with a portable fallback)."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        base = Path(local_app_data)
    else:
        base = Path.home() / "AppData" / "Local"
    return base / APP_NAME


def default_notes_dir() -> Path:
    """Return %LOCALAPPDATA%\\ThoughtCapture\\notes."""
    return data_dir() / "notes"


def config_file() -> Path:
    """Return %LOCALAPPDATA%\\ThoughtCapture\\config.json."""
    return data_dir() / CONFIG_FILENAME


def ollama_url() -> str:
    """Return the Ollama base URL (override with THOUGHTCAPTURE_OLLAMA_URL)."""
    return os.environ.get("THOUGHTCAPTURE_OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def ollama_model() -> str:
    """Return the Ollama model name (override with THOUGHTCAPTURE_OLLAMA_MODEL)."""
    return os.environ.get("THOUGHTCAPTURE_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)


def ollama_keep_alive() -> str:
    """Return Ollama's keep_alive value (override with THOUGHTCAPTURE_OLLAMA_KEEP_ALIVE)."""
    value = os.environ.get("THOUGHTCAPTURE_OLLAMA_KEEP_ALIVE", DEFAULT_OLLAMA_KEEP_ALIVE)
    value = value.strip()
    return value or DEFAULT_OLLAMA_KEEP_ALIVE
