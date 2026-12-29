"""Persistent tray-application settings stored as JSON in %LOCALAPPDATA%."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import config


def _clean_hotkey(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return config.DEFAULT_HOTKEY


def _clean_microphone(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _clean_max_seconds(value: Any) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return config.DEFAULT_MAX_RECORDING_SECONDS
    if not math.isfinite(seconds):
        return config.DEFAULT_MAX_RECORDING_SECONDS
    return max(
        config.MIN_MAX_RECORDING_SECONDS,
        min(config.MAX_MAX_RECORDING_SECONDS, seconds),
    )


def _clean_text(value: Any, default: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


@dataclass
class AppSettings:
    """Settings for the tray application. Defaults are safe for a new install."""

    hotkey: str = config.DEFAULT_HOTKEY
    microphone: int | None = None  # None = system default input device
    max_recording_seconds: float = config.DEFAULT_MAX_RECORDING_SECONDS
    ollama_url: str = field(default_factory=config.ollama_url)
    ollama_model: str = field(default_factory=config.ollama_model)
    ollama_keep_alive: str = field(default_factory=config.ollama_keep_alive)
    autostart: bool = False

    @classmethod
    def from_dict(cls, data: Any) -> "AppSettings":
        if not isinstance(data, dict):
            return cls()
        default_url = config.ollama_url()
        default_model = config.ollama_model()
        default_keep_alive = config.ollama_keep_alive()
        url = _clean_text(data.get("ollama_url"), default_url).rstrip("/") or default_url
        autostart = data.get("autostart", False)
        return cls(
            hotkey=_clean_hotkey(data.get("hotkey")),
            microphone=_clean_microphone(data.get("microphone")),
            max_recording_seconds=_clean_max_seconds(data.get("max_recording_seconds")),
            ollama_url=url,
            ollama_model=_clean_text(data.get("ollama_model"), default_model),
            ollama_keep_alive=_clean_text(data.get("ollama_keep_alive"), default_keep_alive),
            autostart=autostart if isinstance(autostart, bool) else False,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: str | os.PathLike[str] | None = None) -> "AppSettings":
        """Load settings; missing or unreadable files fall back to defaults."""
        target = Path(path) if path is not None else config.config_file()
        try:
            raw = target.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, ValueError):
            return cls()
        return cls.from_dict(data)

    def save(self, path: str | os.PathLike[str] | None = None) -> Path:
        """Atomically write settings as UTF-8 JSON."""
        target = Path(path) if path is not None else config.config_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".thoughtcapture-settings-", suffix=".tmp", dir=str(target.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
        return target
