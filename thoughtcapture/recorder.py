"""Microphone recording with sounddevice."""

from __future__ import annotations

from typing import Any

import numpy as np
import sounddevice as sd

from . import config


class MicrophoneError(RuntimeError):
    """Raised when no usable microphone exists or it cannot be opened."""


def find_input_device(sd_module: Any = None) -> int:
    """Return the index of the best input device, or raise MicrophoneError."""
    module = sd_module if sd_module is not None else sd
    try:
        devices = module.query_devices()
    except Exception as exc:  # PortAudio errors come in several types
        raise MicrophoneError(f"Could not query audio devices: {exc}") from exc
    if not devices:
        raise MicrophoneError(
            "No audio devices found. Connect a microphone and try again."
        )

    default_index: int | None = None
    try:
        default_index = module.default.device[0]
    except Exception:
        default_index = None

    if (
        isinstance(default_index, int)
        and 0 <= default_index < len(devices)
        and devices[default_index].get("max_input_channels", 0) > 0
    ):
        return default_index

    for index, device in enumerate(devices):
        if device.get("max_input_channels", 0) > 0:
            return index

    raise MicrophoneError(
        "No microphone (input device) found. Connect a microphone and try again."
    )


def list_input_devices(sd_module: Any = None) -> list[tuple[int, str]]:
    """Return ``(index, name)`` for every device that can capture audio."""
    module = sd_module if sd_module is not None else sd
    try:
        devices = module.query_devices()
    except Exception:
        return []
    result: list[tuple[int, str]] = []
    for index, device in enumerate(devices):
        if device.get("max_input_channels", 0) > 0:
            raw_name = str(device.get("name") or f"Input device {index}")
            # Some Windows device names contain newlines; keep menu rows single-line.
            name = " ".join(raw_name.split())
            result.append((index, name))
    return result


class SoundDeviceRecorder:
    """Captures mono float32 audio from the default input device into memory."""

    def __init__(
        self,
        samplerate: int = config.SAMPLE_RATE,
        channels: int = config.CHANNELS,
        device: int | None = None,
        sd_module: Any = None,
    ) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.device = device
        self._sd_module = sd_module
        self._stream: Any = None
        self._frames: list[np.ndarray] = []

    @property
    def is_recording(self) -> bool:
        return self._stream is not None

    def _sd(self) -> Any:
        return self._sd_module if self._sd_module is not None else sd

    def check_available(self) -> int:
        """Verify a usable input device exists and return its index."""
        module = self._sd()
        if self.device is None:
            return find_input_device(module)
        try:
            info = module.query_devices(self.device)
        except Exception as exc:
            raise MicrophoneError(
                f"Selected microphone (device {self.device}) is not available: {exc}"
            ) from exc
        if info.get("max_input_channels", 0) <= 0:
            raise MicrophoneError(
                f"Selected device {self.device} ({info.get('name', 'unknown')}) "
                "is not a microphone (it has no input channels)."
            )
        return self.device

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        # ``status`` flags overflows etc.; the captured audio is still usable.
        self._frames.append(indata.copy())

    def start(self) -> None:
        """Open the microphone stream and begin recording."""
        if self._stream is not None:
            raise RuntimeError("Recorder is already running")
        module = self._sd()
        device = self.check_available()
        self._frames = []
        try:
            stream = module.InputStream(
                samplerate=self.samplerate,
                channels=self.channels,
                dtype="float32",
                callback=self._callback,
                device=device,
            )
            stream.start()
        except Exception as exc:
            self._frames = []
            raise MicrophoneError(f"Could not start recording: {exc}") from exc
        self._stream = stream

    def stop(self) -> np.ndarray:
        """Stop recording and return the captured mono float32 samples."""
        stream = self._stream
        if stream is None:
            raise RuntimeError("Recorder is not running")
        self._stream = None
        try:
            stream.stop()
        finally:
            stream.close()
        frames, self._frames = self._frames, []
        if not frames:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(frames, axis=0)
        if audio.ndim == 2:
            audio = audio[:, 0]
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def abort(self) -> None:
        """Stop and discard the current recording, if any."""
        if self._stream is not None:
            try:
                self.stop()
            except Exception:
                self._stream = None
                self._frames = []
