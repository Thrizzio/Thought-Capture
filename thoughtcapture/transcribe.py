"""Local speech-to-text with faster-whisper (Small, CPU, INT8)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from . import config
from .audio import read_wav


class TranscriptionError(RuntimeError):
    """Raised when the Whisper model cannot be loaded or transcription fails."""


def _load_whisper_model(model_size: str, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(model_size, device=device, compute_type=compute_type)


class FasterWhisperTranscriber:
    """Lazily loads faster-whisper and transcribes WAV files on CPU in INT8."""

    def __init__(
        self,
        model_size: str = config.WHISPER_MODEL,
        device: str = config.WHISPER_DEVICE,
        compute_type: str = config.WHISPER_COMPUTE_TYPE,
        language: str | None = None,
        beam_size: int = config.WHISPER_BEAM_SIZE,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self._model_factory = model_factory or _load_whisper_model
        self._model: Any = None
        self.load_seconds: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> Any:
        """Load the model once per process; later calls reuse it."""
        if self._model is None:
            start = time.perf_counter()
            try:
                self._model = self._model_factory(
                    self.model_size, device=self.device, compute_type=self.compute_type
                )
            except Exception as exc:
                raise TranscriptionError(
                    f"Could not load faster-whisper model '{self.model_size}' "
                    f"({self.device}, {self.compute_type}): {exc}. "
                    "The first run downloads the model, so check your internet "
                    "connection and disk space, then try again."
                ) from exc
            self.load_seconds = time.perf_counter() - start
        return self._model

    def transcribe(self, audio_path: str | os.PathLike[str]) -> tuple[str, float]:
        """Transcribe a 16 kHz mono 16-bit WAV file; return (text, latency_seconds).

        The WAV is decoded here and passed to faster-whisper as a float32
        array. This deliberately bypasses faster-whisper's PyAV-based file
        decoding, which breaks with newer PyAV releases (``av`` 19 removed
        ``metadata_errors``). The latency covers WAV decoding, transcription
        and consuming faster-whisper's lazy segment generator, but not the
        one-time model load.
        """
        model = self.load()
        start = time.perf_counter()
        try:
            audio, samplerate = read_wav(audio_path)
            if samplerate != config.SAMPLE_RATE:
                raise ValueError(
                    f"expected {config.SAMPLE_RATE} Hz audio, got {samplerate} Hz"
                )
            segments, _info = model.transcribe(
                np.ascontiguousarray(audio, dtype=np.float32),
                language=self.language,
                beam_size=self.beam_size,
            )
            parts = [
                segment.text.strip()
                for segment in segments
                if getattr(segment, "text", None) and segment.text.strip()
            ]
        except Exception as exc:
            raise TranscriptionError(f"Transcription failed: {exc}") from exc
        elapsed = time.perf_counter() - start
        return " ".join(parts).strip(), elapsed
