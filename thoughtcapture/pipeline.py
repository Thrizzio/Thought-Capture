"""End-to-end processing of one recording.

Order of operations (important for privacy and safety):
1. Write the recording to a temporary WAV file.
2. Transcribe it locally with faster-whisper.
3. Delete the temporary WAV file (always, even if transcription fails).
4. Save the raw transcript as a complete Markdown note *before* contacting Ollama.
5. Try to format with local Ollama; on success update the note atomically,
   on any failure keep the original transcript and record the error.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .audio import temporary_wav
from .formatter import FormattingError
from .notes import NoteStore, render_note


@dataclass(frozen=True)
class ProcessingResult:
    """Outcome of processing one non-empty recording."""

    path: Path
    transcript: str
    formatted: bool
    formatted_text: str | None
    transcription_seconds: float
    formatting_seconds: float
    formatting_model: str
    format_error: str | None
    duration_seconds: float


def is_empty_audio(audio: Any, samplerate: int) -> bool:
    """True for missing, too-short or effectively silent audio."""
    if audio is None:
        return True
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return True
    if samples.size / float(samplerate) < config.MIN_RECORDING_SECONDS:
        return True
    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(samples)))
    return peak < config.SILENCE_PEAK_THRESHOLD


def process_recording(
    audio: np.ndarray,
    samplerate: int,
    store: NoteStore,
    transcriber: Any,
    formatter: Any,
    *,
    created_at: datetime | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> ProcessingResult | None:
    """Transcribe, preserve and format one recording.

    Returns ``None`` when the audio is empty or no speech was recognised.
    """
    status = on_status if on_status is not None else (lambda _message: None)
    created = created_at or datetime.now().astimezone()
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if is_empty_audio(samples, samplerate):
        return None
    duration_seconds = samples.size / float(samplerate)

    # The temporary WAV never outlives this block.
    with temporary_wav(samples, samplerate, directory=temp_dir) as wav_path:
        transcript, transcription_seconds = transcriber.transcribe(wav_path)

    text = (transcript or "").strip()
    if not text:
        return None

    model = getattr(formatter, "model", None) or config.ollama_model()
    base_fields = {
        "created_at": created,
        "duration_seconds": duration_seconds,
        "transcript": text,
        "transcription_seconds": transcription_seconds,
        "formatting_model": model,
    }

    # Preserve the raw transcript on disk before Ollama is contacted.
    raw_note = render_note(
        **base_fields,
        formatting_seconds=0.0,
        formatted=False,
        format_error=None,
    )
    path = store.write_new(raw_note, created)
    status(f"Original transcript saved to {path}")

    status(f"Formatting with Ollama ({model})...")
    format_start = time.perf_counter()
    formatted_text: str | None = None
    format_error: str | None = None
    try:
        candidate = formatter.format(text)
        if not isinstance(candidate, str) or not candidate.strip():
            raise FormattingError("Ollama returned an empty response.")
        formatted_text = candidate.strip()
    except Exception as exc:  # fall back to the transcript on any formatter failure
        format_error = str(exc).strip() or exc.__class__.__name__
    formatting_seconds = time.perf_counter() - format_start

    final_note = render_note(
        **base_fields,
        formatting_seconds=formatting_seconds,
        formatted=format_error is None,
        formatted_text=formatted_text,
        format_error=format_error,
    )
    store.replace(path, final_note)

    return ProcessingResult(
        path=path,
        transcript=text,
        formatted=format_error is None,
        formatted_text=formatted_text,
        transcription_seconds=transcription_seconds,
        formatting_seconds=formatting_seconds,
        formatting_model=model,
        format_error=format_error,
        duration_seconds=duration_seconds,
    )
