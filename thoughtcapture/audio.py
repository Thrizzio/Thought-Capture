"""Temporary WAV helpers.

Recordings only touch disk as a short-lived 16-bit mono WAV in the system temp
directory and are removed as soon as transcription finishes (success or not).
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def write_wav(path: str | os.PathLike[str], audio: np.ndarray, samplerate: int) -> None:
    """Write mono float32 audio in [-1, 1] as a 16-bit PCM WAV file."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples[:, 0]
    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(samplerate))
        wav.writeframes(pcm.tobytes())


def read_wav(path: str | os.PathLike[str]) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file as mono float32 samples and its sample rate."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        samplerate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width != 2:
        raise ValueError(f"unsupported WAV sample width: {width * 8} bits")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples.astype(np.float32, copy=False), samplerate


@contextlib.contextmanager
def temporary_wav(
    audio: np.ndarray,
    samplerate: int,
    directory: str | os.PathLike[str] | None = None,
) -> Iterator[Path]:
    """Yield the path of a temporary WAV file and always delete it afterwards."""
    fd, name = tempfile.mkstemp(
        prefix="thoughtcapture-",
        suffix=".wav",
        dir=str(directory) if directory is not None else None,
    )
    os.close(fd)
    path = Path(name)
    try:
        write_wav(path, audio, samplerate)
        yield path
    finally:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
