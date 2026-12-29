"""Short synthesized audio cues for recording start and stop.

The controller plays the start cue to completion *before* opening the
microphone stream, and plays the stop cue only *after* the stream has been
stopped and closed. The cues therefore never contaminate the recording.

The tones are generated in memory (no bundled audio files) and played through
the default output device with the Windows ``winsound`` API. Failures are
swallowed: a missing sound device must never prevent recording.
"""

from __future__ import annotations

import io
import wave
from collections.abc import Callable

import numpy as np

try:  # pragma: no cover - platform dependent
    import winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None  # type: ignore[assignment]


SAMPLE_RATE = 44_100
VOLUME = 0.35
# Rising two-tone chime = recording started; falling two-tone = recording stopped.
START_TONES = ((880.0, 0.09), (1318.5, 0.12))
STOP_TONES = ((659.3, 0.09), (440.0, 0.12))


def _tone_wav(tones: tuple[tuple[float, float], ...], samplerate: int = SAMPLE_RATE) -> bytes:
    parts: list[np.ndarray] = []
    for frequency, duration in tones:
        count = int(samplerate * duration)
        t = np.arange(count, dtype=np.float32) / samplerate
        tone = np.sin(2.0 * np.pi * frequency * t).astype(np.float32) * VOLUME
        fade = min(count // 4, int(samplerate * 0.006))
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            tone[:fade] *= ramp
            tone[-fade:] *= ramp[::-1]
        parts.append(tone)
    samples = np.concatenate(parts)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(samplerate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _play_winsound(data: bytes) -> None:
    if winsound is None:
        return
    winsound.PlaySound(data, winsound.SND_MEMORY | winsound.SND_NODEFAULT)


class AudioCues:
    """Synthesized start/stop cues; plays synchronously and never raises."""

    def __init__(self, player: Callable[[bytes], None] | None = None) -> None:
        self._start_wav = _tone_wav(START_TONES)
        self._stop_wav = _tone_wav(STOP_TONES)
        self._player = player or _play_winsound

    @property
    def start_wav(self) -> bytes:
        return self._start_wav

    @property
    def stop_wav(self) -> bytes:
        return self._stop_wav

    def _safe_play(self, data: bytes) -> None:
        try:
            self._player(data)
        except Exception:
            # A cue is a nicety; never let sound playback break recording.
            pass

    def play_start(self) -> None:
        self._safe_play(self._start_wav)

    def play_stop(self) -> None:
        self._safe_play(self._stop_wav)
