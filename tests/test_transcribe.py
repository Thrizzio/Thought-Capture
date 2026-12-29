from types import SimpleNamespace

import numpy as np
import pytest

from thoughtcapture.audio import write_wav
from thoughtcapture.transcribe import FasterWhisperTranscriber, TranscriptionError


def make_wav(tmp_path, name="a.wav", seconds=1.0, samplerate=16000):
    path = tmp_path / name
    t = np.arange(int(seconds * samplerate), dtype=np.float32) / samplerate
    write_wav(path, (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), samplerate)
    return path


class FakeModel:
    def __init__(self, segments=None, error=None, generator_error=None):
        self.segments = segments if segments is not None else []
        self.error = error
        self.generator_error = generator_error
        self.calls = []

    def transcribe(self, audio, language=None, beam_size=5):
        self.calls.append({"audio": audio, "language": language, "beam_size": beam_size})
        if self.error is not None:
            raise self.error

        def generator():
            for item in self.segments:
                yield item
            if self.generator_error is not None:
                raise self.generator_error

        return generator(), SimpleNamespace(language="en", language_probability=0.99)


def seg(text):
    return SimpleNamespace(text=text)


def test_transcribe_passes_decoded_float32_array_and_joins_segments(tmp_path):
    audio = make_wav(tmp_path, "note.wav")
    model = FakeModel(segments=[seg("  Hello "), seg(""), seg("   "), seg("world. "), seg(" Bye.")])
    transcriber = FasterWhisperTranscriber(model_factory=lambda *a, **k: model)

    text, elapsed = transcriber.transcribe(audio)

    assert text == "Hello world. Bye."
    assert elapsed >= 0.0
    assert len(model.calls) == 1
    call = model.calls[0]
    # faster-whisper receives the decoded waveform, not a file path (this avoids
    # its PyAV decoder, which is broken with PyAV 19).
    assert isinstance(call["audio"], np.ndarray)
    assert call["audio"].dtype == np.float32
    assert call["audio"].shape == (16000,)
    assert call["audio"].flags["C_CONTIGUOUS"]
    assert 0.09 < float(np.max(np.abs(call["audio"]))) <= 0.11
    assert call["language"] is None
    assert call["beam_size"] == 5


def test_transcribe_passes_language_and_beam_size(tmp_path):
    model = FakeModel(segments=[seg("Hallo")])
    transcriber = FasterWhisperTranscriber(language="de", beam_size=3, model_factory=lambda *a, **k: model)
    text, _ = transcriber.transcribe(make_wav(tmp_path))
    assert text == "Hallo"
    assert model.calls[0]["language"] == "de"
    assert model.calls[0]["beam_size"] == 3


def test_transcribe_returns_empty_text_for_silence(tmp_path):
    model = FakeModel(segments=[seg("   "), seg("")])
    transcriber = FasterWhisperTranscriber(model_factory=lambda *a, **k: model)
    text, elapsed = transcriber.transcribe(make_wav(tmp_path))
    assert text == ""
    assert elapsed >= 0.0


def test_model_is_loaded_once_with_cpu_int8_small_defaults(tmp_path):
    model = FakeModel(segments=[seg("one"), seg("two")])
    factory_calls = []

    def factory(model_size, device, compute_type):
        factory_calls.append((model_size, device, compute_type))
        return model

    transcriber = FasterWhisperTranscriber(model_factory=factory)
    assert not transcriber.is_loaded
    transcriber.transcribe(make_wav(tmp_path, "a.wav"))
    transcriber.transcribe(make_wav(tmp_path, "b.wav"))

    assert factory_calls == [("small", "cpu", "int8")]
    assert transcriber.is_loaded
    assert len(model.calls) == 2
    assert transcriber.load_seconds >= 0.0


def test_model_load_failure_raises_transcription_error(tmp_path):
    def factory(*args, **kwargs):
        raise OSError("no internet")

    transcriber = FasterWhisperTranscriber(model_factory=factory)
    with pytest.raises(TranscriptionError, match="Could not load faster-whisper model 'small'"):
        transcriber.transcribe(make_wav(tmp_path))
    assert not transcriber.is_loaded


def test_transcribe_failure_raises_transcription_error(tmp_path):
    model = FakeModel(error=RuntimeError("bad audio"))
    transcriber = FasterWhisperTranscriber(model_factory=lambda *a, **k: model)
    with pytest.raises(TranscriptionError, match="Transcription failed: bad audio"):
        transcriber.transcribe(make_wav(tmp_path))


def test_failure_while_consuming_lazy_segments_is_wrapped(tmp_path):
    model = FakeModel(segments=[seg("partial")], generator_error=RuntimeError("decoder crashed"))
    transcriber = FasterWhisperTranscriber(model_factory=lambda *a, **k: model)
    with pytest.raises(TranscriptionError, match="decoder crashed"):
        transcriber.transcribe(make_wav(tmp_path))


def test_unreadable_or_wrong_rate_wav_is_wrapped_as_transcription_error(tmp_path):
    model = FakeModel(segments=[seg("never")])
    transcriber = FasterWhisperTranscriber(model_factory=lambda *a, **k: model)

    garbage = tmp_path / "garbage.wav"
    garbage.write_bytes(b"not a wav file")
    with pytest.raises(TranscriptionError, match="Transcription failed"):
        transcriber.transcribe(garbage)

    wrong_rate = make_wav(tmp_path, "8k.wav", samplerate=8000)
    with pytest.raises(TranscriptionError, match="expected 16000 Hz audio, got 8000 Hz"):
        transcriber.transcribe(wrong_rate)

    assert model.calls == []
