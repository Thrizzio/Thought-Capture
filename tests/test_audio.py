import wave

import numpy as np
import pytest

from thoughtcapture.audio import read_wav, temporary_wav, write_wav


def test_write_wav_round_trip():
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    audio = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    target = temporary_wav(audio, sr)
    with target as path:
        assert path.exists()
        with wave.open(str(path), "rb") as wav:
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getframerate() == sr
            assert wav.getnframes() == sr
            frames = wav.readframes(sr)
        decoded = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32767.0
        assert np.allclose(decoded, audio, atol=1e-4)
    assert not path.exists()


def test_write_wav_clips_and_sanitises_samples(tmp_path):
    path = tmp_path / "clipped.wav"
    audio = np.array([0.0, 2.0, -2.0, np.nan, np.inf, -np.inf], dtype=np.float32)
    write_wav(path, audio, 16000)
    with wave.open(str(path), "rb") as wav:
        decoded = np.frombuffer(wav.readframes(6), dtype="<i2")
    assert decoded.tolist() == [0, 32767, -32767, 0, 32767, -32767]


def test_read_wav_round_trip_and_downmix(tmp_path):
    path = tmp_path / "tone.wav"
    audio = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)
    write_wav(path, audio, 16000)
    decoded, samplerate = read_wav(path)
    assert samplerate == 16000
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, audio, atol=1e-4)

    stereo = tmp_path / "stereo.wav"
    with wave.open(str(stereo), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(np.array([1000, 3000, -2000, 2000], dtype="<i2").tobytes())
    mono, _ = read_wav(stereo)
    np.testing.assert_allclose(mono, np.array([2000, 0], dtype=np.float32) / 32768.0, atol=1e-6)


def test_temporary_wav_is_deleted_when_body_raises(tmp_path):
    audio = np.ones(100, dtype=np.float32) * 0.1
    captured = {}
    with pytest.raises(RuntimeError):
        with temporary_wav(audio, 16000, directory=tmp_path) as path:
            captured["path"] = path
            assert path.exists()
            assert path.parent == tmp_path
            raise RuntimeError("boom")
    assert not captured["path"].exists()
    assert list(tmp_path.iterdir()) == []


def test_temporary_wav_defaults_to_system_temp(monkeypatch, tmp_path):
    monkeypatch.setattr("thoughtcapture.audio.tempfile.tempdir", None)
    with temporary_wav(np.zeros(10, dtype=np.float32), 16000) as path:
        assert path.name.startswith("thoughtcapture-")
        assert path.suffix == ".wav"
        assert path.exists()
    assert not path.exists()
