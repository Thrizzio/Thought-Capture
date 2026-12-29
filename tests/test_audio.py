import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from thoughtcapture.audio import (
    cleanup_orphaned_audio,
    read_wav,
    temporary_wav,
    write_wav,
)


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


def _aged_file(path: Path, age_seconds: float) -> Path:
    path.write_bytes(b"RIFF-fake")
    stamp = time.time() - age_seconds
    os.utime(path, (stamp, stamp))
    return path


def test_cleanup_orphaned_audio_removes_only_stale_thoughtcapture_wavs(tmp_path):
    stale_a = _aged_file(tmp_path / "thoughtcapture-crashed123.wav", 7200)
    stale_b = _aged_file(tmp_path / "thoughtcapture-old.wav", 3601)
    fresh = _aged_file(tmp_path / "thoughtcapture-active.wav", 60)
    other_audio = _aged_file(tmp_path / "meeting-notes.wav", 99999)
    other_ext = _aged_file(tmp_path / "thoughtcapture-old.txt", 99999)
    not_a_file = tmp_path / "thoughtcapture-dir.wav"
    not_a_file.mkdir()

    removed = cleanup_orphaned_audio(tmp_path, max_age_seconds=3600, now=time.time())

    assert sorted(p.name for p in removed) == sorted([stale_a.name, stale_b.name])
    assert not stale_a.exists() and not stale_b.exists()
    assert fresh.exists()  # possibly active transcription: untouched
    assert other_audio.exists()  # not ours: untouched
    assert other_ext.exists()  # wrong extension: untouched
    assert not_a_file.is_dir()  # directories are skipped


def test_cleanup_orphaned_audio_handles_missing_directory(tmp_path):
    assert cleanup_orphaned_audio(tmp_path / "missing", now=time.time()) == []


def test_cleanup_orphaned_audio_respects_age_boundary(tmp_path):
    old = _aged_file(tmp_path / "thoughtcapture-old.wav", 100)
    fresh = _aged_file(tmp_path / "thoughtcapture-fresh.wav", 50)
    removed = cleanup_orphaned_audio(tmp_path, max_age_seconds=100, now=time.time())
    assert removed == [old]
    assert fresh.exists()


def test_cleanup_orphaned_audio_ignores_files_it_cannot_delete(tmp_path, monkeypatch):
    stale = _aged_file(tmp_path / "thoughtcapture-locked.wav", 7200)

    def locked_unlink(self, *args, **kwargs):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", locked_unlink)
    assert cleanup_orphaned_audio(tmp_path, max_age_seconds=3600, now=time.time()) == []
    assert stale.exists()


def test_cleanup_orphaned_audio_defaults_to_system_temp(monkeypatch, tmp_path):
    stale = _aged_file(tmp_path / "thoughtcapture-old.wav", 7200)
    monkeypatch.setattr("thoughtcapture.audio.tempfile.gettempdir", lambda: str(tmp_path))
    removed = cleanup_orphaned_audio(now=time.time())
    assert removed == [stale]
    assert not stale.exists()
