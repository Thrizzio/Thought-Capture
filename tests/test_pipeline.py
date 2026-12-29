import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from thoughtcapture.formatter import FormattingError
from thoughtcapture.notes import NoteStore
from thoughtcapture.pipeline import is_empty_audio, process_recording
from thoughtcapture.transcribe import TranscriptionError

SR = 16000
CREATED = datetime(2026, 12, 30, 14, 5, 10, tzinfo=timezone(timedelta(hours=5, minutes=30)))
RAW = "um so this is the raw transcript"


def tone(seconds=1.0, amplitude=0.2):
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class FakeTranscriber:
    def __init__(self, text=RAW, seconds=1.25, error=None):
        self.text = text
        self.seconds = seconds
        self.error = error
        self.calls = []

    def transcribe(self, audio_path):
        path = Path(audio_path)
        with wave.open(str(path), "rb") as wav:
            info = {
                "path": str(path),
                "channels": wav.getnchannels(),
                "framerate": wav.getframerate(),
                "width": wav.getsampwidth(),
                "frames": wav.getnframes(),
            }
        self.calls.append(info)
        if self.error is not None:
            raise self.error
        return self.text, self.seconds


class FakeFormatter:
    def __init__(self, notes_dir=None, text="## Summary\n\n- Clean point", error=None, model="gemma3:1b"):
        self.notes_dir = notes_dir
        self.text = text
        self.error = error
        self.model = model
        self.calls = []
        self.raw_snapshot = None

    def format(self, transcript):
        self.calls.append(transcript)
        if self.notes_dir is not None:
            files = sorted(self.notes_dir.glob("*.md"))
            assert len(files) == 1, "raw note must exist before Ollama is contacted"
            self.raw_snapshot = files[0].read_text(encoding="utf-8")
        if self.error is not None:
            raise self.error
        return self.text


def test_success_saves_raw_note_before_formatting_then_updates_atomically(tmp_path):
    notes_dir = tmp_path / "notes"
    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir()
    store = NoteStore(notes_dir)
    transcriber = FakeTranscriber()
    formatter = FakeFormatter(notes_dir=notes_dir)
    statuses = []

    result = process_recording(
        tone(),
        SR,
        store,
        transcriber,
        formatter,
        created_at=CREATED,
        temp_dir=temp_dir,
        on_status=statuses.append,
    )

    assert result is not None
    # 1. Audio was written as 16 kHz mono 16-bit WAV and filled the whole tone.
    assert transcriber.calls[0]["channels"] == 1
    assert transcriber.calls[0]["framerate"] == SR
    assert transcriber.calls[0]["width"] == 2
    assert transcriber.calls[0]["frames"] == SR
    # 2. Temporary audio is gone after transcription.
    assert not list(temp_dir.iterdir())
    assert not list(notes_dir.glob("*.tmp"))
    # 3. At formatting time, the raw transcript was already on disk.
    assert "formatted: false" in formatter.raw_snapshot
    assert "format_error: null" in formatter.raw_snapshot
    assert "# Original transcript" in formatter.raw_snapshot
    assert RAW in formatter.raw_snapshot
    assert "## Summary" not in formatter.raw_snapshot
    # 4. Only the formatter saw the transcript text.
    assert formatter.calls == [RAW]
    # 5. Final note is the formatted version and still holds the raw transcript.
    assert result.path == notes_dir / "2026-12-30_140510.md"
    content = result.path.read_text(encoding="utf-8")
    assert "formatted: true" in content
    assert "format_error: null" in content
    assert "## Summary\n\n- Clean point" in content
    assert f"## Original transcript\n\n{RAW}" in content
    assert "transcription_seconds: 1.25" in content
    assert "duration_seconds: 1.00" in content
    assert 'formatting_model: "gemma3:1b"' in content
    assert sorted(p.name for p in notes_dir.iterdir()) == ["2026-12-30_140510.md"]
    # 6. Result metadata reports the two latencies separately.
    assert result.formatted is True
    assert result.formatted_text == "## Summary\n\n- Clean point"
    assert result.transcript == RAW
    assert result.transcription_seconds == 1.25
    assert result.formatting_seconds >= 0.0
    assert result.format_error is None
    assert result.duration_seconds == pytest.approx(1.0)
    assert any("Original transcript saved" in s for s in statuses)
    assert any("Formatting with Ollama (gemma3:1b)" in s for s in statuses)


def test_ollama_failure_keeps_raw_transcript_and_records_error(tmp_path):
    notes_dir = tmp_path / "notes"
    store = NoteStore(notes_dir)
    transcriber = FakeTranscriber()
    error = FormattingError("Ollama is not reachable at http://127.0.0.1:11434.")
    formatter = FakeFormatter(notes_dir=notes_dir, error=error)

    result = process_recording(
        tone(), SR, store, transcriber, formatter, created_at=CREATED, temp_dir=tmp_path
    )

    assert result is not None
    assert result.formatted is False
    assert result.formatted_text is None
    assert result.format_error == str(error)
    assert result.formatting_seconds >= 0.0
    assert result.transcription_seconds == 1.25
    # Raw note existed before the call...
    assert "formatted: false" in formatter.raw_snapshot
    assert "format_error: null" in formatter.raw_snapshot
    assert RAW in formatter.raw_snapshot
    # ...and the final note falls back to the transcript with the error recorded.
    content = result.path.read_text(encoding="utf-8")
    assert "formatted: false" in content
    assert 'format_error: "Ollama is not reachable at http://127.0.0.1:11434."' in content
    assert f"# Original transcript\n\n{RAW}" in content
    assert "## Summary" not in content
    assert "transcription_seconds: 1.25" in content
    assert sorted(p.name for p in notes_dir.iterdir()) == ["2026-12-30_140510.md"]


def test_unexpected_formatter_exception_also_falls_back(tmp_path):
    notes_dir = tmp_path / "notes"
    formatter = FakeFormatter(notes_dir=notes_dir, error=ValueError("surprise bug"))
    result = process_recording(
        tone(), SR, NoteStore(notes_dir), FakeTranscriber(), formatter, created_at=CREATED, temp_dir=tmp_path
    )
    assert result is not None
    assert result.formatted is False
    assert result.format_error == "surprise bug"
    content = result.path.read_text(encoding="utf-8")
    assert 'format_error: "surprise bug"' in content
    assert RAW in content


def test_blank_formatted_output_falls_back(tmp_path):
    notes_dir = tmp_path / "notes"
    formatter = FakeFormatter(notes_dir=notes_dir, text="   \n  ")
    result = process_recording(
        tone(), SR, NoteStore(notes_dir), FakeTranscriber(), formatter, created_at=CREATED, temp_dir=tmp_path
    )
    assert result is not None
    assert result.formatted is False
    assert result.format_error == "Ollama returned an empty response."
    assert f"# Original transcript\n\n{RAW}" in result.path.read_text(encoding="utf-8")


def test_empty_transcript_saves_no_note_and_deletes_audio(tmp_path):
    notes_dir = tmp_path / "notes"
    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir()
    formatter = FakeFormatter()
    result = process_recording(
        tone(), SR, NoteStore(notes_dir), FakeTranscriber(text="   "), formatter,
        created_at=CREATED, temp_dir=temp_dir,
    )
    assert result is None
    assert not notes_dir.exists()
    assert not list(temp_dir.iterdir())
    assert formatter.calls == []


def test_transcription_failure_deletes_temp_audio_and_saves_nothing(tmp_path):
    notes_dir = tmp_path / "notes"
    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir()
    transcriber = FakeTranscriber(error=TranscriptionError("model missing"))
    formatter = FakeFormatter()
    with pytest.raises(TranscriptionError, match="model missing"):
        process_recording(
            tone(), SR, NoteStore(notes_dir), transcriber, formatter,
            created_at=CREATED, temp_dir=temp_dir,
        )
    assert not list(temp_dir.iterdir())
    assert not Path(transcriber.calls[0]["path"]).exists()
    assert not notes_dir.exists()
    assert formatter.calls == []


def test_silent_or_short_audio_never_reaches_transcriber(tmp_path):
    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir()
    transcriber = FakeTranscriber()
    formatter = FakeFormatter()
    for audio in [np.zeros(SR, dtype=np.float32), np.full(SR // 10, 0.5, dtype=np.float32)]:
        assert process_recording(
            audio, SR, NoteStore(tmp_path / "notes"), transcriber, formatter,
            created_at=CREATED, temp_dir=temp_dir,
        ) is None
    assert transcriber.calls == []
    assert not list(temp_dir.iterdir())
    assert not (tmp_path / "notes").exists()


def test_duration_uses_actual_sample_count(tmp_path):
    audio = tone(seconds=2.5)
    result = process_recording(
        audio, SR, NoteStore(tmp_path / "notes"), FakeTranscriber(), FakeFormatter(),
        created_at=CREATED, temp_dir=tmp_path,
    )
    assert result is not None
    assert result.duration_seconds == pytest.approx(2.5)
    assert "duration_seconds: 2.50" in result.path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "audio,expected",
    [
        (None, True),
        (np.zeros(0, dtype=np.float32), True),
        (np.full(SR // 4 - 1, 0.5, dtype=np.float32), True),  # just under 0.25 s
        (np.zeros(SR, dtype=np.float32), True),
        (np.full(SR, 0.00001, dtype=np.float32), True),  # below silence threshold
        (np.full(SR // 4, 0.01, dtype=np.float32), False),  # exactly 0.25 s
        (tone(), False),
        (np.array([np.nan] * SR, dtype=np.float32), True),
    ],
)
def test_is_empty_audio(audio, expected):
    assert is_empty_audio(audio, SR) is expected
