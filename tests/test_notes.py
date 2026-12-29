from datetime import datetime, timedelta, timezone
from pathlib import Path

from thoughtcapture import config
from thoughtcapture.notes import NoteStore, render_note

CREATED = datetime(2026, 12, 30, 14, 5, 10, tzinfo=timezone(timedelta(hours=5, minutes=30)))


def make_note(**overrides):
    fields = {
        "created_at": CREATED,
        "duration_seconds": 12.345,
        "transcript": "um so this is the raw transcript",
        "transcription_seconds": 3.21,
        "formatting_seconds": 0.87,
        "formatting_model": "gemma3:1b",
        "formatted_text": "## Summary\n\n- Clean point",
        "formatted": True,
        "format_error": None,
    }
    fields.update(overrides)
    return render_note(**fields)


def test_default_notes_dir_uses_localappdata(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config.default_notes_dir() == tmp_path / "ThoughtCapture" / "notes"


def test_default_notes_dir_falls_back_to_home(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert config.default_notes_dir() == tmp_path / "AppData" / "Local" / "ThoughtCapture" / "notes"


def test_render_formatted_note_keeps_original_transcript_verbatim():
    content = make_note()
    assert content.startswith("---\n")
    assert 'title: "Thought Capture 2026-12-30 14:05:10"' in content
    assert "created: 2026-12-30T14:05:10+05:30" in content
    assert "duration_seconds: 12.35" in content
    assert "transcription_seconds: 3.21" in content
    assert "formatting_seconds: 0.87" in content
    assert "formatted: true" in content
    assert 'formatting_model: "gemma3:1b"' in content
    assert "format_error: null" in content
    assert "## Summary\n\n- Clean point" in content
    assert "## Original transcript\n\num so this is the raw transcript" in content
    # formatted body comes before the preserved transcript
    assert content.index("## Summary") < content.index("## Original transcript")


def test_render_fallback_note_is_the_raw_transcript():
    content = make_note(
        formatted=False,
        formatted_text=None,
        format_error='Ollama is "down"\n(retry later)',
    )
    assert "formatted: false" in content
    assert 'format_error: "Ollama is \\"down\\"\\n(retry later)"' in content
    assert "# Original transcript\n\num so this is the raw transcript" in content
    assert "## Summary" not in content
    assert "## Original transcript" not in content


def test_write_new_creates_timestamped_file_and_avoids_collisions(tmp_path):
    store = NoteStore(tmp_path / "notes")
    first = store.write_new("first", CREATED)
    second = store.write_new("second", CREATED)
    third = store.write_new("third", CREATED)

    assert first.name == "2026-12-30_140510.md"
    assert second.name == "2026-12-30_140510-2.md"
    assert third.name == "2026-12-30_140510-3.md"
    assert first.read_text(encoding="utf-8") == "first"
    assert second.read_text(encoding="utf-8") == "second"
    assert third.read_text(encoding="utf-8") == "third"


def test_write_new_creates_missing_directory(tmp_path):
    notes_dir = tmp_path / "nested" / "notes"
    path = NoteStore(notes_dir).write_new("hello", CREATED)
    assert path.exists()
    assert path.parent == notes_dir


def test_write_new_uses_utf8_and_lf_line_endings(tmp_path):
    store = NoteStore(tmp_path)
    path = store.write_new("line one\nline two \u2013 caf\u00e9\n", CREATED)
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    assert "caf\u00e9" in raw.decode("utf-8")


def test_replace_swaps_content_atomically_and_leaves_no_temp_files(tmp_path):
    store = NoteStore(tmp_path)
    path = store.write_new("raw content", CREATED)
    store.replace(path, "formatted content")
    assert path.read_text(encoding="utf-8") == "formatted content"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2026-12-30_140510.md"]


def test_replace_cleans_up_temp_file_on_failure(tmp_path, monkeypatch):
    store = NoteStore(tmp_path)
    path = store.write_new("raw content", CREATED)

    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("thoughtcapture.notes.os.replace", failing_replace)
    try:
        store.replace(path, "new content")
    except OSError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected OSError")

    assert sorted(p.name for p in tmp_path.iterdir()) == ["2026-12-30_140510.md"]
    assert path.read_text(encoding="utf-8") == "raw content"
