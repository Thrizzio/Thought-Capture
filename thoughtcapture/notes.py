"""Timestamped Markdown notes under %LOCALAPPDATA%\\ThoughtCapture\\notes."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

from . import config


def _yaml_string(value: str) -> str:
    # JSON strings are valid YAML double-quoted scalars.
    return json.dumps(value, ensure_ascii=False)


def render_note(
    *,
    created_at: datetime,
    duration_seconds: float,
    transcript: str,
    transcription_seconds: float,
    formatting_seconds: float,
    formatting_model: str,
    formatted_text: str | None = None,
    formatted: bool = False,
    format_error: str | None = None,
) -> str:
    """Render a complete Markdown note with frontmatter and raw transcript.

    The original transcript is always included verbatim. When ``formatted`` is
    true the AI-formatted note is placed first and the raw transcript follows
    under "## Original transcript"; otherwise the raw transcript is the body.
    """
    title = f"Thought Capture {created_at.strftime('%Y-%m-%d %H:%M:%S')}"
    raw_transcript = transcript.strip()
    lines = [
        "---",
        f"title: {_yaml_string(title)}",
        f"created: {created_at.isoformat(timespec='seconds')}",
        f"duration_seconds: {duration_seconds:.2f}",
        f"transcription_seconds: {transcription_seconds:.2f}",
        f"formatting_seconds: {formatting_seconds:.2f}",
        f"formatted: {'true' if formatted else 'false'}",
        f"formatting_model: {_yaml_string(formatting_model)}",
        f"format_error: {_yaml_string(format_error) if format_error else 'null'}",
        "---",
        "",
    ]
    if formatted and formatted_text and formatted_text.strip():
        lines.extend(
            [
                formatted_text.strip(),
                "",
                "## Original transcript",
                "",
                raw_transcript,
                "",
            ]
        )
    else:
        lines.extend(["# Original transcript", "", raw_transcript, ""])
    return "\n".join(lines)


class NoteStore:
    """Creates and atomically updates notes in the notes directory."""

    def __init__(self, notes_dir: str | os.PathLike[str] | None = None) -> None:
        self.notes_dir = Path(notes_dir) if notes_dir is not None else config.default_notes_dir()

    def ensure_dir(self) -> Path:
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        return self.notes_dir

    def _candidate(self, created_at: datetime, attempt: int) -> Path:
        stamp = created_at.strftime("%Y-%m-%d_%H%M%S")
        suffix = "" if attempt == 0 else f"-{attempt + 1}"
        return self.notes_dir / f"{stamp}{suffix}.md"

    def write_new(self, content: str, created_at: datetime) -> Path:
        """Write a new note without overwriting an existing one."""
        self.ensure_dir()
        attempt = 0
        while True:
            path = self._candidate(created_at, attempt)
            try:
                with open(path, "x", encoding="utf-8", newline="\n") as handle:
                    handle.write(content)
                return path
            except FileExistsError:
                attempt += 1

    def replace(self, path: str | os.PathLike[str], content: str) -> Path:
        """Atomically replace an existing note (used after formatting)."""
        target = Path(path)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".thoughtcapture-", suffix=".tmp", dir=str(target.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except BaseException:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            raise
        return target
