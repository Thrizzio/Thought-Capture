"""Terminal interface: Enter to start recording, Enter to stop."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from . import __version__, config
from .audio import cleanup_orphaned_audio
from .formatter import OllamaFormatter
from .notes import NoteStore
from .pipeline import is_empty_audio, process_recording
from .recorder import MicrophoneError, SoundDeviceRecorder
from .transcribe import FasterWhisperTranscriber, TranscriptionError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thoughtcapture",
        description="ThoughtCapture v0.1 - local-first voice notes for Windows.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--notes-dir",
        type=Path,
        default=None,
        help="Where to save Markdown notes (default: %%LOCALAPPDATA%%\\ThoughtCapture\\notes).",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Spoken language code for Whisper, e.g. en (default: auto-detect).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Record and save one note, then exit.",
    )
    return parser


def run_cli(
    *,
    recorder: Any,
    transcriber: Any,
    formatter: Any,
    notes_dir: str | os.PathLike[str] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], Any] = print,
    once: bool = False,
) -> int:
    """Run the interactive recording loop. Returns a process exit code."""
    store = NoteStore(notes_dir)
    output_fn(f"ThoughtCapture v{__version__} - local-first voice notes")
    output_fn(f"Notes folder: {store.notes_dir}")

    try:
        recorder.check_available()
    except MicrophoneError as exc:
        output_fn(f"Microphone unavailable: {exc}")
        output_fn("Connect a microphone and run ThoughtCapture again.")
        return 1

    try:
        while True:
            try:
                input_fn("Press Enter to start recording (Ctrl+C to quit)... ")
            except (EOFError, KeyboardInterrupt):
                output_fn("")
                output_fn("Goodbye.")
                return 0

            try:
                recorder.start()
            except MicrophoneError as exc:
                output_fn(f"Microphone unavailable: {exc}")
                output_fn("Make sure a microphone is connected, then try again.")
                return 1

            output_fn("Recording... Press Enter to stop.")
            cancelled = False
            try:
                input_fn("")
            except (EOFError, KeyboardInterrupt):
                cancelled = True

            try:
                audio = recorder.stop()
            except Exception as exc:
                output_fn(f"Could not stop the recording cleanly: {exc}")
                return 1

            if cancelled:
                output_fn("")
                output_fn("Recording cancelled - nothing was saved.")
                return 0

            samplerate = int(getattr(recorder, "samplerate", config.SAMPLE_RATE))
            duration = len(audio) / float(samplerate)
            if is_empty_audio(audio, samplerate):
                output_fn(
                    f"Recording contained no usable audio ({duration:.2f} s) - no note saved."
                )
                if once:
                    return 0
                continue

            output_fn("Transcribing with faster-whisper small on CPU (INT8)...")
            if not getattr(transcriber, "is_loaded", True):
                output_fn("(The first run downloads the model, about 460 MB.)")
            try:
                result = process_recording(
                    audio,
                    samplerate,
                    store,
                    transcriber,
                    formatter,
                    on_status=output_fn,
                )
            except TranscriptionError as exc:
                output_fn(f"Transcription failed: {exc}")
                output_fn("No note was saved. Temporary audio was deleted.")
                if once:
                    return 1
                continue
            except OSError as exc:
                output_fn(f"Could not save the note: {exc}")
                if once:
                    return 1
                continue

            if result is None:
                output_fn("No speech detected - no note saved.")
            else:
                output_fn(f"Transcription: {result.transcription_seconds:.2f} s")
                if result.formatted:
                    output_fn(
                        f"Formatting:    {result.formatting_seconds:.2f} s "
                        f"(Ollama {result.formatting_model})"
                    )
                    output_fn(
                        "Saved formatted note with the original transcript preserved."
                    )
                else:
                    output_fn(
                        f"Formatting:    failed after "
                        f"{result.formatting_seconds:.2f} s - {result.format_error}"
                    )
                    output_fn(
                        "Saved the original transcript instead "
                        "(Ollama formatting unavailable)."
                    )
                output_fn(f"Note: {result.path}")

            if once:
                return 0
    finally:
        if getattr(recorder, "is_recording", False):
            try:
                recorder.abort()
            except Exception:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cleanup_orphaned_audio()
    except Exception:
        pass
    recorder = SoundDeviceRecorder()
    transcriber = FasterWhisperTranscriber(language=args.language)
    formatter = OllamaFormatter()
    try:
        return run_cli(
            recorder=recorder,
            transcriber=transcriber,
            formatter=formatter,
            notes_dir=args.notes_dir,
            once=args.once,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
