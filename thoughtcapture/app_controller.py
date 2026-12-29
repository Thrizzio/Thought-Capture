"""Qt-free state machine for global voice capture.

The Qt tray layer only owns timers, threads, the hotkey listener and widgets;
all capture rules live here so they can be tested without a GUI:

* idle -> recording -> processing -> idle (or error)
* hotkeys while processing are ignored (no overlapping recordings/pipelines)
* the start cue plays before the microphone opens and the stop cue after it
  closes, so cues never end up in the recording
* worker callbacks are tagged with a job id; stale results from a previous or
  shut-down job are ignored
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from . import config
from .pipeline import is_empty_audio
from .recorder import MicrophoneError

RAW_SAVED_PREFIX = "Original transcript saved to "


class AppState(str, Enum):
    IDLE = "idle"
    RECORDING = "recording"
    PROCESSING = "processing"
    ERROR = "error"


@dataclass(frozen=True)
class ProcessingJob:
    """One stopped, non-empty recording handed to a background worker."""

    id: int
    audio: np.ndarray
    samplerate: int


NotifyFn = Callable[[str, str, str], None]  # (level, title, message)
StateFn = Callable[[AppState, str], None]
SubmitFn = Callable[[ProcessingJob], None]


class VoiceCaptureController:
    def __init__(
        self,
        *,
        recorder: Any,
        transcriber: Any,
        formatter: Any,
        store: Any,
        cues: Any,
        submit: SubmitFn,
        notify: NotifyFn,
        on_state_change: StateFn | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.recorder = recorder
        self.transcriber = transcriber
        self.formatter = formatter
        self.store = store
        self.cues = cues
        self._submit = submit
        self._notify = notify
        self._on_state_change = on_state_change
        self._clock = clock
        self.state = AppState.IDLE
        self.detail = "Idle"
        self.error_message: str | None = None
        self._next_job_id = 0
        self._active_job_id: int | None = None
        self._shutdown = False

    # ------------------------------------------------------------------ helpers
    @property
    def is_shutdown(self) -> bool:
        return self._shutdown

    @property
    def has_active_job(self) -> bool:
        return self._active_job_id is not None

    @property
    def active_job_id(self) -> int | None:
        return self._active_job_id

    def _set_state(self, state: AppState, detail: str) -> None:
        changed = state is not self.state or detail != self.detail
        self.state = state
        self.detail = detail
        if changed and self._on_state_change is not None:
            self._on_state_change(state, detail)

    def _notify_user(self, level: str, title: str, message: str) -> None:
        try:
            self._notify(level, title, message)
        except Exception:
            # Notification failures must never break capture or persistence.
            pass

    def _fail(self, message: str) -> None:
        self.error_message = message
        self._set_state(AppState.ERROR, message)
        self._notify_user("error", "ThoughtCapture error", message)

    # ------------------------------------------------------------- public API
    def handle_hotkey(self) -> bool:
        """Handle one debounced hotkey press (or tray menu action).

        Returns True when the press caused an action.
        """
        if self._shutdown:
            return False
        if self.state in (AppState.IDLE, AppState.ERROR):
            return self._begin_recording()
        if self.state is AppState.RECORDING:
            return self._finish_recording()
        # PROCESSING: ignore so recordings and pipelines never overlap.
        return False

    def on_max_duration(self) -> bool:
        """Called by the UI timer when the recording reaches its limit."""
        if self._shutdown or self.state is not AppState.RECORDING:
            return False
        return self._finish_recording()

    def report_error(self, message: str, *, notify_user: bool = True) -> None:
        """Surface an external error (for example hotkey registration failure).

        ``notify_user=False`` lets the caller show its own themed notification.
        """
        if self._shutdown:
            return
        if notify_user:
            self._fail(message)
            return
        self.error_message = message
        self._set_state(AppState.ERROR, message)

    def clear_error(self) -> bool:
        if self._shutdown or self.state is not AppState.ERROR:
            return False
        if self._active_job_id is not None:
            return False
        self.error_message = None
        self._set_state(AppState.IDLE, "Idle")
        return True

    # ------------------------------------------------------------- recording
    def _begin_recording(self) -> bool:
        if self._active_job_id is not None:
            self._fail("A note is still being processed. Please wait before recording again.")
            return False
        if getattr(self.recorder, "is_recording", False):
            # Defensive: never open a second stream over an existing recording.
            self._fail("A recording is already in progress.")
            return False

        try:
            self.recorder.check_available()
        except MicrophoneError as exc:
            self._fail(f"Microphone unavailable: {exc}")
            return False
        except Exception as exc:
            self._fail(f"Microphone unavailable: {exc}")
            return False

        # Start cue finishes before the stream opens (no cue in the recording).
        try:
            self.cues.play_start()
        except Exception:
            pass

        try:
            self.recorder.start()
        except MicrophoneError as exc:
            self._fail(f"Microphone unavailable: {exc}")
            return False
        except Exception as exc:
            self._fail(f"Could not start recording: {exc}")
            return False

        self.error_message = None
        self._set_state(AppState.RECORDING, "Recording - press the hotkey to stop")
        return True

    def _finish_recording(self) -> bool:
        try:
            audio = self.recorder.stop()
        except Exception as exc:
            try:
                self.recorder.abort()
            except Exception:
                pass
            self._fail(f"Could not stop the recording: {exc}")
            return False

        # The microphone is closed now; only then play the stop cue.
        try:
            self.cues.play_stop()
        except Exception:
            pass

        samplerate = int(getattr(self.recorder, "samplerate", config.SAMPLE_RATE))
        if is_empty_audio(audio, samplerate):
            self._set_state(AppState.IDLE, "Recording was empty or silent - nothing saved")
            self._notify_user(
                "warning",
                "No usable audio",
                "The recording was empty, too short or silent, so no note was saved.",
            )
            return True

        self._next_job_id += 1
        job = ProcessingJob(
            id=self._next_job_id,
            audio=np.asarray(audio, dtype=np.float32).reshape(-1),
            samplerate=samplerate,
        )
        self._active_job_id = job.id
        self._set_state(AppState.PROCESSING, "Transcribing and formatting...")
        try:
            self._submit(job)
        except Exception as exc:
            if self._active_job_id == job.id:
                self._active_job_id = None
            self._fail(f"Could not start background processing: {exc}")
            return False
        return True

    # ---------------------------------------------------------- worker events
    def _is_current(self, job_id: int) -> bool:
        return (
            not self._shutdown
            and self._active_job_id == job_id
            and self.state is AppState.PROCESSING
        )

    def on_worker_status(self, job_id: int, message: str) -> None:
        """Thread-safe status message forwarded to the UI thread by the tray."""
        if not self._is_current(job_id):
            return
        if message.startswith(RAW_SAVED_PREFIX):
            path = message[len(RAW_SAVED_PREFIX):].strip()
            self._notify_user(
                "info",
                "Transcript saved safely",
                f"{path}\nFormatting with Ollama...",
            )

    def on_worker_success(self, job_id: int, result: Any) -> None:
        if not self._is_current(job_id):
            return
        self._active_job_id = None
        if result is None:
            self._set_state(AppState.IDLE, "No speech detected - nothing saved")
            self._notify_user(
                "warning",
                "No speech detected",
                "Whisper found no speech in the recording, so no note was saved.",
            )
            return

        self._set_state(AppState.IDLE, f"Saved {result.path.name}")
        if result.formatted:
            self._notify_user(
                "info",
                "Note formatted and saved",
                f"{result.path}\n"
                f"Transcription {result.transcription_seconds:.2f} s | "
                f"Formatting {result.formatting_seconds:.2f} s "
                f"({result.formatting_model})",
            )
        else:
            self._notify_user(
                "warning",
                "Formatting failed - transcript saved safely",
                f"{result.format_error}\n{result.path}",
            )

    def on_worker_failure(self, job_id: int, message: str) -> None:
        if not self._is_current(job_id):
            return
        self._active_job_id = None
        self._fail(message)

    # --------------------------------------------------------------- shutdown
    def shutdown(self) -> None:
        """Stop capturing, release the mic and ignore any late worker signals."""
        if self._shutdown:
            return
        self._shutdown = True
        self._active_job_id = None
        if self.state is AppState.RECORDING or getattr(self.recorder, "is_recording", False):
            try:
                self.recorder.abort()
            except Exception:
                pass
        self.error_message = None
        self._set_state(AppState.IDLE, "Stopped")
