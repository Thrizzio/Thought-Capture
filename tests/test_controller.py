from pathlib import Path

import numpy as np
import pytest

from thoughtcapture.app_controller import AppState, VoiceCaptureController
from thoughtcapture.pipeline import ProcessingResult
from thoughtcapture.recorder import MicrophoneError

SR = 16000


def tone(seconds=1.0, amplitude=0.2):
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def make_result(tmp_path, *, formatted=True, format_error=None, formatted_text="## Clean", model="gemma3:1b"):
    return ProcessingResult(
        path=Path(tmp_path) / "2026-12-30_140510.md",
        transcript="raw transcript",
        formatted=formatted,
        formatted_text=formatted_text if formatted else None,
        transcription_seconds=1.25,
        formatting_seconds=0.5,
        formatting_model=model,
        format_error=format_error,
        duration_seconds=2.0,
    )


class FakeRecorder:
    def __init__(self, events, audio=None, available_error=None, start_error=None, stop_error=None):
        self.events = events
        self.audio = tone() if audio is None else audio
        self.samplerate = SR
        self.available_error = available_error
        self.start_error = start_error
        self.stop_error = stop_error
        self.is_recording = False
        self.start_calls = 0
        self.stop_calls = 0
        self.abort_calls = 0

    def check_available(self):
        self.events.append("check")
        if self.available_error is not None:
            raise self.available_error
        return 0

    def start(self):
        self.events.append("start")
        if self.start_error is not None:
            raise self.start_error
        self.start_calls += 1
        self.is_recording = True

    def stop(self):
        self.events.append("stop")
        if self.stop_error is not None:
            raise self.stop_error
        self.stop_calls += 1
        self.is_recording = False
        return self.audio

    def abort(self):
        self.events.append("abort")
        self.abort_calls += 1
        self.is_recording = False


class FakeCues:
    def __init__(self, events, start_error=None, stop_error=None):
        self.events = events
        self.start_error = start_error
        self.stop_error = stop_error
        self.start_calls = 0
        self.stop_calls = 0

    def play_start(self):
        self.events.append("cue_start")
        self.start_calls += 1
        if self.start_error is not None:
            raise self.start_error

    def play_stop(self):
        self.events.append("cue_stop")
        self.stop_calls += 1
        if self.stop_error is not None:
            raise self.stop_error


class SubmitBox:
    def __init__(self):
        self.jobs = []
        self.error = None

    def __call__(self, job):
        if self.error is not None:
            raise self.error
        self.jobs.append(job)


class Harness:
    def __init__(
        self,
        *,
        audio=None,
        available_error=None,
        start_error=None,
        stop_error=None,
        cue_start_error=None,
        cue_stop_error=None,
    ):
        self.events = []
        self.notifications = []
        self.states = []
        self.recorder = FakeRecorder(
            self.events,
            audio=audio,
            available_error=available_error,
            start_error=start_error,
            stop_error=stop_error,
        )
        self.cues = FakeCues(
            self.events, start_error=cue_start_error, stop_error=cue_stop_error
        )
        self.submit_box = SubmitBox()
        self.controller = VoiceCaptureController(
            recorder=self.recorder,
            transcriber=object(),
            formatter=object(),
            store=object(),
            cues=self.cues,
            submit=self.submit_box,
            notify=self._notify,
            on_state_change=self._state,
        )

    def _notify(self, level, title, message):
        self.notifications.append((level, title, message))

    def _state(self, state, detail):
        self.states.append((state, detail))

    @property
    def state(self):
        return self.controller.state

    def start_and_stop(self):
        assert self.controller.handle_hotkey() is True
        assert self.controller.handle_hotkey() is True
        return self.submit_box.jobs[-1]


# --------------------------------------------------------------- happy paths
def test_first_hotkey_records_second_stops_and_submits_with_cues_outside_recording():
    h = Harness()
    assert h.state is AppState.IDLE

    assert h.controller.handle_hotkey() is True
    assert h.state is AppState.RECORDING
    assert h.recorder.start_calls == 1
    # Start cue completes before the microphone stream opens.
    assert h.events == ["check", "cue_start", "start"]
    assert h.notifications == []

    assert h.controller.handle_hotkey() is True
    assert h.state is AppState.PROCESSING
    # Microphone closes first; the stop cue plays only after that.
    assert h.events == ["check", "cue_start", "start", "stop", "cue_stop"]
    assert h.events.index("stop") < h.events.index("cue_stop")
    assert not h.recorder.is_recording
    assert len(h.submit_box.jobs) == 1
    job = h.submit_box.jobs[0]
    assert job.samplerate == SR
    np.testing.assert_array_equal(job.audio, h.recorder.audio)
    assert [state for state, _detail in h.states] == [AppState.RECORDING, AppState.PROCESSING]
    assert not h.controller.is_shutdown


def test_hotkey_ignored_while_processing_prevents_overlapping_recordings_and_pipelines():
    h = Harness()
    h.start_and_stop()
    events_before = list(h.events)
    states_before = list(h.states)

    assert h.controller.handle_hotkey() is False
    assert h.controller.handle_hotkey() is False

    assert h.state is AppState.PROCESSING
    assert h.events == events_before  # no cue, no start/stop
    assert h.recorder.start_calls == 1
    assert h.recorder.stop_calls == 1
    assert len(h.submit_box.jobs) == 1
    assert h.states == states_before


def test_raw_saved_notification_then_formatting_completion_returns_to_idle(tmp_path):
    h = Harness()
    job = h.start_and_stop()
    result = make_result(tmp_path)

    h.controller.on_worker_status(job.id, f"Original transcript saved to {result.path}")
    assert h.state is AppState.PROCESSING
    assert h.notifications[-1] == (
        "info",
        "Transcript saved safely",
        f"{result.path}\nFormatting with Ollama...",
    )

    count = len(h.notifications)
    h.controller.on_worker_status(job.id, "Formatting with Ollama (gemma3:1b)...")
    assert len(h.notifications) == count  # progress chatter does not spam

    h.controller.on_worker_success(job.id, result)
    assert h.state is AppState.IDLE
    assert not h.controller.has_active_job
    assert h.controller.active_job_id is None
    assert h.notifications[-1] == (
        "info",
        "Note formatted and saved",
        f"{result.path}\nTranscription 1.25 s | Formatting 0.50 s (gemma3:1b)",
    )
    assert [state for state, _detail in h.states] == [
        AppState.RECORDING,
        AppState.PROCESSING,
        AppState.IDLE,
    ]
    assert "Saved" in h.states[-1][1]


def test_formatting_failure_is_a_warning_and_note_stays_saved_idle(tmp_path):
    h = Harness()
    job = h.start_and_stop()
    result = make_result(
        tmp_path, formatted=False, format_error="Ollama is not reachable at http://127.0.0.1:11434."
    )

    h.controller.on_worker_success(job.id, result)

    assert h.state is AppState.IDLE  # transcript was saved; not an error state
    assert h.controller.error_message is None
    assert not h.controller.has_active_job
    level, title, message = h.notifications[-1]
    assert level == "warning"
    assert title == "Formatting failed - transcript saved safely"
    assert "Ollama is not reachable" in message
    assert str(result.path) in message
    assert all(level != "error" for level, _t, _m in h.notifications)


def test_no_speech_result_is_warning_and_returns_to_idle(tmp_path):
    h = Harness()
    job = h.start_and_stop()
    h.controller.on_worker_success(job.id, None)
    assert h.state is AppState.IDLE
    assert h.notifications[-1] == (
        "warning",
        "No speech detected",
        "Whisper found no speech in the recording, so no note was saved.",
    )
    assert h.controller.error_message is None


def test_worker_failure_sets_error_state_and_next_hotkey_retries(tmp_path):
    h = Harness()
    job = h.start_and_stop()

    h.controller.on_worker_failure(job.id, "Transcription failed: model missing")

    assert h.state is AppState.ERROR
    assert h.controller.error_message == "Transcription failed: model missing"
    assert not h.controller.has_active_job
    assert h.notifications[-1] == (
        "error",
        "ThoughtCapture error",
        "Transcription failed: model missing",
    )

    # A hotkey press from ERROR retries recording and clears the previous error.
    assert h.controller.handle_hotkey() is True
    assert h.state is AppState.RECORDING
    assert h.controller.error_message is None
    assert h.events[-3:] == ["check", "cue_start", "start"]
    assert [state for state, _detail in h.states] == [
        AppState.RECORDING,
        AppState.PROCESSING,
        AppState.ERROR,
        AppState.RECORDING,
    ]


def test_stale_worker_results_after_completion_are_ignored(tmp_path):
    h = Harness()
    job = h.start_and_stop()
    h.controller.on_worker_success(job.id, make_result(tmp_path))
    notification_count = len(h.notifications)
    state_count = len(h.states)

    h.controller.on_worker_status(job.id, "Original transcript saved to C:\\late.md")
    h.controller.on_worker_success(job.id, make_result(tmp_path))
    h.controller.on_worker_failure(job.id, "late failure")

    assert h.state is AppState.IDLE
    assert h.controller.error_message is None
    assert len(h.notifications) == notification_count
    assert len(h.states) == state_count


def test_worker_events_for_a_different_job_id_are_ignored(tmp_path):
    h = Harness()
    job = h.start_and_stop()
    notification_count = len(h.notifications)

    h.controller.on_worker_success(job.id + 1, make_result(tmp_path))
    h.controller.on_worker_failure(job.id + 1, "wrong job")
    h.controller.on_worker_status(job.id + 1, "Original transcript saved to X")

    assert h.state is AppState.PROCESSING
    assert h.controller.active_job_id == job.id
    assert len(h.notifications) == notification_count

    h.controller.on_worker_success(job.id, make_result(tmp_path))
    assert h.state is AppState.IDLE


# ------------------------------------------------------- empty/error handling
@pytest.mark.parametrize(
    "audio",
    [
        np.zeros(0, dtype=np.float32),
        np.zeros(SR, dtype=np.float32),
        np.full(SR // 10, 0.4, dtype=np.float32),
    ],
)
def test_empty_or_silent_recording_does_not_submit_a_job(audio):
    h = Harness(audio=audio)
    assert h.controller.handle_hotkey() is True
    assert h.controller.handle_hotkey() is True

    assert h.state is AppState.IDLE
    assert h.submit_box.jobs == []
    assert h.events == ["check", "cue_start", "start", "stop", "cue_stop"]
    assert h.notifications == [
        (
            "warning",
            "No usable audio",
            "The recording was empty, too short or silent, so no note was saved.",
        )
    ]
    assert [state for state, _detail in h.states] == [AppState.RECORDING, AppState.IDLE]


def test_unavailable_microphone_sets_error_without_cue_or_stream_and_can_retry():
    h = Harness(available_error=MicrophoneError("No microphone (input device) found."))

    assert h.controller.handle_hotkey() is False

    assert h.state is AppState.ERROR
    assert h.events == ["check"]  # no cue for a microphone that cannot record
    assert h.recorder.start_calls == 0
    assert h.submit_box.jobs == []
    assert h.controller.error_message == (
        "Microphone unavailable: No microphone (input device) found."
    )
    assert h.notifications[-1] == (
        "error",
        "ThoughtCapture error",
        "Microphone unavailable: No microphone (input device) found.",
    )

    h.recorder.available_error = None
    assert h.controller.handle_hotkey() is True
    assert h.state is AppState.RECORDING
    assert h.controller.error_message is None
    assert h.events == ["check", "check", "cue_start", "start"]


def test_recorder_start_failure_after_cue_sets_error_state():
    h = Harness(start_error=MicrophoneError("Could not start recording: device busy"))
    assert h.controller.handle_hotkey() is False
    assert h.state is AppState.ERROR
    assert h.events == ["check", "cue_start", "start"]
    assert h.recorder.start_calls == 0
    assert not h.recorder.is_recording
    assert h.notifications[-1] == (
        "error",
        "ThoughtCapture error",
        "Microphone unavailable: Could not start recording: device busy",
    )


def test_cue_failure_never_blocks_recording():
    h = Harness(cue_start_error=RuntimeError("no sound device"))
    assert h.controller.handle_hotkey() is True
    assert h.state is AppState.RECORDING
    assert h.events == ["check", "cue_start", "start"]
    assert h.recorder.start_calls == 1


def test_stop_cue_failure_never_blocks_processing():
    h = Harness(cue_stop_error=RuntimeError("no sound device"))
    job = h.start_and_stop()
    assert job is not None
    assert h.state is AppState.PROCESSING


def test_stop_failure_aborts_recording_and_does_not_submit():
    h = Harness(stop_error=RuntimeError("stream died"))
    assert h.controller.handle_hotkey() is True
    assert h.controller.handle_hotkey() is False

    assert h.state is AppState.ERROR
    assert h.events == ["check", "cue_start", "start", "stop", "abort"]
    assert "cue_stop" not in h.events
    assert h.submit_box.jobs == []
    assert not h.recorder.is_recording
    assert h.notifications[-1] == (
        "error",
        "ThoughtCapture error",
        "Could not stop the recording: stream died",
    )


def test_submit_failure_sets_error_clears_active_job_and_allows_retry():
    h = Harness()
    assert h.controller.handle_hotkey() is True
    h.submit_box.error = RuntimeError("thread died")
    assert h.controller.handle_hotkey() is False

    assert h.state is AppState.ERROR
    assert h.submit_box.jobs == []
    assert h.controller.active_job_id is None
    assert h.controller.error_message == "Could not start background processing: thread died"
    assert h.notifications[-1] == (
        "error",
        "ThoughtCapture error",
        "Could not start background processing: thread died",
    )

    h.submit_box.error = None
    assert h.controller.handle_hotkey() is True
    assert h.state is AppState.RECORDING
    assert h.controller.error_message is None


def test_duplicate_recording_is_prevented_when_recorder_is_already_active():
    h = Harness()
    h.recorder.is_recording = True  # e.g. stale state from an earlier bug

    assert h.controller.handle_hotkey() is False

    assert h.state is AppState.ERROR
    assert h.controller.error_message == "A recording is already in progress."
    assert h.events == []  # no second check, cue or stream
    assert h.recorder.start_calls == 0
    assert h.notifications[-1] == (
        "error",
        "ThoughtCapture error",
        "A recording is already in progress.",
    )


def test_max_duration_only_stops_an_active_recording():
    h = Harness()
    assert h.controller.on_max_duration() is False
    assert h.events == []

    assert h.controller.handle_hotkey() is True
    assert h.controller.on_max_duration() is True

    assert h.state is AppState.PROCESSING
    assert h.events == ["check", "cue_start", "start", "stop", "cue_stop"]
    assert len(h.submit_box.jobs) == 1
    # A late timer tick while processing must not stop or start anything else.
    assert h.controller.on_max_duration() is False
    assert h.controller.on_max_duration() is False
    assert len(h.submit_box.jobs) == 1
    assert h.recorder.stop_calls == 1


def test_notification_callback_failure_does_not_break_state_machine(tmp_path):
    h = Harness(audio=np.zeros(0, dtype=np.float32))

    def broken_notify(*args):
        raise RuntimeError("tray gone")

    h.controller._notify = broken_notify
    assert h.controller.handle_hotkey() is True
    assert h.controller.handle_hotkey() is True  # must not raise
    assert h.state is AppState.IDLE

    h2 = Harness()
    job = h2.start_and_stop()
    h2.controller._notify = broken_notify
    h2.controller.on_worker_failure(job.id, "boom")  # must not raise
    assert h2.state is AppState.ERROR


def test_clear_error_and_external_report_error():
    h = Harness()
    assert h.controller.clear_error() is False
    assert h.controller.handle_hotkey() is True
    assert h.controller.clear_error() is False  # only valid in ERROR

    h.recorder.audio = np.zeros(0, dtype=np.float32)
    h.controller.handle_hotkey()  # empty -> IDLE (warning notification)
    h.notifications.clear()
    h.controller.report_error("Hotkey unavailable: denied", notify_user=False)

    assert h.state is AppState.ERROR
    assert h.controller.error_message == "Hotkey unavailable: denied"
    assert h.notifications == []  # caller shows its own themed notification
    assert h.controller.clear_error() is True
    assert h.state is AppState.IDLE
    assert h.controller.error_message is None


# ------------------------------------------------------------------ shutdown
def test_safe_shutdown_while_recording_aborts_microphone_and_saves_nothing():
    h = Harness()
    assert h.controller.handle_hotkey() is True
    events_before = list(h.events)

    h.controller.shutdown()
    h.controller.shutdown()  # idempotent

    assert h.controller.is_shutdown
    assert h.state is AppState.IDLE
    assert h.events == events_before + ["abort"]
    assert h.recorder.abort_calls == 1
    assert not h.recorder.is_recording
    assert h.submit_box.jobs == []
    assert "cue_stop" not in h.events
    assert h.notifications == []

    # Hotkeys and timer callbacks after shutdown are no-ops.
    assert h.controller.handle_hotkey() is False
    assert h.controller.on_max_duration() is False
    assert h.events == events_before + ["abort"]


def test_safe_shutdown_while_processing_ignores_late_worker_events(tmp_path):
    h = Harness()
    job = h.start_and_stop()
    h.controller.shutdown()

    assert h.state is AppState.IDLE
    assert not h.controller.has_active_job
    states_count = len(h.states)
    notifications_count = len(h.notifications)
    events_before = list(h.events)

    h.controller.on_worker_status(job.id, "Original transcript saved to C:\\late.md")
    h.controller.on_worker_success(job.id, make_result(tmp_path))
    h.controller.on_worker_failure(job.id, "late failure")

    assert h.state is AppState.IDLE
    assert h.controller.error_message is None
    assert len(h.notifications) == notifications_count
    assert len(h.states) == states_count
    assert h.events == events_before
    assert h.controller.handle_hotkey() is False


def test_shutdown_from_error_state_clears_error_without_notification():
    h = Harness()
    h.controller.report_error("something broke")
    notifications_count = len(h.notifications)
    h.controller.shutdown()
    assert h.state is AppState.IDLE
    assert h.controller.error_message is None
    assert len(h.notifications) == notifications_count
