import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from thoughtcapture.app_controller import AppState
from thoughtcapture.hotkey import HotkeyError
from thoughtcapture.settings import AppSettings
from thoughtcapture.tray import SettingsDialog, TrayApplication

SR = 16000


def tone(seconds=1.0, amplitude=0.2):
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


class FakeRecorder:
    def __init__(self, device=None):
        self.device = device
        self.samplerate = SR
        self.audio = tone()
        self.is_recording = False
        self.start_calls = 0
        self.stop_calls = 0
        self.abort_calls = 0
        self.events = []

    def check_available(self):
        self.events.append("check")
        return 0

    def start(self):
        self.events.append("start")
        self.start_calls += 1
        self.is_recording = True

    def stop(self):
        self.events.append("stop")
        self.stop_calls += 1
        self.is_recording = False
        return self.audio

    def abort(self):
        self.events.append("abort")
        self.abort_calls += 1
        self.is_recording = False


class FakeCues:
    def __init__(self, events=None):
        self.events = events if events is not None else []
        self.start_calls = 0
        self.stop_calls = 0

    def play_start(self):
        self.events.append("cue_start")
        self.start_calls += 1

    def play_stop(self):
        self.events.append("cue_stop")
        self.stop_calls += 1


class FakeTranscriber:
    def __init__(self, text="um so buy milk and call the dentist tomorrow", gate=None):
        self.text = text
        self.calls = 0
        self.gate = gate

    def transcribe(self, audio_path):
        self.calls += 1
        if self.gate is not None:
            assert self.gate.wait(10), "test gate was never released"
        assert Path(audio_path).exists()
        return self.text, 0.2


class FakeFormatter:
    model = "fake-model"

    def __init__(self, text="## To do\n\n- Buy milk.\n- Call the dentist tomorrow."):
        self.text = text
        self.calls = 0

    def format(self, transcript):
        self.calls += 1
        return self.text


class FakeStartup:
    def __init__(self, fail_set=False):
        self.enabled = False
        self.fail_set = fail_set
        self.calls = []

    def is_enabled(self):
        return self.enabled

    def set_enabled(self, enabled):
        self.calls.append(enabled)
        if self.fail_set:
            raise OSError("registry denied")
        self.enabled = enabled


class FakeHotkey:
    def __init__(self, hotkey, callback, fail=False):
        self.hotkey = hotkey
        self.callback = callback
        self.fail = fail
        self.started = False
        self.stopped = False

    def start(self):
        if self.fail:
            raise HotkeyError(f"Could not register global hotkey '{self.hotkey}': denied")
        self.started = True

    def stop(self):
        self.stopped = True


class HotkeyFactory:
    def __init__(self, failing=()):
        self.failing = set(failing)
        self.created = []

    def __call__(self, hotkey, callback):
        obj = FakeHotkey(hotkey, callback, fail=hotkey in self.failing)
        self.created.append(obj)
        return obj


def wait_until(app, predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return predicate()


def make_tray(app, tmp_path, *, settings=None, hotkey_failing=(), startup=None, **kwargs):
    settings = settings or AppSettings()
    settings_path = tmp_path / "config.json"
    notes_dir = tmp_path / "notes"
    factory = HotkeyFactory(failing=hotkey_failing)
    notifications = []
    recorder = kwargs.pop("recorder", None) or FakeRecorder()
    transcriber = kwargs.pop("transcriber", None) or FakeTranscriber()
    formatter = kwargs.pop("formatter", None) or FakeFormatter()
    cues = kwargs.pop("cues", None) or FakeCues()
    tray_app = TrayApplication(
        app,
        settings=settings,
        settings_path=settings_path,
        notes_dir=notes_dir,
        startup_manager=startup or FakeStartup(),
        hotkey_factory=factory,
        recorder=recorder,
        transcriber=transcriber,
        formatter=formatter,
        cues=cues,
        **kwargs,
    )
    # Capture notifications instead of showing real Windows toast balloons.
    tray_app._notify = lambda level, title, message: notifications.append(
        (level, title, message)
    )
    tray_app.controller._notify = tray_app._notify
    return tray_app, factory, notifications, recorder, transcriber, formatter, cues, settings_path, notes_dir


def test_start_registers_hotkey_shows_tray_and_announces_ready(qapp, tmp_path):
    tray, factory, notifications, recorder, *_ = make_tray(qapp, tmp_path)
    tray.start()
    assert len(factory.created) == 1
    hotkey = factory.created[0]
    assert hotkey.hotkey == "Ctrl+Shift+Space"
    assert hotkey.started and not hotkey.stopped
    assert tray.tray.isVisible()
    assert notifications == [
        (
            "info",
            "ThoughtCapture is running",
            "Press Ctrl+Shift+Space to start or stop recording. "
            "Right-click the tray icon for settings and Exit.",
        )
    ]
    assert tray.controller.state is AppState.IDLE
    tray.dispose()
    assert hotkey.stopped
    assert not tray.tray.isVisible()


def test_hotkey_signal_round_trip_records_saves_note_and_returns_to_idle(qapp, tmp_path):
    tray, factory, notifications, recorder, transcriber, formatter, cues, _config, notes_dir = make_tray(
        qapp, tmp_path
    )
    tray.start()
    activate = factory.created[0].callback

    # pynput thread triggers the callback; Qt queues it onto the GUI thread.
    activate()
    assert tray.controller.state is AppState.IDLE  # not yet delivered
    assert wait_until(qapp, lambda: tray.controller.state is AppState.RECORDING)
    assert tray._record_timer.isActive()
    assert tray._record_timer.interval() == 300_000
    assert recorder.is_recording

    # Second (accepted) press stops and starts background processing.
    tray.hotkey_requested.emit()
    assert wait_until(
        qapp,
        lambda: tray.controller.state is AppState.PROCESSING
        or tray.controller.state is AppState.IDLE,
    )
    assert not tray._record_timer.isActive()
    assert cues.start_calls == 1 and cues.stop_calls == 1
    assert recorder.events == ["check", "start", "stop"]
    assert not recorder.is_recording

    # Processing ignored hotkeys while the worker runs.
    tray.hotkey_requested.emit()
    qapp.processEvents()
    assert recorder.start_calls == 1

    assert wait_until(qapp, lambda: tray.controller.state is AppState.IDLE and tray._active_thread is None)
    assert transcriber.calls == 1
    assert formatter.calls == 1
    notes = list(notes_dir.glob("*.md"))
    assert len(notes) == 1
    content = notes[0].read_text(encoding="utf-8")
    assert "## To do" in content
    assert "## Original transcript\n\num so buy milk and call the dentist tomorrow" in content
    titles = [title for _level, title, _message in notifications]
    assert titles == [
        "ThoughtCapture is running",
        "Transcript saved safely",
        "Note formatted and saved",
    ]
    assert tray.tray.toolTip().startswith("ThoughtCapture - Idle")
    tray.dispose()


def test_hotkey_registration_failure_is_graceful_and_recoverable(qapp, tmp_path):
    tray, factory, notifications, _recorder, *_ = make_tray(
        qapp, tmp_path, hotkey_failing={"Ctrl+Shift+Space"}
    )
    tray.start()

    assert tray.controller.state is AppState.ERROR
    assert "Hotkey unavailable" in tray.controller.error_message
    assert "Use the tray menu to record" in tray.controller.error_message
    assert tray.tray.toolTip().startswith("ThoughtCapture - Error")
    assert "Retry recording" in tray._record_action.text()
    # The error is shown once (not duplicated controller + tray balloons).
    assert [title for _l, title, _m in notifications] == ["Hotkey unavailable"]
    assert notifications[0][0] == "error"
    assert "denied" in notifications[0][2]

    # Recording still works from the tray menu even without a hotkey.
    tray._on_menu_record()
    assert tray.controller.state is AppState.RECORDING
    tray._on_menu_record()
    assert wait_until(qapp, lambda: tray.controller.state is AppState.IDLE and tray._active_thread is None)

    # Changing to a working hotkey via Settings clears the error and persists.
    new_settings = AppSettings(hotkey="Ctrl+Alt+F9")
    assert tray.apply_settings(new_settings) is True
    assert tray.controller.state is AppState.IDLE
    assert tray._hotkey is factory.created[-1]
    assert tray._hotkey.hotkey == "Ctrl+Alt+F9"
    assert tray._hotkey.started
    assert tray.settings.hotkey == "Ctrl+Alt+F9"
    saved = AppSettings.load(tmp_path / "config.json")
    assert saved.hotkey == "Ctrl+Alt+F9"
    tray.dispose()


def test_apply_settings_validates_hotkey_and_rolls_back_registration_failure(qapp, tmp_path):
    tray, factory, notifications, recorder, _t, formatter, _c, settings_path, _n = make_tray(qapp, tmp_path)
    tray.start()
    original_hotkey = tray._hotkey
    original_formatter = tray.formatter

    assert tray.apply_settings(AppSettings(hotkey="NotAKey")) is False
    assert tray.settings.hotkey == "Ctrl+Shift+Space"
    assert not settings_path.exists()
    assert notifications[-1][0] == "error"
    assert notifications[-1][1] == "Invalid hotkey"

    # Registration of the new hotkey fails -> previous one is restored.
    factory.failing.add("Ctrl+Alt+X")
    assert tray.apply_settings(AppSettings(hotkey="Ctrl+Alt+X")) is False
    assert original_hotkey.stopped
    assert tray._hotkey is not original_hotkey
    assert tray._hotkey.hotkey == "Ctrl+Shift+Space"
    assert tray._hotkey.started
    assert tray.settings.hotkey == "Ctrl+Shift+Space"
    assert not settings_path.exists()
    assert tray.formatter is original_formatter
    assert notifications[-1][1] == "Hotkey unavailable"
    assert "previous hotkey" in notifications[-1][2]

    # Successful apply persists everything and updates live objects.
    startup = tray.startup
    tuned = AppSettings(
        hotkey="Ctrl+Alt+F9",
        microphone=3,
        max_recording_seconds=60.0,
        ollama_url=tray.settings.ollama_url,
        ollama_model="gemma4:e2b",
        ollama_keep_alive="10m",
        autostart=True,
    )
    assert tray.apply_settings(tuned) is True
    assert tray.settings == tuned
    assert recorder.device == 3
    assert tray.formatter.model == "gemma4:e2b"
    assert tray.formatter.keep_alive == "10m"
    assert tray.startup.enabled is True
    assert AppSettings.load(settings_path) == tuned
    tray.dispose()


def test_apply_settings_save_failure_rolls_back_hotkey_and_autostart(qapp, tmp_path, monkeypatch):
    startup = FakeStartup()
    tray, factory, notifications, *_ = make_tray(qapp, tmp_path, startup=startup)
    tray.start()
    original_hotkey = tray._hotkey
    startup.calls.clear()

    def failing_save(self, path=None):
        raise OSError("disk full")

    monkeypatch.setattr(AppSettings, "save", failing_save)
    tuned = AppSettings(
        hotkey="Ctrl+Alt+F9",
        autostart=True,
        ollama_url=tray.settings.ollama_url,
        ollama_model=tray.settings.ollama_model,
        ollama_keep_alive=tray.settings.ollama_keep_alive,
    )
    assert tray.apply_settings(tuned) is False
    # Start-with-Windows was toggled back to its old value.
    assert startup.enabled is False
    # The new hotkey was stopped and the old one restored.
    new_hotkey = next(hk for hk in factory.created if hk.hotkey == "Ctrl+Alt+F9")
    assert new_hotkey.stopped
    assert tray._hotkey.hotkey == "Ctrl+Shift+Space"
    assert tray._hotkey.started
    assert original_hotkey.stopped
    assert tray.settings.autostart is False
    assert notifications[-1][:2] == ("error", "Could not save settings")
    tray.dispose()


def test_toggle_autostart_rolls_back_when_registry_fails(qapp, tmp_path):
    startup = FakeStartup(fail_set=True)
    tray, *_rest = make_tray(qapp, tmp_path, startup=startup)
    tray.start()
    tray._autostart_action.setChecked(True)
    tray._toggle_autostart(True)
    assert tray._autostart_action.isChecked() is False
    assert tray.settings.autostart is False
    assert tray.controller.state is AppState.IDLE  # not a capture error
    tray.dispose()


def test_max_duration_timer_stops_recording_and_saves(qapp, tmp_path):
    tray, factory, notifications, recorder, *_ = make_tray(
        qapp, tmp_path, settings=AppSettings(max_recording_seconds=5.0)
    )
    tray.start()
    tray.hotkey_requested.emit()
    assert wait_until(qapp, lambda: tray.controller.state is AppState.RECORDING)
    assert tray._record_timer.isActive()
    assert tray._record_timer.interval() == 5_000

    tray._on_max_duration()
    assert tray.controller.state is AppState.PROCESSING
    assert not tray._record_timer.isActive()
    assert recorder.stop_calls == 1
    assert wait_until(qapp, lambda: tray.controller.state is AppState.IDLE and tray._active_thread is None)
    assert "Note formatted and saved" in [t for _l, t, _m in notifications]
    tray.dispose()


def test_request_quit_while_recording_aborts_mic_and_ignores_late_hotkeys(qapp, tmp_path):
    tray, factory, notifications, recorder, *_ = make_tray(qapp, tmp_path)
    tray.start()
    hotkey = factory.created[0]
    tray.hotkey_requested.emit()
    assert wait_until(qapp, lambda: tray.controller.state is AppState.RECORDING)

    tray._request_quit()

    assert tray._closing is True
    assert hotkey.stopped
    assert recorder.abort_calls == 1
    assert not recorder.is_recording
    assert tray.controller.state is AppState.IDLE
    assert not tray.tray.isVisible()
    assert notifications[-1][1] != "Note formatted and saved"

    # Late hotkey signals / menu triggers are no-ops during shutdown.
    tray.hotkey_requested.emit()
    tray._on_menu_record()
    qapp.processEvents()
    assert recorder.start_calls == 1
    assert recorder.events.count("abort") == 1
    tray.dispose()


def test_request_quit_while_processing_waits_for_note_before_exiting(qapp, tmp_path):
    import threading

    gate = threading.Event()
    transcriber = FakeTranscriber(gate=gate)
    tray, factory, notifications, recorder, _t, formatter, _cues, _config, notes_dir = make_tray(
        qapp, tmp_path, transcriber=transcriber
    )
    tray.start()
    tray.hotkey_requested.emit()
    assert wait_until(qapp, lambda: tray.controller.state is AppState.RECORDING)
    tray.hotkey_requested.emit()
    assert wait_until(qapp, lambda: tray.controller.state is AppState.PROCESSING)
    thread = tray._active_thread
    assert thread is not None and thread.isRunning()

    tray._request_quit()
    assert tray._closing is True
    assert thread.isRunning()  # exit is deferred until the note is saved
    assert notifications[-1][0] == "info"
    assert notifications[-1][1] == "Finishing current note"
    # Late worker events are ignored once quitting has started.
    notification_count = len(notifications)

    gate.set()
    assert wait_until(qapp, lambda: tray._active_thread is None)
    assert len(list(notes_dir.glob("*.md"))) == 1
    assert len(notifications) == notification_count  # no stale balloon after exit started
    assert not tray.tray.isVisible()
    tray.dispose()


def test_request_quit_when_idle_hides_tray_and_is_idempotent(qapp, tmp_path):
    tray, factory, *_ = make_tray(qapp, tmp_path)
    tray.start()
    assert tray.tray.isVisible()
    tray._request_quit()
    assert not tray.tray.isVisible()
    tray._request_quit()  # no error, no double dispose
    tray.dispose()
    tray.dispose()
    assert factory.created[0].stopped


def test_settings_dialog_returns_edited_values(qapp):
    original = AppSettings()
    dialog = SettingsDialog(
        original,
        input_devices=[(0, "Microphone Array"), (2, "USB Mic")],
        available_models=["gemma3:1b", "gemma4:e2b"],
    )
    dialog.hotkey_edit.setText("Ctrl+Alt+F9")
    dialog.mic_combo.setCurrentIndex(dialog.mic_combo.findData(2))
    dialog.model_combo.setCurrentText("gemma4:e2b")
    dialog.keep_alive_edit.setText("10m")
    dialog.max_spin.setValue(2.5)
    dialog.autostart_check.setChecked(True)

    dialog.accept()

    result = dialog.result_settings()
    assert result.hotkey == "Ctrl+Alt+F9"
    assert result.microphone == 2
    assert result.ollama_model == "gemma4:e2b"
    assert result.ollama_keep_alive == "10m"
    assert result.max_recording_seconds == pytest.approx(150.0)
    assert result.ollama_url == original.ollama_url
    assert result.autostart is True


def test_settings_dialog_keeps_missing_microphone_and_custom_model_selectable(qapp):
    settings = AppSettings(microphone=9, ollama_model="custom:latest")
    dialog = SettingsDialog(settings, input_devices=[(0, "Mic")], available_models=["gemma3:1b"])
    assert dialog.mic_combo.currentData() == 9
    assert dialog.model_combo.currentText() == "custom:latest"
    dialog.autostart_check.setChecked(False)
    dialog.accept()
    result = dialog.result_settings()
    assert result.microphone == 9
    assert result.ollama_model == "custom:latest"


def test_settings_dialog_rejects_invalid_hotkey_and_empty_model(qapp, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda parent, title, text: warnings.append((title, text))
    )
    original = AppSettings()
    dialog = SettingsDialog(original, input_devices=[], available_models=["gemma3:1b"])

    dialog.hotkey_edit.setText("NotAKey")
    dialog.accept()
    assert warnings[-1][0] == "Invalid hotkey"
    assert dialog.result_settings() is original

    dialog.hotkey_edit.setText("Ctrl+Shift+Space")
    dialog.model_combo.setCurrentText("   ")
    dialog.accept()
    assert warnings[-1][0] == "Invalid model"

    dialog.model_combo.setCurrentText("gemma3:1b")
    dialog.keep_alive_edit.setText("   ")
    dialog.accept()
    assert warnings[-1][0] == "Invalid keep-alive"
    assert dialog.result_settings() is original


def test_state_icons_are_distinct(qapp):
    from thoughtcapture.tray import make_state_icon

    icons = {state: make_state_icon(state) for state in AppState}
    assert len(icons) == 4
    for state, icon in icons.items():
        assert not icon.isNull(), state
