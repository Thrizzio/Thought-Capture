"""PySide6 system tray application for ThoughtCapture v0.2.

This module is intentionally a thin shell around the tested, Qt-free pieces:

* ``VoiceCaptureController`` owns the state machine and capture rules.
* ``PipelineThread`` runs the existing v0.1 pipeline in a QThread and talks to
  the GUI thread only through Qt signals (queued connections).
* ``pynput`` hotkey callbacks run on the listener thread and are marshalled to
  the GUI thread through the ``hotkey_requested`` signal.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from . import __version__, config
from .app_controller import AppState, ProcessingJob, VoiceCaptureController
from .audio import cleanup_orphaned_audio
from .cues import AudioCues
from .formatter import OllamaFormatter, fetch_ollama_models
from .hotkey import GlobalHotkey, HotkeyError, to_pynput_hotkey
from .notes import NoteStore
from .pipeline import process_recording
from .recorder import SoundDeviceRecorder, list_input_devices
from .settings import AppSettings
from .single_instance import SingleInstanceLock
from .startup import StartupManager
from .transcribe import FasterWhisperTranscriber, TranscriptionError

STATE_STYLE: dict[AppState, tuple[str, str, str]] = {
    # state: (icon colour, icon letter, label)
    AppState.IDLE: ("#2563eb", "T", "Idle"),
    AppState.RECORDING: ("#dc2626", "R", "Recording"),
    AppState.PROCESSING: ("#d97706", "P", "Processing"),
    AppState.ERROR: ("#7f1d1d", "!", "Error"),
}


def make_state_icon(state: AppState) -> QIcon:
    """Draw a small coloured circle with a state letter as the tray icon."""
    colour, letter, _label = STATE_STYLE[state]
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colour))
        painter.drawEllipse(4, 4, 56, 56)
        painter.setPen(QColor("#ffffff"))
        painter.setFont(QFont("Segoe UI", 28, QFont.Weight.Bold))
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, letter)
    finally:
        painter.end()
    return QIcon(pixmap)


class PipelineThread(QThread):
    """Runs one existing pipeline job off the GUI thread; emits only signals."""

    status_changed = Signal(str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        job: ProcessingJob,
        store: NoteStore,
        transcriber: Any,
        formatter: Any,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.job = job
        self.store = store
        self.transcriber = transcriber
        self.formatter = formatter

    def run(self) -> None:  # executed in the worker thread
        try:
            result = process_recording(
                self.job.audio,
                self.job.samplerate,
                self.store,
                self.transcriber,
                self.formatter,
                on_status=self.status_changed.emit,
            )
        except TranscriptionError as exc:
            self.failed.emit(f"Transcription failed: {exc}")
        except OSError as exc:
            self.failed.emit(f"Could not save the note: {exc}")
        except Exception as exc:  # noqa: BLE001 - worker must never crash silently
            self.failed.emit(f"Unexpected processing error: {exc}")
        else:
            self.succeeded.emit(result)


class SettingsDialog(QDialog):
    """Small modal dialog for hotkey, microphone, model, limit and autostart."""

    def __init__(
        self,
        settings: AppSettings,
        input_devices: list[tuple[int, str]],
        available_models: list[str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._original = settings
        self._result = settings
        self.setWindowTitle("ThoughtCapture settings")
        self.setMinimumWidth(440)

        self.hotkey_edit = QLineEdit(settings.hotkey)
        self.hotkey_edit.setPlaceholderText("Ctrl+Shift+Space")

        self.mic_combo = QComboBox()
        self.mic_combo.addItem("System default microphone", None)
        found_device = settings.microphone is None
        for index, name in input_devices:
            self.mic_combo.addItem(f"{index}: {name}", index)
            if index == settings.microphone:
                found_device = True
        if not found_device:
            self.mic_combo.addItem(
                f"{settings.microphone}: (currently unavailable)", settings.microphone
            )
        if settings.microphone is not None:
            position = self.mic_combo.findData(settings.microphone)
            if position >= 0:
                self.mic_combo.setCurrentIndex(position)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        models = list(available_models)
        if settings.ollama_model not in models:
            models.insert(0, settings.ollama_model)
        self.model_combo.addItems(models)
        self.model_combo.setCurrentText(settings.ollama_model)

        self.keep_alive_edit = QLineEdit(str(settings.ollama_keep_alive))
        self.keep_alive_edit.setPlaceholderText("5m (0 unloads immediately, -1 keeps loaded)")

        self.max_spin = QDoubleSpinBox()
        self.max_spin.setRange(
            config.MIN_MAX_RECORDING_SECONDS / 60.0,
            config.MAX_MAX_RECORDING_SECONDS / 60.0,
        )
        self.max_spin.setDecimals(1)
        self.max_spin.setSingleStep(0.5)
        self.max_spin.setSuffix(" min")
        self.max_spin.setValue(settings.max_recording_seconds / 60.0)

        self.autostart_check = QCheckBox("Start ThoughtCapture when I sign in to Windows")
        self.autostart_check.setChecked(bool(settings.autostart))

        form = QFormLayout()
        form.addRow("Global hotkey:", self.hotkey_edit)
        form.addRow("Microphone:", self.mic_combo)
        form.addRow("Ollama model:", self.model_combo)
        form.addRow("Ollama keep-alive:", self.keep_alive_edit)
        form.addRow("Maximum recording:", self.max_spin)
        form.addRow("", self.autostart_check)

        hint = QLabel(
            "Hotkey examples: Ctrl+Shift+Space, Ctrl+Alt+F9. "
            "The model list comes from your local Ollama server; you can type any installed model."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: palette(mid);")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(buttons)

    def accept(self) -> None:
        hotkey = self.hotkey_edit.text().strip()
        try:
            to_pynput_hotkey(hotkey)
        except HotkeyError as exc:
            QMessageBox.warning(self, "Invalid hotkey", str(exc))
            return
        model = self.model_combo.currentText().strip()
        if not model:
            QMessageBox.warning(self, "Invalid model", "Enter an Ollama model name.")
            return
        keep_alive = self.keep_alive_edit.text().strip()
        if not keep_alive:
            QMessageBox.warning(self, "Invalid keep-alive", "Enter a keep-alive value such as 5m.")
            return
        self._result = AppSettings(
            hotkey=hotkey,
            microphone=self.mic_combo.currentData(),
            max_recording_seconds=float(self.max_spin.value()) * 60.0,
            ollama_url=self._original.ollama_url,
            ollama_model=model,
            ollama_keep_alive=keep_alive,
            autostart=self.autostart_check.isChecked(),
        )
        super().accept()

    def result_settings(self) -> AppSettings:
        return self._result


class TrayApplication(QObject):
    # Emitted from the pynput listener thread; delivered to the GUI thread.
    hotkey_requested = Signal()

    def __init__(
        self,
        app: QApplication,
        *,
        settings: AppSettings,
        settings_path: str | os.PathLike[str] | None = None,
        notes_dir: str | os.PathLike[str] | None = None,
        startup_manager: StartupManager | None = None,
        hotkey_factory: Any = None,
        recorder: Any = None,
        transcriber: Any = None,
        formatter: Any = None,
        cues: Any = None,
    ) -> None:
        super().__init__()
        self.app = app
        self.settings = settings
        self._settings_path = Path(settings_path) if settings_path is not None else config.config_file()
        self.store = NoteStore(notes_dir)
        self.startup = startup_manager or StartupManager()

        # Registry is the source of truth for the checkbox/menu state.
        try:
            self.settings.autostart = self.startup.is_enabled()
        except Exception:
            pass

        self._hotkey_factory = hotkey_factory or (lambda hotkey, callback: GlobalHotkey(hotkey, callback))
        self._hotkey: GlobalHotkey | None = None
        self._hotkey_failed = False
        self._closing = False
        self._active_thread: PipelineThread | None = None
        self._active_job_id: int | None = None

        self.recorder = recorder or SoundDeviceRecorder(device=settings.microphone)
        # One transcriber for the lifetime of the tray app: the Whisper model is
        # loaded on first use and stays resident for later recordings.
        self.transcriber = transcriber or FasterWhisperTranscriber()
        self.formatter = formatter or self._make_formatter(settings)
        self.cues = cues or AudioCues()

        self._record_timer = QTimer(self)
        self._record_timer.setSingleShot(True)
        self._record_timer.timeout.connect(self._on_max_duration)

        self._build_tray_menu()

        self.controller = VoiceCaptureController(
            recorder=self.recorder,
            transcriber=self.transcriber,
            formatter=self.formatter,
            store=self.store,
            cues=self.cues,
            submit=self._submit_job,
            notify=self._notify,
            on_state_change=self._on_state_changed,
        )

        # Hotkey callbacks arrive on the pynput thread -> always queue to GUI.
        self.hotkey_requested.connect(
            self._on_hotkey, Qt.ConnectionType.QueuedConnection
        )
        self._refresh_ui()

    # ------------------------------------------------------------ construction
    @staticmethod
    def _make_formatter(settings: AppSettings) -> OllamaFormatter:
        return OllamaFormatter(
            model=settings.ollama_model,
            base_url=settings.ollama_url,
            keep_alive=settings.ollama_keep_alive,
        )

    def _build_tray_menu(self) -> None:
        self._status_action = QAction("Status: Idle", self)
        self._status_action.setEnabled(False)
        self._record_action = QAction("Start recording", self)
        self._record_action.triggered.connect(self._on_menu_record)
        self._clear_error_action = QAction("Clear error", self)
        self._clear_error_action.triggered.connect(self._on_clear_error)
        self._open_notes_action = QAction("Open notes folder", self)
        self._open_notes_action.triggered.connect(self._open_notes)
        self._settings_action = QAction("Settings...", self)
        self._settings_action.triggered.connect(self._open_settings)
        self._autostart_action = QAction("Start with Windows", self)
        self._autostart_action.setCheckable(True)
        self._autostart_action.setChecked(bool(self.settings.autostart))
        self._autostart_action.triggered.connect(self._toggle_autostart)
        self._exit_action = QAction("Exit ThoughtCapture", self)
        self._exit_action.triggered.connect(self._request_quit)

        menu = QMenu()
        menu.addAction(self._status_action)
        menu.addSeparator()
        menu.addAction(self._record_action)
        menu.addAction(self._clear_error_action)
        menu.addSeparator()
        menu.addAction(self._open_notes_action)
        menu.addAction(self._settings_action)
        menu.addAction(self._autostart_action)
        menu.addSeparator()
        menu.addAction(self._exit_action)
        self._menu = menu

        self.tray = QSystemTrayIcon(make_state_icon(AppState.IDLE), self)
        self.tray.setContextMenu(menu)
        self.tray.setToolTip("ThoughtCapture - Idle")

    # --------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Show the tray icon, register the hotkey and announce readiness."""
        self.tray.show()
        self._refresh_ui()
        registered = self._activate_hotkey(self.settings.hotkey)
        if registered:
            self._notify(
                "info",
                "ThoughtCapture is running",
                f"Press {self.settings.hotkey} to start or stop recording. "
                "Right-click the tray icon for settings and Exit.",
            )

    def _make_hotkey(self, hotkey: str) -> GlobalHotkey:
        return self._hotkey_factory(hotkey, self.hotkey_requested.emit)

    def _try_register(self, hotkey: str) -> tuple[GlobalHotkey | None, str | None]:
        try:
            hotkey_obj = self._make_hotkey(hotkey)
            hotkey_obj.start()
            return hotkey_obj, None
        except HotkeyError as exc:
            return None, str(exc)
        except Exception as exc:  # noqa: BLE001 - third-party listener backends
            return None, f"Could not register global hotkey '{hotkey}': {exc}"

    def _activate_hotkey(self, hotkey: str) -> bool:
        hotkey_obj, error = self._try_register(hotkey)
        if error is not None:
            self._hotkey = None
            self._hotkey_failed = True
            self.controller.report_error(
                f"Hotkey unavailable: {error}\n"
                "Use the tray menu to record, or choose another hotkey in Settings.",
                notify_user=False,
            )
            self._notify(
                "error",
                "Hotkey unavailable",
                f"{error}\nUse the tray menu to record, or choose another hotkey in Settings.",
            )
            self._refresh_ui()
            return False
        self._hotkey = hotkey_obj
        self._hotkey_failed = False
        if (
            self.controller.state is AppState.ERROR
            and (self.controller.error_message or "").startswith("Hotkey unavailable")
        ):
            self.controller.clear_error()
        self._refresh_ui()
        return True

    def dispose(self) -> None:
        """Idempotent cleanup called when the Qt event loop is ending."""
        self._closing = True
        self._record_timer.stop()
        if self._hotkey is not None:
            self._hotkey.stop()
            self._hotkey = None
        self.controller.shutdown()
        self.tray.hide()
        thread = self._active_thread
        if thread is not None and thread.isRunning():
            # Normally the Exit path waits asynchronously; this covers OS-forced
            # quits so the QThread is not destroyed while still running.
            thread.wait(30_000)

    # ---------------------------------------------------------- state and tray
    def _on_state_changed(self, state: AppState, detail: str) -> None:
        if state is AppState.RECORDING:
            self._record_timer.start(int(self.settings.max_recording_seconds * 1000))
        else:
            self._record_timer.stop()
        self._refresh_ui()

    def _refresh_ui(self) -> None:
        state = self.controller.state if hasattr(self, "controller") else AppState.IDLE
        detail = self.controller.detail if hasattr(self, "controller") else "Idle"
        _colour, _letter, label = STATE_STYLE[state]
        hotkey = self.settings.hotkey
        self.tray.setIcon(make_state_icon(state))
        self.tray.setToolTip(f"ThoughtCapture - {label}\n{detail}\nHotkey: {hotkey}")
        self._status_action.setText(f"Status: {label} - {detail}")
        self._clear_error_action.setVisible(state is AppState.ERROR)
        editable = state in (AppState.IDLE, AppState.ERROR) and not self._closing
        self._settings_action.setEnabled(editable)
        self._autostart_action.setEnabled(editable)
        self._record_action.setEnabled(not self._closing and state is not AppState.PROCESSING)
        if state is AppState.RECORDING:
            self._record_action.setText("Stop recording")
        elif state is AppState.PROCESSING:
            self._record_action.setText("Processing...")
        elif state is AppState.ERROR:
            self._record_action.setText(f"Retry recording ({hotkey})")
        else:
            self._record_action.setText(f"Start recording ({hotkey})")

    def _notify(self, level: str, title: str, message: str) -> None:
        icons = {
            "info": QSystemTrayIcon.MessageIcon.Information,
            "warning": QSystemTrayIcon.MessageIcon.Warning,
            "error": QSystemTrayIcon.MessageIcon.Critical,
        }
        self.tray.showMessage(
            title, message, icons.get(level, icons["info"]), 6000
        )

    # ---------------------------------------------------------------- actions
    @Slot()
    def _on_hotkey(self) -> None:
        if self._closing:
            return
        self.controller.handle_hotkey()

    def _on_menu_record(self, _checked: bool = False) -> None:
        if self._closing:
            return
        self.controller.handle_hotkey()

    def _on_clear_error(self, _checked: bool = False) -> None:
        if self._closing:
            return
        self.controller.clear_error()

    def _on_max_duration(self) -> None:
        if self._closing:
            return
        self.controller.on_max_duration()

    def _open_notes(self, _checked: bool = False) -> None:
        try:
            self.store.ensure_dir()
            os.startfile(str(self.store.notes_dir))  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - Explorer/shell failures
            self._notify(
                "error",
                "Could not open notes folder",
                f"{exc}\n{self.store.notes_dir}",
            )

    def _toggle_autostart(self, checked: bool) -> None:
        if self._closing:
            return
        enabled = bool(checked)
        try:
            self.startup.set_enabled(enabled)
            self.settings.save(self._settings_path)
        except Exception as exc:  # noqa: BLE001 - registry or disk failure
            try:
                self.startup.set_enabled(not enabled)
            except Exception:
                pass
            self._autostart_action.setChecked(not enabled)
            self._notify(
                "error", "Start with Windows failed", f"{exc}\nThe setting was not changed."
            )
            return
        self.settings.autostart = enabled
        self._notify(
            "info",
            "Start with Windows",
            "ThoughtCapture will start when you sign in."
            if enabled
            else "ThoughtCapture will no longer start automatically.",
        )

    def _open_settings(self, _checked: bool = False) -> None:
        if self._closing or self.controller.state not in (AppState.IDLE, AppState.ERROR):
            return
        devices = list_input_devices()
        models = fetch_ollama_models(self.settings.ollama_url)
        dialog = SettingsDialog(self.settings, devices, models)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.apply_settings(dialog.result_settings())

    def apply_settings(self, new_settings: AppSettings) -> bool:
        """Validate, register the new hotkey, persist and apply settings atomically."""
        if self._closing:
            return False
        old = self.settings
        try:
            to_pynput_hotkey(new_settings.hotkey)
        except HotkeyError as exc:
            self._notify("error", "Invalid hotkey", str(exc))
            return False

        hotkey_changed = new_settings.hotkey != old.hotkey or self._hotkey is None
        if hotkey_changed:
            if self._hotkey is not None:
                self._hotkey.stop()
                self._hotkey = None
            new_hotkey, error = self._try_register(new_settings.hotkey)
            if error is not None:
                rollback, _rollback_error = self._try_register(old.hotkey)
                self._hotkey = rollback
                if rollback is None:
                    self._hotkey_failed = True
                    self.controller.report_error(
                        f"Hotkey unavailable: {error}\n"
                        f"Use the tray menu to record, or choose another hotkey in Settings.",
                        notify_user=False,
                    )
                self._notify(
                    "error",
                    "Hotkey unavailable",
                    f"{error}\nKept the previous hotkey ({old.hotkey}).",
                )
                self._refresh_ui()
                return False
            self._hotkey = new_hotkey
            self._hotkey_failed = False

        autostart_changed = new_settings.autostart != old.autostart
        if autostart_changed:
            try:
                self.startup.set_enabled(new_settings.autostart)
            except Exception as exc:  # noqa: BLE001 - registry failure
                new_settings.autostart = old.autostart
                autostart_changed = False
                self._notify(
                    "warning",
                    "Start with Windows not changed",
                    f"{exc}\nOther settings will still be applied.",
                )

        def rollback_hotkey() -> None:
            if not hotkey_changed:
                return
            if self._hotkey is not None:
                self._hotkey.stop()
                self._hotkey = None
            restored, error = self._try_register(old.hotkey)
            self._hotkey = restored
            if restored is None:
                self._hotkey_failed = True
                self.controller.report_error(
                    f"Hotkey unavailable: {error or 'previous hotkey could not be restored'}",
                    notify_user=False,
                )

        try:
            new_settings.save(self._settings_path)
        except OSError as exc:
            if autostart_changed:
                try:
                    self.startup.set_enabled(old.autostart)
                except Exception:
                    pass
            rollback_hotkey()
            self._notify("error", "Could not save settings", str(exc))
            self._refresh_ui()
            return False

        self.settings = new_settings
        self.recorder.device = new_settings.microphone
        self.formatter = self._make_formatter(new_settings)
        self._autostart_action.setChecked(bool(new_settings.autostart))
        if (
            not self._hotkey_failed
            and self.controller.state is AppState.ERROR
            and (self.controller.error_message or "").startswith("Hotkey unavailable")
        ):
            self.controller.clear_error()
        self._refresh_ui()
        self._notify(
            "info",
            "Settings saved",
            f"Hotkey: {new_settings.hotkey}\n"
            f"Ollama: {new_settings.ollama_model} (keep_alive {new_settings.ollama_keep_alive})\n"
            f"Max recording: {new_settings.max_recording_seconds / 60.0:g} min",
        )
        return True

    # ---------------------------------------------------------- worker thread
    def _submit_job(self, job: ProcessingJob) -> None:
        if self._active_thread is not None:
            raise RuntimeError("A note is already being processed.")
        thread = PipelineThread(job, self.store, self.transcriber, self.formatter)
        # Worker emits from its own thread; queued connections deliver these
        # slots on the GUI thread only.
        queued = Qt.ConnectionType.QueuedConnection
        thread.status_changed.connect(self._on_worker_status, queued)
        thread.succeeded.connect(self._on_worker_success, queued)
        thread.failed.connect(self._on_worker_failed, queued)
        thread.finished.connect(self._on_thread_finished, queued)
        self._active_thread = thread
        self._active_job_id = job.id
        thread.start()

    @Slot(str)
    def _on_worker_status(self, message: str) -> None:
        if self._closing or self._active_job_id is None:
            return
        self.controller.on_worker_status(self._active_job_id, message)

    @Slot(object)
    def _on_worker_success(self, result: object) -> None:
        if self._closing:
            return
        job_id, self._active_job_id = self._active_job_id, None
        if job_id is not None:
            self.controller.on_worker_success(job_id, result)

    @Slot(str)
    def _on_worker_failed(self, message: str) -> None:
        if self._closing:
            return
        job_id, self._active_job_id = self._active_job_id, None
        if job_id is not None:
            self.controller.on_worker_failure(job_id, message)

    @Slot()
    def _on_thread_finished(self) -> None:
        thread = self.sender()
        if thread is not self._active_thread:
            return
        self._active_thread = None
        if not self._closing:
            self._active_job_id = None
        else:
            self._record_timer.stop()
            self.tray.hide()
            self.app.quit()
        thread.deleteLater()

    # -------------------------------------------------------------------- exit
    def _request_quit(self, _checked: bool = False) -> None:
        if self._closing:
            return
        self._closing = True
        self._record_timer.stop()
        if self._hotkey is not None:
            self._hotkey.stop()
            self._hotkey = None
        # Releases the microphone without saving and makes late worker signals
        # no-ops. A running pipeline job is allowed to finish and save its note.
        self.controller.shutdown()
        thread = self._active_thread
        if thread is not None and thread.isRunning():
            self._notify(
                "info",
                "Finishing current note",
                "ThoughtCapture will exit after the note being processed is saved.",
            )
            return
        self.tray.hide()
        self.app.quit()


def _show_error(message: str) -> None:
    """Show a blocking error without needing the tray (for single-instance etc.)."""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, "ThoughtCapture", 0x30)
            return
        except Exception:
            pass
    print(f"ThoughtCapture: {message}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="thoughtcapture.tray",
        description="ThoughtCapture v0.2 - background voice capture with a system tray icon.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--notes-dir",
        type=Path,
        default=None,
        help="Where to save Markdown notes (default: %%LOCALAPPDATA%%\\ThoughtCapture\\notes).",
    )
    args = parser.parse_args(argv)

    lock = SingleInstanceLock()
    try:
        if not lock.acquire():
            _show_error(
                "ThoughtCapture is already running.\n"
                "Look for the ThoughtCapture icon in the system tray."
            )
            return 1
    except OSError as exc:
        _show_error(f"Could not start ThoughtCapture: {exc}")
        return 1

    try:
        try:
            cleanup_orphaned_audio()
        except Exception:
            pass

        app = QApplication.instance() or QApplication(sys.argv[:1])
        app.setApplicationName("ThoughtCapture")
        app.setQuitOnLastWindowClosed(False)
        if not QSystemTrayIcon.isSystemTrayAvailable():
            _show_error("No Windows system tray is available in this session.")
            return 1

        settings = AppSettings.load()
        tray_app = TrayApplication(
            app,
            settings=settings,
            notes_dir=args.notes_dir,
            startup_manager=StartupManager(),
        )
        app.aboutToQuit.connect(tray_app.dispose)
        tray_app.start()
        try:
            return app.exec()
        finally:
            tray_app.dispose()
    finally:
        lock.release()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
