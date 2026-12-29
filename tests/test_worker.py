import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer, Qt

from thoughtcapture.app_controller import ProcessingJob
from thoughtcapture.formatter import FormattingError
from thoughtcapture.notes import NoteStore
from thoughtcapture.tray import PipelineThread
from thoughtcapture.transcribe import TranscriptionError

SR = 16000


@pytest.fixture(scope="module")
def qapp():
    app = QCoreApplication.instance() or QCoreApplication([])
    yield app


def tone(seconds=1.0, amplitude=0.2):
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class FakeTranscriber:
    def __init__(self, text="raw words from whisper", error=None):
        self.text = text
        self.error = error
        self.calls = 0

    def transcribe(self, audio_path):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.text, 0.25


class FakeFormatter:
    model = "test-model"

    def __init__(self, text="## Clean note\n\n- point", error=None):
        self.text = text
        self.error = error

    def format(self, transcript):
        if self.error is not None:
            raise self.error
        return self.text


def run_worker(tmp_path, transcriber, formatter):
    job = ProcessingJob(id=1, audio=tone(), samplerate=SR)
    thread = PipelineThread(job, NoteStore(tmp_path / "notes"), transcriber, formatter)
    received = {"status": [], "success": [], "failed": []}
    loop = QEventLoop()
    queued = Qt.ConnectionType.QueuedConnection
    thread.status_changed.connect(lambda msg: received["status"].append(msg), queued)
    thread.succeeded.connect(lambda result: received["success"].append(result), queued)
    thread.failed.connect(lambda msg: received["failed"].append(msg), queued)
    thread.finished.connect(loop.quit, queued)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(loop.quit)
    guard.start(15_000)
    thread.start()
    loop.exec()
    guard.stop()
    assert thread.wait(5_000), "worker thread did not finish in time"
    return received


def test_pipeline_thread_runs_pipeline_and_emits_status_and_success(tmp_path, qapp):
    transcriber = FakeTranscriber()
    received = run_worker(tmp_path, transcriber, FakeFormatter())

    assert received["failed"] == []
    assert len(received["success"]) == 1
    result = received["success"][0]
    assert result.formatted is True
    assert result.transcript == "raw words from whisper"
    assert result.formatting_model == "test-model"
    assert result.path.exists()
    content = result.path.read_text(encoding="utf-8")
    assert "## Clean note" in content
    assert "## Original transcript\n\nraw words from whisper" in content
    assert any(msg.startswith("Original transcript saved to ") for msg in received["status"])
    assert any(msg.startswith("Formatting with Ollama") for msg in received["status"])
    assert transcriber.calls == 1


def test_pipeline_thread_reports_transcription_failure_as_failed_signal(tmp_path, qapp):
    transcriber = FakeTranscriber(error=TranscriptionError("model missing"))
    received = run_worker(tmp_path, transcriber, FakeFormatter())

    assert received["success"] == []
    assert received["failed"] == ["Transcription failed: model missing"]
    assert not (tmp_path / "notes").exists()


def test_pipeline_thread_reports_unexpected_worker_exception_without_crashing(tmp_path, qapp):
    transcriber = FakeTranscriber(error=ValueError("unexpected bug"))
    received = run_worker(tmp_path, transcriber, FakeFormatter())

    assert received["success"] == []
    assert received["failed"] == ["Unexpected processing error: unexpected bug"]
    assert not (tmp_path / "notes").exists()


def test_pipeline_thread_keeps_raw_note_when_ollama_fails(tmp_path, qapp):
    formatter = FakeFormatter(error=FormattingError("Ollama is not reachable."))
    received = run_worker(tmp_path, FakeTranscriber(), formatter)

    assert received["failed"] == []
    assert len(received["success"]) == 1
    result = received["success"][0]
    assert result.formatted is False
    assert result.format_error == "Ollama is not reachable."
    content = result.path.read_text(encoding="utf-8")
    assert "formatted: false" in content
    assert "# Original transcript\n\nraw words from whisper" in content


def test_pipeline_thread_handles_empty_transcript_without_note(tmp_path, qapp):
    received = run_worker(tmp_path, FakeTranscriber(text="   "), FakeFormatter())
    assert received["failed"] == []
    assert received["success"] == [None]
    assert not (tmp_path / "notes").exists()
