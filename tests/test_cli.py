import re

import numpy as np
import pytest

from thoughtcapture import __version__
from thoughtcapture.cli import build_parser, main, run_cli
from thoughtcapture.formatter import FormattingError
from thoughtcapture.recorder import MicrophoneError
from thoughtcapture.transcribe import TranscriptionError

SR = 16000
RAW = "this is what the user said"


def tone(seconds=1.0, amplitude=0.2):
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


class ScriptedInput:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if not self.responses:
            raise EOFError
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeRecorder:
    samplerate = SR

    def __init__(self, audio=None, check_error=None, start_error=None, stop_error=None):
        self.audio = tone() if audio is None else audio
        self.check_error = check_error
        self.start_error = start_error
        self.stop_error = stop_error
        self.started = 0
        self.stopped = 0
        self.aborted = 0
        self.is_recording = False

    def check_available(self):
        if self.check_error is not None:
            raise self.check_error
        return 0

    def start(self):
        if self.start_error is not None:
            raise self.start_error
        self.started += 1
        self.is_recording = True

    def stop(self):
        if self.stop_error is not None:
            raise self.stop_error
        self.stopped += 1
        self.is_recording = False
        return self.audio

    def abort(self):
        self.aborted += 1
        self.is_recording = False


class FakeTranscriber:
    def __init__(self, text=RAW, seconds=2.5, error=None):
        self.text = text
        self.seconds = seconds
        self.error = error
        self.calls = []

    def transcribe(self, audio_path):
        self.calls.append(audio_path)
        if self.error is not None:
            raise self.error
        return self.text, self.seconds


class FakeFormatter:
    model = "test-model"

    def __init__(self, text="## Clean note\n\n- point", error=None):
        self.text = text
        self.error = error
        self.calls = []

    def format(self, transcript):
        self.calls.append(transcript)
        if self.error is not None:
            raise self.error
        return self.text


def invoke(tmp_path, *, recorder=None, transcriber=None, formatter=None, inputs=(), once=True):
    outputs = []
    runner_input = ScriptedInput(inputs)
    code = run_cli(
        recorder=recorder or FakeRecorder(),
        transcriber=transcriber or FakeTranscriber(),
        formatter=formatter or FakeFormatter(),
        notes_dir=tmp_path / "notes",
        input_fn=runner_input,
        output_fn=outputs.append,
        once=once,
    )
    return code, "\n".join(outputs), runner_input


def test_successful_recording_reports_latencies_separately_and_saves_note(tmp_path):
    recorder = FakeRecorder()
    transcriber = FakeTranscriber(seconds=2.5)
    formatter = FakeFormatter()
    code, output, runner_input = invoke(
        tmp_path, recorder=recorder, transcriber=transcriber, formatter=formatter, inputs=["", ""], once=True
    )

    assert code == 0
    assert recorder.started == 1 and recorder.stopped == 1
    assert transcriber.calls and formatter.calls == [RAW]
    assert "Transcription: 2.50 s" in output
    assert re.search(r"Formatting:\s+\d+\.\d+ s \(Ollama test-model\)", output)
    assert "Saved formatted note with the original transcript preserved." in output
    assert "Ollama formatting unavailable" not in output
    notes = list((tmp_path / "notes").glob("*.md"))
    assert f"Note: {notes[0]}" in output
    assert len(notes) == 1
    content = notes[0].read_text(encoding="utf-8")
    assert "## Clean note" in content
    assert f"## Original transcript\n\n{RAW}" in content
    assert "formatted: true" in content
    assert re.search(r"transcription_seconds: 2\.50", content)
    assert re.search(r"formatting_seconds: \d+\.\d\d", content)
    # prompts: start, stop (exactly two inputs consumed; once=True exits afterwards)
    assert len(runner_input.prompts) == 2
    assert "Press Enter to start recording" in runner_input.prompts[0]


def test_loop_prompts_again_after_saving_and_exits_on_eof(tmp_path):
    recorder = FakeRecorder()
    # start, stop, start, stop, then the next start prompt hits EOF.
    code, output, runner_input = invoke(
        tmp_path, recorder=recorder, inputs=["", "", "", ""], once=False
    )
    assert code == 0
    assert output.count("Note: ") == 2
    assert "Goodbye." in output
    assert len(runner_input.prompts) == 5
    assert recorder.started == 2 and recorder.stopped == 2


def test_ollama_failure_falls_back_to_original_transcript(tmp_path):
    formatter = FakeFormatter(error=FormattingError("Ollama is not reachable at http://127.0.0.1:11434."))
    code, output, _ = invoke(tmp_path, formatter=formatter, inputs=["", ""], once=True)

    assert code == 0
    assert "Transcription: 2.50 s" in output
    assert re.search(r"Formatting:\s+failed after \d+\.\d+ s - Ollama is not reachable", output)
    assert "Saved the original transcript instead (Ollama formatting unavailable)." in output
    notes = list((tmp_path / "notes").glob("*.md"))
    assert len(notes) == 1
    content = notes[0].read_text(encoding="utf-8")
    assert "formatted: false" in content
    assert f"# Original transcript\n\n{RAW}" in content
    assert "## Clean note" not in content


def test_empty_recording_saves_nothing(tmp_path):
    recorder = FakeRecorder(audio=np.zeros(0, dtype=np.float32))
    transcriber = FakeTranscriber()
    formatter = FakeFormatter()
    code, output, _ = invoke(
        tmp_path, recorder=recorder, transcriber=transcriber, formatter=formatter, inputs=["", ""], once=True
    )
    assert code == 0
    assert "Recording contained no usable audio (0.00 s) - no note saved." in output
    assert transcriber.calls == [] and formatter.calls == []
    assert not (tmp_path / "notes").exists()


def test_silent_recording_saves_nothing(tmp_path):
    recorder = FakeRecorder(audio=np.zeros(SR, dtype=np.float32))
    code, output, _ = invoke(tmp_path, recorder=recorder, inputs=["", ""], once=True)
    assert code == 0
    assert "Recording contained no usable audio (1.00 s) - no note saved." in output
    assert not (tmp_path / "notes").exists()


def test_missing_microphone_exits_gracefully_before_prompting(tmp_path):
    recorder = FakeRecorder(check_error=MicrophoneError("No microphone (input device) found."))
    code, output, runner_input = invoke(tmp_path, recorder=recorder, inputs=[""], once=False)
    assert code == 1
    assert "Microphone unavailable: No microphone (input device) found." in output
    assert "Connect a microphone and run ThoughtCapture again." in output
    assert runner_input.prompts == []
    assert not (tmp_path / "notes").exists()


def test_microphone_start_failure_exits_gracefully(tmp_path):
    recorder = FakeRecorder(start_error=MicrophoneError("Could not start recording: device busy"))
    code, output, _ = invoke(tmp_path, recorder=recorder, inputs=["", ""], once=False)
    assert code == 1
    assert "Microphone unavailable: Could not start recording: device busy" in output
    assert "Make sure a microphone is connected, then try again." in output
    assert not recorder.is_recording


def test_ctrl_c_at_prompt_exits_cleanly(tmp_path):
    code, output, _ = invoke(tmp_path, inputs=[KeyboardInterrupt()], once=False)
    assert code == 0
    assert "Goodbye." in output


def test_ctrl_c_while_recording_stops_and_saves_nothing(tmp_path):
    recorder = FakeRecorder()
    code, output, _ = invoke(
        tmp_path, recorder=recorder, inputs=["", KeyboardInterrupt()], once=False
    )
    assert code == 0
    assert recorder.started == 1 and recorder.stopped == 1
    assert not recorder.is_recording
    assert "Recording cancelled - nothing was saved." in output
    assert not (tmp_path / "notes").exists()


def test_transcription_failure_with_once_returns_error_without_note(tmp_path):
    transcriber = FakeTranscriber(error=TranscriptionError("Could not load model"))
    code, output, _ = invoke(tmp_path, transcriber=transcriber, inputs=["", ""], once=True)
    assert code == 1
    assert "Transcription failed: Could not load model" in output
    assert "No note was saved. Temporary audio was deleted." in output
    assert not (tmp_path / "notes").exists()


def test_transcription_failure_without_once_returns_to_prompt(tmp_path):
    transcriber = FakeTranscriber(error=TranscriptionError("temporary glitch"))
    code, output, runner_input = invoke(
        tmp_path, transcriber=transcriber, inputs=["", ""], once=False
    )
    assert code == 0
    assert output.count("Transcription failed: temporary glitch") == 1
    assert "Goodbye." in output
    assert len(runner_input.prompts) == 3  # start, stop, then start again -> EOF


def test_no_speech_detected_saves_nothing(tmp_path):
    transcriber = FakeTranscriber(text="   ")
    code, output, _ = invoke(tmp_path, transcriber=transcriber, inputs=["", ""], once=True)
    assert code == 0
    assert "No speech detected - no note saved." in output
    assert not (tmp_path / "notes").exists()


def test_stop_failure_is_reported(tmp_path):
    recorder = FakeRecorder(stop_error=RuntimeError("stream died"))
    code, output, _ = invoke(tmp_path, recorder=recorder, inputs=["", ""], once=False)
    assert code == 1
    assert "Could not stop the recording cleanly: stream died" in output


def test_second_recording_gets_a_unique_filename(tmp_path):
    outputs = []
    code = run_cli(
        recorder=FakeRecorder(),
        transcriber=FakeTranscriber(),
        formatter=FakeFormatter(),
        notes_dir=tmp_path / "notes",
        input_fn=ScriptedInput(["", "", "", "", KeyboardInterrupt()]),
        output_fn=outputs.append,
        once=False,
    )
    assert code == 0
    names = sorted(p.name for p in (tmp_path / "notes").glob("*.md"))
    assert len(names) == 2
    assert names[0] != names[1]
    assert all(name.endswith(".md") for name in names)


def test_version_flag_prints_version_and_exits(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert __version__ == "0.2.0"
    assert f"thoughtcapture {__version__}" in captured.out


def test_parser_defaults_and_options(tmp_path):
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.notes_dir is None
    assert defaults.language is None
    assert defaults.once is False
    custom = parser.parse_args(["--notes-dir", str(tmp_path), "--language", "en", "--once"])
    assert custom.notes_dir == tmp_path
    assert custom.language == "en"
    assert custom.once is True
