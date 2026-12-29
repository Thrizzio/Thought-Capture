from types import SimpleNamespace

import numpy as np
import pytest

from thoughtcapture.recorder import (
    MicrophoneError,
    SoundDeviceRecorder,
    find_input_device,
    list_input_devices,
)


class FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True

    def feed(self, samples):
        data = np.asarray(samples, dtype=np.float32).reshape(-1, 1)
        self.kwargs["callback"](data, len(data), None, None)


class FakeSD:
    def __init__(self, devices, default_in=-1, query_error=None, stream_error=None):
        self.devices = devices
        self.default = SimpleNamespace(device=(default_in, -1))
        self.query_error = query_error
        self.stream_error = stream_error
        self.streams = []

    def query_devices(self, device=None):
        if self.query_error is not None:
            raise self.query_error
        if device is None:
            return self.devices
        return self.devices[device]

    def InputStream(self, **kwargs):
        if self.stream_error is not None:
            raise self.stream_error
        stream = FakeStream(**kwargs)
        self.streams.append(stream)
        return stream


def dev(name, inputs):
    return {"name": name, "max_input_channels": inputs}


def test_find_input_device_prefers_default_input():
    sd = FakeSD([dev("speakers", 0), dev("mic a", 1), dev("mic b", 2)], default_in=2)
    assert find_input_device(sd) == 2


def test_find_input_device_skips_output_default():
    sd = FakeSD([dev("speakers", 0), dev("mic a", 1)], default_in=0)
    assert find_input_device(sd) == 1


def test_find_input_device_handles_unset_default():
    sd = FakeSD([dev("speakers", 0), dev("mic a", 1)], default_in=-1)
    assert find_input_device(sd) == 1


def test_find_input_device_raises_when_no_microphone_exists():
    sd = FakeSD([dev("speakers", 0), dev("hdmi out", 0)], default_in=0)
    with pytest.raises(MicrophoneError, match="No microphone"):
        find_input_device(sd)


def test_find_input_device_raises_when_no_devices_at_all():
    sd = FakeSD([], default_in=-1)
    with pytest.raises(MicrophoneError, match="No audio devices found"):
        find_input_device(sd)


def test_find_input_device_wraps_query_errors():
    sd = FakeSD([], query_error=RuntimeError("PortAudio not initialised"))
    with pytest.raises(MicrophoneError, match="Could not query audio devices"):
        find_input_device(sd)


def test_recorder_captures_mono_float32_audio():
    sd = FakeSD([dev("mic", 1)], default_in=0)
    recorder = SoundDeviceRecorder(samplerate=16000, channels=1, sd_module=sd)
    recorder.check_available()

    recorder.start()
    assert recorder.is_recording
    stream = sd.streams[0]
    assert stream.kwargs["samplerate"] == 16000
    assert stream.kwargs["channels"] == 1
    assert stream.kwargs["dtype"] == "float32"
    assert stream.kwargs["device"] == 0
    assert stream.started

    stream.feed([0.1, 0.2])
    stream.feed([0.3, -0.4, 0.5])
    audio = recorder.stop()

    assert stream.stopped and stream.closed
    assert not recorder.is_recording
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    np.testing.assert_allclose(audio, [0.1, 0.2, 0.3, -0.4, 0.5], atol=1e-7)


def test_recorder_returns_empty_array_when_nothing_was_captured():
    sd = FakeSD([dev("mic", 1)], default_in=0)
    recorder = SoundDeviceRecorder(sd_module=sd)
    recorder.start()
    audio = recorder.stop()
    assert audio.dtype == np.float32
    assert audio.size == 0


def test_recorder_start_failure_raises_microphone_error():
    sd = FakeSD([dev("mic", 1)], default_in=0, stream_error=RuntimeError("device busy"))
    recorder = SoundDeviceRecorder(sd_module=sd)
    with pytest.raises(MicrophoneError, match="Could not start recording: device busy"):
        recorder.start()
    assert not recorder.is_recording
    assert recorder._frames == []


def test_recorder_rejects_start_without_microphone():
    sd = FakeSD([dev("speakers", 0)], default_in=0)
    recorder = SoundDeviceRecorder(sd_module=sd)
    with pytest.raises(MicrophoneError, match="No microphone"):
        recorder.start()
    assert not recorder.is_recording


def test_recorder_validates_explicit_device():
    devices = [dev("speakers", 0), dev("mic", 1)]
    sd = FakeSD(devices, default_in=0)

    good = SoundDeviceRecorder(device=1, sd_module=sd)
    assert good.check_available() == 1

    not_a_mic = SoundDeviceRecorder(device=0, sd_module=sd)
    with pytest.raises(MicrophoneError, match="not a microphone"):
        not_a_mic.check_available()

    missing = SoundDeviceRecorder(device=9, sd_module=sd)
    with pytest.raises(MicrophoneError, match="not available"):
        missing.check_available()


def test_recorder_double_start_and_stop_without_start_are_errors():
    sd = FakeSD([dev("mic", 1)], default_in=0)
    recorder = SoundDeviceRecorder(sd_module=sd)
    with pytest.raises(RuntimeError):
        recorder.stop()
    recorder.start()
    with pytest.raises(RuntimeError):
        recorder.start()


def test_list_input_devices_returns_only_inputs():
    sd = FakeSD(
        [dev("speakers", 0), dev("  mic\r\n  a  ", 1), dev("mic b", 2)],
        default_in=1,
    )
    assert list_input_devices(sd) == [(1, "mic a"), (2, "mic b")]


def test_list_input_devices_is_empty_when_query_fails():
    sd = FakeSD([], query_error=RuntimeError("no PortAudio"))
    assert list_input_devices(sd) == []


def test_recorder_abort_discards_active_recording():
    sd = FakeSD([dev("mic", 1)], default_in=0)
    recorder = SoundDeviceRecorder(sd_module=sd)
    recorder.start()
    sd.streams[0].feed([0.5, 0.5])
    recorder.abort()
    assert not recorder.is_recording
    assert sd.streams[0].stopped and sd.streams[0].closed
    recorder.abort()  # idempotent when not recording
