import io
import wave

from thoughtcapture.cues import START_TONES, STOP_TONES, AudioCues, _tone_wav


def test_start_and_stop_cues_are_distinct_valid_wavs():
    cues = AudioCues(player=lambda data: None)
    assert cues.start_wav != cues.stop_wav
    for data, tones in ((cues.start_wav, START_TONES), (cues.stop_wav, STOP_TONES)):
        with wave.open(io.BytesIO(data), "rb") as wav:
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getframerate() == 44_100
            expected_seconds = sum(duration for _freq, duration in tones)
            assert wav.getnframes() == int(round(expected_seconds * 44_100))
            assert wav.getnframes() > 0
            frames = wav.readframes(wav.getnframes())
        assert len(frames) > 0


def test_cue_start_and_stop_shapes_are_different():
    # Start rises (lower then higher); stop falls (higher then lower).
    assert START_TONES[0][0] < START_TONES[1][0]
    assert STOP_TONES[0][0] > STOP_TONES[1][0]
    assert _tone_wav(START_TONES) != _tone_wav(STOP_TONES)


def test_audio_cues_play_distinct_sounds_through_injected_player():
    played = []
    cues = AudioCues(player=played.append)
    cues.play_start()
    cues.play_stop()
    assert played == [cues.start_wav, cues.stop_wav]
    assert played[0] != played[1]


def test_audio_cues_swallow_player_errors():
    calls = []

    def broken_player(data):
        calls.append(data)
        raise RuntimeError("no sound device")

    cues = AudioCues(player=broken_player)
    cues.play_start()  # must not raise
    cues.play_stop()
    assert len(calls) == 2
