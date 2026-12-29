import json
from pathlib import Path

import pytest

from thoughtcapture import config
from thoughtcapture.settings import AppSettings


def test_defaults_are_safe_for_a_new_install():
    settings = AppSettings()
    assert settings.hotkey == "Ctrl+Shift+Space"
    assert settings.microphone is None
    assert settings.max_recording_seconds == 300.0
    assert settings.ollama_model == config.ollama_model()
    assert settings.ollama_keep_alive == config.ollama_keep_alive()
    assert settings.ollama_url == config.ollama_url()
    assert settings.autostart is False


def test_load_missing_file_returns_defaults(tmp_path):
    settings = AppSettings.load(tmp_path / "does-not-exist.json")
    assert settings == AppSettings()


@pytest.mark.parametrize("raw", ["{not json", "", "[]", '"text"', "null", "42"])
def test_load_invalid_json_or_non_object_returns_defaults(tmp_path, raw):
    path = tmp_path / "config.json"
    path.write_text(raw, encoding="utf-8")
    assert AppSettings.load(path) == AppSettings()


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "nested" / "config.json"
    settings = AppSettings(
        hotkey="Ctrl+Alt+F9",
        microphone=7,
        max_recording_seconds=120.0,
        ollama_url="http://127.0.0.1:11500",
        ollama_model="gemma4:e2b",
        ollama_keep_alive="10m",
        autostart=True,
    )
    saved = settings.save(path)
    assert saved == path
    assert AppSettings.load(path) == settings
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "hotkey": "Ctrl+Alt+F9",
        "microphone": 7,
        "max_recording_seconds": 120.0,
        "ollama_url": "http://127.0.0.1:11500",
        "ollama_model": "gemma4:e2b",
        "ollama_keep_alive": "10m",
        "autostart": True,
    }
    assert sorted(p.name for p in path.parent.iterdir()) == ["config.json"]


def test_save_uses_localappdata_when_no_path_given(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    AppSettings(ollama_model="gemma4:e2b").save()
    expected = tmp_path / "ThoughtCapture" / "config.json"
    assert expected.exists()
    assert AppSettings.load().ollama_model == "gemma4:e2b"


@pytest.mark.parametrize(
    "raw,expected_seconds",
    [
        ({"max_recording_seconds": 1}, config.MIN_MAX_RECORDING_SECONDS),
        ({"max_recording_seconds": -50}, config.MIN_MAX_RECORDING_SECONDS),
        ({"max_recording_seconds": 0}, config.MIN_MAX_RECORDING_SECONDS),
        ({"max_recording_seconds": 99999}, config.MAX_MAX_RECORDING_SECONDS),
        ({"max_recording_seconds": "abc"}, config.DEFAULT_MAX_RECORDING_SECONDS),
        ({"max_recording_seconds": None}, config.DEFAULT_MAX_RECORDING_SECONDS),
        # bool is an int in Python (1.0 s), which is then clamped to the minimum.
        ({"max_recording_seconds": True}, config.MIN_MAX_RECORDING_SECONDS),
    ],
)
def test_max_recording_seconds_is_sanitised_and_clamped(tmp_path, raw, expected_seconds):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert AppSettings.load(path).max_recording_seconds == expected_seconds


def test_field_level_sanitisation(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "hotkey": "   ",
                "microphone": "not-a-device",
                "ollama_url": "  ",
                "ollama_model": "",
                "ollama_keep_alive": "  ",
                "autostart": "yes",
            }
        ),
        encoding="utf-8",
    )
    loaded = AppSettings.load(path)
    assert loaded.hotkey == config.DEFAULT_HOTKEY
    assert loaded.microphone is None
    assert loaded.ollama_url == config.ollama_url()
    assert loaded.ollama_model == config.ollama_model()
    assert loaded.ollama_keep_alive == config.ollama_keep_alive()
    assert loaded.autostart is False


def test_microphone_accepts_numeric_strings_and_rejects_booleans(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"microphone": "3"}), encoding="utf-8")
    assert AppSettings.load(path).microphone == 3
    path.write_text(json.dumps({"microphone": True}), encoding="utf-8")
    assert AppSettings.load(path).microphone is None
    path.write_text(json.dumps({"microphone": -2}), encoding="utf-8")
    assert AppSettings.load(path).microphone is None


def test_environment_defaults_apply_to_missing_fields_but_file_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("THOUGHTCAPTURE_OLLAMA_URL", "http://127.0.0.1:12000/")
    monkeypatch.setenv("THOUGHTCAPTURE_OLLAMA_MODEL", "env-model")
    monkeypatch.setenv("THOUGHTCAPTURE_OLLAMA_KEEP_ALIVE", "2m")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({}), encoding="utf-8")
    loaded = AppSettings.load(path)
    assert loaded.ollama_url == "http://127.0.0.1:12000"
    assert loaded.ollama_model == "env-model"
    assert loaded.ollama_keep_alive == "2m"

    path.write_text(
        json.dumps({"ollama_url": "http://127.0.0.1:13000/", "ollama_model": "file-model"}),
        encoding="utf-8",
    )
    loaded = AppSettings.load(path)
    assert loaded.ollama_url == "http://127.0.0.1:13000"
    assert loaded.ollama_model == "file-model"
    assert loaded.ollama_keep_alive == "2m"


def test_save_cleans_up_temp_file_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    AppSettings().save(path)

    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("thoughtcapture.settings.os.replace", failing_replace)
    with pytest.raises(OSError):
        AppSettings(ollama_model="other").save(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]


def test_config_file_path_uses_localappdata(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config.config_file() == Path(tmp_path) / "ThoughtCapture" / "config.json"
