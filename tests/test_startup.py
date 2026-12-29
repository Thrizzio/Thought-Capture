from pathlib import Path

from thoughtcapture.startup import RUN_KEY, StartupManager, default_startup_command


class FakeKey:
    def __init__(self, registry, path):
        self.registry = registry
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeRegistry:
    HKEY_CURRENT_USER = "HKCU"
    KEY_READ = 0x20019
    KEY_SET_VALUE = 0x0002
    REG_SZ = 1

    def __init__(self):
        self.values = {}

    def OpenKey(self, root, path, reserved=0, access=0):
        assert root == self.HKEY_CURRENT_USER
        return FakeKey(self, path)

    def CreateKeyEx(self, root, path, reserved=0, access=0):
        assert root == self.HKEY_CURRENT_USER
        return FakeKey(self, path)

    def QueryValueEx(self, key, name):
        try:
            return self.values[(key.path, name)]
        except KeyError:
            raise FileNotFoundError(name) from None

    def SetValueEx(self, key, name, reserved, reg_type, value):
        self.values[(key.path, name)] = (value, reg_type)

    def DeleteValue(self, key, name):
        try:
            del self.values[(key.path, name)]
        except KeyError:
            raise FileNotFoundError(name) from None


def test_default_startup_command_uses_windowless_launcher():
    command = default_startup_command()
    assert "thoughtcapture_tray.pyw" in command
    assert command.startswith('"')
    launcher = Path(__file__).resolve().parent.parent / "thoughtcapture_tray.pyw"
    assert launcher.exists()
    assert str(launcher) in command


def test_startup_is_disabled_by_default_and_can_be_enabled_and_disabled():
    registry = FakeRegistry()
    manager = StartupManager(registry=registry)
    assert manager.is_enabled() is False

    manager.set_enabled(True)
    assert manager.is_enabled() is True
    assert registry.values[(RUN_KEY, "ThoughtCapture")] == (manager.command, FakeRegistry.REG_SZ)

    manager.set_enabled(False)
    assert manager.is_enabled() is False
    manager.set_enabled(False)  # idempotent when the value is already missing
    assert registry.values == {}


def test_startup_manager_supports_custom_value_name_and_command():
    registry = FakeRegistry()
    manager = StartupManager(value_name="ThoughtCaptureTest", command='"C:\\x\\pythonw.exe" "C:\\x\\app.pyw"', registry=registry)
    manager.set_enabled(True)
    assert registry.values[(RUN_KEY, "ThoughtCaptureTest")][0] == manager.command
    assert manager.is_enabled() is True
