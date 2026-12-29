"""Optional Windows "Start with Windows" support (HKCU Run key, off by default)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

try:  # pragma: no cover - platform dependent
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback
    winreg = None  # type: ignore[assignment]

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
VALUE_NAME = "ThoughtCapture"


def default_startup_command() -> str:
    """Command started by Windows at login: pythonw + the .pyw tray launcher."""
    executable = Path(sys.executable)
    pythonw = executable.with_name("pythonw.exe")
    if not pythonw.exists():
        pythonw = executable
    launcher = Path(__file__).resolve().parent.parent / "thoughtcapture_tray.pyw"
    return f'"{pythonw}" "{launcher}"'


class StartupManager:
    """Reads/writes the per-user Run registry value. Never requires admin rights."""

    def __init__(
        self,
        value_name: str = VALUE_NAME,
        command: str | None = None,
        registry: Any = None,
    ) -> None:
        self.value_name = value_name
        self.command = command or default_startup_command()
        self._registry = registry

    def _reg(self) -> Any:
        registry = self._registry if self._registry is not None else winreg
        if registry is None:  # pragma: no cover - non-Windows
            raise OSError("Windows registry is not available on this platform.")
        return registry

    def is_enabled(self) -> bool:
        reg = self._reg()
        try:
            with reg.OpenKey(reg.HKEY_CURRENT_USER, RUN_KEY, 0, reg.KEY_READ) as key:
                value, _kind = reg.QueryValueEx(key, self.value_name)
        except FileNotFoundError:
            return False
        except OSError:
            return False
        return bool(value)

    def set_enabled(self, enabled: bool) -> None:
        reg = self._reg()
        if enabled:
            with reg.CreateKeyEx(
                reg.HKEY_CURRENT_USER, RUN_KEY, 0, reg.KEY_SET_VALUE
            ) as key:
                reg.SetValueEx(key, self.value_name, 0, reg.REG_SZ, self.command)
            return
        try:
            with reg.OpenKey(
                reg.HKEY_CURRENT_USER, RUN_KEY, 0, reg.KEY_SET_VALUE
            ) as key:
                reg.DeleteValue(key, self.value_name)
        except FileNotFoundError:
            return
