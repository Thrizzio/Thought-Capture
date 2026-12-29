"""Prevent multiple ThoughtCapture tray instances with a Windows named mutex."""

from __future__ import annotations

import ctypes
import os

DEFAULT_MUTEX_NAME = "Local\\ThoughtCapture.Tray.SingleInstance.v1"
_ERROR_ALREADY_EXISTS = 183


class SingleInstanceLock:
    """A session-local named mutex held for the lifetime of the tray process."""

    def __init__(self, name: str = DEFAULT_MUTEX_NAME) -> None:
        self.name = name
        self._handle: int | None = None
        self._kernel32 = None

    @property
    def held(self) -> bool:
        return self._handle is not None

    def acquire(self) -> bool:
        """Return True if this process now owns the lock, False if already taken."""
        if self._handle is not None:
            return True
        if os.name != "nt":  # pragma: no cover - Windows is the target platform
            return True
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_bool,
            ctypes.c_wchar_p,
        ]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_bool

        handle = kernel32.CreateMutexW(None, False, self.name)
        error = ctypes.get_last_error()
        if not handle:
            raise OSError(error, f"Could not create single-instance mutex (error {error})")
        if error == _ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        self._kernel32 = kernel32
        self._handle = int(handle)
        return True

    def release(self) -> None:
        handle, self._handle = self._handle, None
        kernel32, self._kernel32 = self._kernel32, None
        if handle is not None and kernel32 is not None:
            try:
                kernel32.CloseHandle(ctypes.c_void_p(handle))
            except Exception:
                pass
