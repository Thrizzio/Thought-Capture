"""Global hotkey registration (pynput) with debouncing."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from pynput import keyboard


class HotkeyError(RuntimeError):
    """Raised when a hotkey string is invalid or cannot be registered."""


_MODIFIERS = {
    "ctrl": "<ctrl>",
    "control": "<ctrl>",
    "shift": "<shift>",
    "alt": "<alt>",
    "option": "<alt>",
    "win": "<cmd>",
    "windows": "<cmd>",
    "cmd": "<cmd>",
    "command": "<cmd>",
    "super": "<cmd>",
    "meta": "<cmd>",
}
_MODIFIER_TOKENS = {"<ctrl>", "<shift>", "<alt>", "<cmd>"}
_KEY_ALIASES = {
    "space": "space",
    "enter": "enter",
    "return": "enter",
    "esc": "esc",
    "escape": "esc",
    "tab": "tab",
    "backspace": "backspace",
    "delete": "delete",
    "del": "delete",
    "insert": "insert",
    "ins": "insert",
    "home": "home",
    "end": "end",
    "pageup": "page_up",
    "pagedown": "page_down",
    "pgup": "page_up",
    "pgdn": "page_down",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "printscreen": "print_screen",
    "prtsc": "print_screen",
    "pause": "pause",
    "capslock": "caps_lock",
    "menu": "menu",
}


def _canonical_token(raw: str) -> str:
    token = raw.strip()
    if not token:
        raise HotkeyError("Hotkey contains an empty key.")
    lower = token.lower()

    if lower in _MODIFIERS:
        return _MODIFIERS[lower]

    if lower.startswith("<") and lower.endswith(">"):
        inner = lower[1:-1].strip()
        if not inner:
            raise HotkeyError(f"Invalid hotkey token: {token!r}.")
        if inner in _MODIFIERS:
            return _MODIFIERS[inner]
        if inner in _KEY_ALIASES:
            return f"<{_KEY_ALIASES[inner]}>"
        attr = inner.replace("-", "_")
        if hasattr(keyboard.Key, attr):
            return f"<{attr}>"
        raise HotkeyError(f"Unknown hotkey key: {token!r}.")

    if lower in _KEY_ALIASES:
        return f"<{_KEY_ALIASES[lower]}>"

    if len(token) == 1 and token.isalnum():
        return lower

    attr = lower.replace("-", "_").replace(" ", "_")
    if hasattr(keyboard.Key, attr):
        return f"<{attr}>"
    raise HotkeyError(f"Unknown hotkey key: {token!r}.")


def to_pynput_hotkey(hotkey: str) -> str:
    """Convert a friendly hotkey like 'Ctrl+Shift+Space' to pynput syntax.

    Raises HotkeyError for empty, unknown, duplicated or modifier-only combos.
    """
    if not isinstance(hotkey, str) or not hotkey.strip():
        raise HotkeyError("Hotkey cannot be empty.")
    tokens = [_canonical_token(part) for part in hotkey.split("+")]
    if len(set(tokens)) != len(tokens):
        raise HotkeyError(f"Hotkey '{hotkey}' contains a duplicate key.")

    non_modifiers = [token for token in tokens if token not in _MODIFIER_TOKENS]
    if not non_modifiers:
        raise HotkeyError(
            "Hotkey must include a non-modifier key, for example Ctrl+Shift+Space."
        )
    has_modifier = any(token in _MODIFIER_TOKENS for token in tokens)
    if not has_modifier:
        only = non_modifiers[0]
        is_function_key = (
            only.startswith("<f")
            and only.endswith(">")
            and only[2:-1].isdigit()
        )
        if not is_function_key:
            raise HotkeyError(
                "Hotkey must include at least one modifier (Ctrl, Alt, Shift or Win) "
                "or be a function key such as F9."
            )

    canonical = "+".join(tokens)
    try:
        keyboard.HotKey.parse(canonical)
    except ValueError as exc:
        raise HotkeyError(f"Invalid hotkey '{hotkey}': {exc}") from exc
    return canonical


class HotkeyDebouncer:
    """Accept at most one trigger per cooldown window (monotonic clock)."""

    def __init__(
        self,
        cooldown_seconds: float = 0.35,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._last: float | None = None

    def accept(self, now: float | None = None) -> bool:
        current = self._clock() if now is None else now
        if self._last is not None and (current - self._last) < self.cooldown_seconds:
            return False
        self._last = current
        return True

    def reset(self) -> None:
        self._last = None


def _default_listener(hotkeys: dict[str, Callable[[], None]]) -> Any:
    return keyboard.GlobalHotKeys(hotkeys)


class GlobalHotkey:
    """Thin wrapper around pynput.GlobalHotKeys with debounce and clean errors."""

    def __init__(
        self,
        hotkey: str,
        callback: Callable[[], None],
        *,
        debounce_seconds: float = 0.35,
        debouncer: HotkeyDebouncer | None = None,
        listener_factory: Callable[[dict[str, Callable[[], None]]], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.hotkey = hotkey
        self._callback = callback
        self._debouncer = debouncer or HotkeyDebouncer(debounce_seconds, clock)
        self._listener_factory = listener_factory or _default_listener
        self._listener: Any = None

    @property
    def is_running(self) -> bool:
        return self._listener is not None

    def start(self) -> None:
        if self._listener is not None:
            return
        canonical = to_pynput_hotkey(self.hotkey)
        listener: Any = None
        try:
            listener = self._listener_factory({canonical: self._on_activate})
            listener.start()
            wait = getattr(listener, "wait", None)
            if callable(wait):
                wait()
        except Exception as exc:
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
            raise HotkeyError(
                f"Could not register global hotkey '{self.hotkey}': {exc}"
            ) from exc
        self._listener = listener

    def _on_activate(self) -> None:
        if self._debouncer.accept():
            self._callback()

    def stop(self) -> None:
        listener, self._listener = self._listener, None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                pass
