import pytest

from thoughtcapture.hotkey import (
    GlobalHotkey,
    HotkeyDebouncer,
    HotkeyError,
    to_pynput_hotkey,
)


@pytest.mark.parametrize(
    "friendly,expected",
    [
        ("Ctrl+Shift+Space", "<ctrl>+<shift>+<space>"),
        ("ctrl+alt+f9", "<ctrl>+<alt>+<f9>"),
        ("Control + Win + S", "<ctrl>+<cmd>+s"),
        ("Alt+Shift+A", "<alt>+<shift>+a"),
        ("F9", "<f9>"),
        ("<ctrl>+<shift>+<space>", "<ctrl>+<shift>+<space>"),
        ("Ctrl+Shift+PageUp", "<ctrl>+<shift>+<page_up>"),
    ],
)
def test_to_pynput_hotkey_converts_friendly_syntax(friendly, expected):
    assert to_pynput_hotkey(friendly) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "Ctrl+",
        "Ctrl+Shift",
        "Ctrl+Ctrl+Space",
        "Ctrl+Shift+NotARealKey",
        "Ctrl+Shift+<nonsense>",
        "A",
        "Space",
    ],
)
def test_to_pynput_hotkey_rejects_invalid_or_unsafe_combinations(bad):
    with pytest.raises(HotkeyError):
        to_pynput_hotkey(bad)


def test_debouncer_accepts_once_per_cooldown_window():
    debouncer = HotkeyDebouncer(cooldown_seconds=0.25)
    assert debouncer.accept(now=10.0) is True
    assert debouncer.accept(now=10.0) is False  # exact duplicate event
    assert debouncer.accept(now=10.125) is False  # within cooldown
    assert debouncer.accept(now=10.249) is False
    assert debouncer.accept(now=10.25) is True  # cooldown elapsed
    assert debouncer.accept(now=10.26) is False
    debouncer.reset()
    assert debouncer.accept(now=10.27) is True


def test_debouncer_uses_injected_clock():
    now = {"t": 100.0}
    debouncer = HotkeyDebouncer(cooldown_seconds=0.5, clock=lambda: now["t"])
    assert debouncer.accept() is True
    now["t"] += 0.25
    assert debouncer.accept() is False
    now["t"] += 0.30
    assert debouncer.accept() is True


class FakeListener:
    def __init__(self, hotkeys):
        self.hotkeys = hotkeys
        self.started = False
        self.waited = False
        self.stopped = False

    def start(self):
        self.started = True

    def wait(self):
        self.waited = True

    def stop(self):
        self.stopped = True


class FailingListener(FakeListener):
    def __init__(self, hotkeys, fail_in="start"):
        super().__init__(hotkeys)
        self.fail_in = fail_in

    def start(self):
        if self.fail_in == "start":
            raise RuntimeError("backend unavailable")
        self.started = True

    def wait(self):
        if self.fail_in == "wait":
            raise RuntimeError("listener thread died")


def test_global_hotkey_registers_canonical_combination_and_debounces_events():
    created = []
    callbacks = []
    clock = {"now": 50.0}

    def factory(hotkeys):
        listener = FakeListener(hotkeys)
        created.append(listener)
        return listener

    hotkey = GlobalHotkey(
        "Ctrl+Shift+Space",
        lambda: callbacks.append("pressed"),
        debounce_seconds=0.35,
        listener_factory=factory,
        clock=lambda: clock["now"],
    )
    assert not hotkey.is_running
    hotkey.start()
    assert hotkey.is_running
    assert len(created) == 1
    listener = created[0]
    assert listener.started and listener.waited
    assert list(listener.hotkeys) == ["<ctrl>+<shift>+<space>"]

    activate = listener.hotkeys["<ctrl>+<shift>+<space>"]
    activate()
    activate()  # duplicate event from key repeat / bounce: ignored
    clock["now"] += 0.1
    activate()  # still inside cooldown
    assert callbacks == ["pressed"]

    clock["now"] += 0.3
    activate()
    assert callbacks == ["pressed", "pressed"]

    hotkey.stop()
    assert listener.stopped
    assert not hotkey.is_running
    hotkey.stop()  # idempotent
    assert listener.stopped


def test_global_hotkey_start_is_idempotent_while_running():
    created = []
    hotkey = GlobalHotkey(
        "Ctrl+Shift+Space",
        lambda: None,
        listener_factory=lambda keys: created.append(FakeListener(keys)) or created[-1],
    )
    hotkey.start()
    hotkey.start()
    assert len(created) == 1


@pytest.mark.parametrize("fail_in", ["start", "wait"])
def test_global_hotkey_registration_failure_is_reported_and_listener_stopped(fail_in):
    created = []

    def factory(keys):
        listener = FailingListener(keys, fail_in=fail_in)
        created.append(listener)
        return listener

    hotkey = GlobalHotkey("Ctrl+Shift+Space", lambda: None, listener_factory=factory)
    with pytest.raises(HotkeyError, match="Could not register global hotkey 'Ctrl\\+Shift\\+Space'"):
        hotkey.start()
    assert not hotkey.is_running
    assert created[0].stopped  # no leaked listener thread


def test_global_hotkey_invalid_combination_raises_before_listener_factory():
    called = []
    hotkey = GlobalHotkey("NotAKey", lambda: None, listener_factory=lambda keys: called.append(keys))
    with pytest.raises(HotkeyError):
        hotkey.start()
    assert called == []
    assert not hotkey.is_running


def test_global_hotkey_stop_swallows_listener_errors():
    class StopFailingListener(FakeListener):
        def stop(self):
            raise RuntimeError("already dead")

    hotkey = GlobalHotkey(
        "Ctrl+Shift+Space", lambda: None, listener_factory=lambda keys: StopFailingListener(keys)
    )
    hotkey.start()
    hotkey.stop()
    assert not hotkey.is_running
