"""Synthetic key event hygiene: shortcuts must release modifier state so the next plain key is not modified."""
from __future__ import annotations

import Quartz

import mcuaagent.mac.input as mi


class _FakeQuartz:
    kCGEventSourceStateHIDSystemState = Quartz.kCGEventSourceStateHIDSystemState
    kCGHIDEventTap = Quartz.kCGHIDEventTap
    kCGEventFlagMaskCommand = Quartz.kCGEventFlagMaskCommand
    kCGEventFlagMaskShift = Quartz.kCGEventFlagMaskShift
    kCGEventFlagMaskAlternate = Quartz.kCGEventFlagMaskAlternate
    kCGEventFlagMaskControl = Quartz.kCGEventFlagMaskControl

    @staticmethod
    def CGEventSourceCreate(_state):
        return object()

    @staticmethod
    def CGEventCreateKeyboardEvent(_src, keycode, down):
        return {"keycode": int(keycode), "down": bool(down), "flags": 0}

    @staticmethod
    def CGEventSetFlags(event, flags):
        event["flags"] = int(flags)

    @staticmethod
    def CGEventPost(_tap, event):
        POSTED.append(dict(event))


POSTED: list[dict] = []


def test_press_key_posts_explicit_modifier_down_up_and_clears_flags(monkeypatch):
    POSTED.clear()
    monkeypatch.setattr(mi, "Quartz", _FakeQuartz)
    monkeypatch.setattr(mi.time, "sleep", lambda s: None)
    mi.press_key("cmd+v")
    # cmd keyDown -> v down/up (cmd flag) -> cmd keyUp flags 0 -> explicit clear event flags 0
    assert POSTED[0]["keycode"] == mi.MODIFIER_KEYCODES["cmd"] and POSTED[0]["down"] is True
    assert POSTED[0]["flags"] & Quartz.kCGEventFlagMaskCommand
    vs = [e for e in POSTED if e["keycode"] == mi.KEYCODES["v"]]
    assert [e["down"] for e in vs] == [True, False]
    assert all(e["flags"] & Quartz.kCGEventFlagMaskCommand for e in vs)
    assert POSTED[-1]["flags"] == 0
    # after the last event no modifier bit remains set
    assert not any(e["flags"] & Quartz.kCGEventFlagMaskCommand for e in POSTED[-2:])
    # modifier keyUp events are present
    assert any(e["keycode"] == mi.MODIFIER_KEYCODES["cmd"] and e["down"] is False and e["flags"] == 0 for e in POSTED)


def test_plain_key_has_no_modifier_events(monkeypatch):
    POSTED.clear()
    monkeypatch.setattr(mi, "Quartz", _FakeQuartz)
    monkeypatch.setattr(mi.time, "sleep", lambda s: None)
    mi.press_key("return")
    assert len(POSTED) == 2
    assert [e["keycode"] for e in POSTED] == [mi.KEYCODES["return"], mi.KEYCODES["return"]]
    assert [e["down"] for e in POSTED] == [True, False]
    assert all(e["flags"] == 0 for e in POSTED)


def test_synthetic_mouse_click_activates_pointer_shield_around_click(monkeypatch):
    flags = []
    mi.set_synthetic_click_shield(lambda active: flags.append(bool(active)))
    monkeypatch.setattr(mi, "mouse_move", lambda *a, **k: None)
    monkeypatch.setattr(mi, "_post", lambda ev: None)
    monkeypatch.setattr(mi.time, "sleep", lambda s: None)

    class _FakeQ:
        kCGEventLeftMouseDown = 1
        kCGEventLeftMouseUp = 2
        kCGEventRightMouseDown = 3
        kCGEventRightMouseUp = 4
        kCGMouseButtonLeft = 0
        kCGMouseButtonRight = 1
        kCGMouseEventClickState = 2

        @staticmethod
        def CGEventCreateMouseEvent(*a):
            return object()

        @staticmethod
        def CGEventSetIntegerValueField(*a):
            pass

    monkeypatch.setattr(mi, "Quartz", _FakeQ)
    try:
        mi.mouse_click(100, 200)
        assert flags == [True, False]  # HUD made click-through only during the synthetic click
    finally:
        mi.set_synthetic_click_shield(None)
