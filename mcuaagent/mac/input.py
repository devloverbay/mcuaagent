"""Low-level input primitives: CGEvent mouse / keyboard, scroll, drag, clipboard."""
from __future__ import annotations

import time
from typing import Optional

import AppKit
import Quartz

# macOS virtual keycodes (US layout)
KEYCODES: dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36,
    "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45,
    "m": 46, ".": 47, "tab": 48, "space": 49, "`": 50, "delete": 51, "escape": 53,
    "forward_delete": 117, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
}
KEY_ALIASES = {
    "enter": "return", "esc": "escape", "backspace": "delete", "del": "delete",
    "spacebar": "space", "arrowup": "up", "arrowdown": "down", "arrowleft": "left", "arrowright": "right",
}
MODIFIER_FLAGS = {
    "cmd": Quartz.kCGEventFlagMaskCommand,
    "command": Quartz.kCGEventFlagMaskCommand,
    "shift": Quartz.kCGEventFlagMaskShift,
    "alt": Quartz.kCGEventFlagMaskAlternate,
    "option": Quartz.kCGEventFlagMaskAlternate,
    "opt": Quartz.kCGEventFlagMaskAlternate,
    "ctrl": Quartz.kCGEventFlagMaskControl,
    "control": Quartz.kCGEventFlagMaskControl,
}
# Virtual keycodes of the modifier keys themselves (for explicit modifier keyDown/keyUp + flagsChanged events)
MODIFIER_KEYCODES = {
    "cmd": 55, "command": 55, "shift": 56, "alt": 58, "option": 58, "opt": 58, "ctrl": 59, "control": 59,
}


# Optional callback registered by the GUI (CallHud) to make its floating HUD panels click-through while the
# agent posts synthetic mouse events, so agent clicks never land on its own orb/input panel or stop itself.
_SYNTHETIC_POINTER_SHIELD = None


def set_synthetic_click_shield(cb) -> None:
    global _SYNTHETIC_POINTER_SHIELD
    _SYNTHETIC_POINTER_SHIELD = cb


def _shield_pointer(active: bool) -> None:
    cb = _SYNTHETIC_POINTER_SHIELD
    if callable(cb):
        try:
            cb(bool(active))
        except Exception:
            pass


class InputError(Exception):
    pass


def _post(event) -> None:
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def _parse_combo(combo: str) -> tuple[int, int, list[str]]:
    parts = [p.strip().lower() for p in combo.split("+") if p.strip()]
    if not parts:
        raise InputError("空按键")
    key = parts[-1]
    key = KEY_ALIASES.get(key, key)
    flags = 0
    mods: list[str] = []
    for m in parts[:-1]:
        if m not in MODIFIER_FLAGS:
            raise InputError(f"不支持的修饰键: {m}")
        flags |= MODIFIER_FLAGS[m]
        if m not in mods:
            mods.append(m)
    if key not in KEYCODES:
        raise InputError(f"不支持的按键: {key}")
    return KEYCODES[key], flags, mods


def parse_key(combo: str) -> tuple[int, int]:
    """'cmd+v' / 'return' / 'shift+tab' -> (keycode, flags)."""
    keycode, flags, _ = _parse_combo(combo)
    return keycode, flags


def mouse_move(x: float, y: float, settle: float = 0.025) -> None:
    ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (float(x), float(y)), Quartz.kCGMouseButtonLeft)
    _post(ev)
    if settle > 0:
        time.sleep(settle)


def mouse_click(x: float, y: float, button: str = "left", clicks: int = 1, interval: float = 0.07) -> None:
    """Post a real mouse click at global CG points (top-left origin)."""
    if button == "right":
        down_t, up_t, btn = Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp, Quartz.kCGMouseButtonRight
    else:
        down_t, up_t, btn = Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp, Quartz.kCGMouseButtonLeft
    _shield_pointer(True)
    try:
        mouse_move(x, y, settle=0.03)
        clicks = max(1, int(clicks))
        for i in range(1, clicks + 1):
            down = Quartz.CGEventCreateMouseEvent(None, down_t, (float(x), float(y)), btn)
            Quartz.CGEventSetIntegerValueField(down, Quartz.kCGMouseEventClickState, i)
            _post(down)
            time.sleep(0.025)
            up = Quartz.CGEventCreateMouseEvent(None, up_t, (float(x), float(y)), btn)
            Quartz.CGEventSetIntegerValueField(up, Quartz.kCGMouseEventClickState, i)
            _post(up)
            if i < clicks:
                time.sleep(interval)
        time.sleep(0.03)
    finally:
        _shield_pointer(False)


def mouse_drag(x1: float, y1: float, x2: float, y2: float, duration: float = 0.35, steps: int = 14) -> None:
    _shield_pointer(True)
    try:
        mouse_move(x1, y1, settle=0.03)
        down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (float(x1), float(y1)), Quartz.kCGMouseButtonLeft)
        _post(down)
        time.sleep(0.03)
        for i in range(1, steps + 1):
            t = i / steps
            x = x1 + (x2 - x1) * t
            y = y1 + (y2 - y1) * t
            ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDragged, (float(x), float(y)), Quartz.kCGMouseButtonLeft)
            _post(ev)
            time.sleep(max(0.005, duration / steps))
        time.sleep(0.03)
        up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (float(x2), float(y2)), Quartz.kCGMouseButtonLeft)
        _post(up)
    finally:
        _shield_pointer(False)


def _catmull_rom(points: list[tuple[float, float]], closed: bool = False, samples: int = 10) -> list[tuple[float, float]]:
    """Densify a polyline with a Catmull-Rom spline (passes through every control point)."""
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) < 3:
        return pts + ([pts[0]] if closed and len(pts) >= 2 else [])
    if closed:
        ext = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        ext = [pts[0]] + pts + [pts[-1]]
    out: list[tuple[float, float]] = []
    for i in range(len(ext) - 3):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for j in range(samples):
            t = j / float(samples)
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                       + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                       + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    if closed:
        out.append(pts[0])
    else:
        out.append(pts[-1])
    return out


def _draw_polyline_impl(
    points: list[tuple[float, float]],
    *,
    closed: bool = False,
    smooth: bool = True,
    duration_s: float = 0.0,
    speed: float = 0.0,
    frequency: int = 60,
    settle_s: float = 0.015,
) -> dict:
    """Draw one stroke with real CGEvent mouse down → dragged path → up.

    points: global screen points (top-left origin). If smooth, Catmull-Rom interpolation is applied
    (closed strokes connect back to the first point). duration_s controls stroke time; if duration_s<=0
    and speed>0, duration = path_length_px / speed; if both 0, duration auto-scales with length
    (clamped 0.12–1.5s). Returns {"events", "duration_s", "distance"}.
    """
    pts = [(float(x), float(y)) for x, y in (points or [])]
    if len(pts) < 2:
        return {"events": 0, "duration_s": 0.0, "distance": 0.0}
    path = _catmull_rom(pts, closed=closed) if smooth else (pts + ([pts[0]] if closed else []))
    if len(path) < 2:
        return {"events": 0, "duration_s": 0.0, "distance": 0.0}
    cum = [0.0]
    for a, b in zip(path, path[1:]):
        cum.append(cum[-1] + ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5)
    total = cum[-1]
    if total < 0.5:
        return {"events": 0, "duration_s": 0.0, "distance": 0.0}
    dur = max(0.0, float(duration_s or 0.0))
    spd = max(0.0, float(speed or 0.0))
    if dur <= 0.0:
        dur = (total / spd) if spd > 0.0 else max(0.12, min(1.5, total / 700.0))
    dur = max(0.04, min(10.0, dur))
    freq = max(1, min(180, int(frequency or 60)))
    n = max(3, min(2000, int(round(dur * freq))))
    interval = dur / n

    def _at(dist: float) -> tuple[float, float]:
        # binary search on cumulative arc lengths
        lo, hi = 0, len(cum) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if cum[mid] <= dist:
                lo = mid
            else:
                hi = mid
        seg = cum[hi] - cum[lo]
        f = 0.0 if seg <= 1e-9 else (dist - cum[lo]) / seg
        a, b = path[lo], path[hi]
        return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)

    btn = Quartz.kCGMouseButtonLeft
    start = path[0]
    mouse_move(start[0], start[1], settle=settle_s)
    down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (float(start[0]), float(start[1])), btn)
    _post(down)
    start_delay = max(0.0, float(settle_s))
    if start_delay:
        time.sleep(start_delay)
    posted = 1
    last = start
    for i in range(1, n + 1):
        x, y = _at(total * i / n) if i < n else path[-1]
        ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDragged, (float(x), float(y)), btn)
        _post(ev)
        posted += 1
        last = (x, y)
        if i < n:
            time.sleep(interval)
    time.sleep(max(0.01, float(settle_s)))
    up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (float(last[0]), float(last[1])), btn)
    _post(up)
    posted += 1
    return {"events": posted, "duration_s": round(dur, 3), "distance": round(total, 1)}



def draw_polyline(*args, **kwargs) -> dict:
    _shield_pointer(True)
    try:
        return _draw_polyline_impl(*args, **kwargs)
    finally:
        _shield_pointer(False)


def _scroll_impl(
    dy: float,
    dx: float = 0,
    unit: str = "line",
    *,
    duration_s: float = 0.0,
    speed: float = 0.0,
    frequency: int = 60,
) -> int:
    """Post a scroll wheel event (line/pixel unit), optionally smooth over `duration_s`.

    - duration_s <= 0: single CGEvent (legacy behaviour).
    - duration_s > 0: interpolate total (dy, dx) over ~duration_s seconds with cumulative rounding so the
      sum of emitted integer deltas equals round(dy)/round(dx).
    - speed > 0 and duration_s > 0: total distance magnitude = speed * duration_s (same unit/s), direction
      is taken from the sign of (dy, dx); if both are zero nothing is sent.
    Returns the number of CGEvent scroll events posted.
    """
    dy_f, dx_f = float(dy), float(dx)
    dur = max(0.0, float(duration_s or 0.0))
    spd = max(0.0, float(speed or 0.0))
    if spd > 0.0 and dur > 0.0:
        if dy_f == 0.0 and dx_f == 0.0:
            return 0
        mag = (dy_f * dy_f + dx_f * dx_f) ** 0.5
        target = spd * dur
        dy_f = dy_f / mag * target
        dx_f = dx_f / mag * target
    u = Quartz.kCGScrollEventUnitPixel if unit == "pixel" else Quartz.kCGScrollEventUnitLine
    if dur <= 0.0:
        ev = Quartz.CGEventCreateScrollWheelEvent(None, u, 2, int(round(dy_f)), int(round(dx_f)))
        _post(ev)
        return 1
    freq = max(1, min(240, int(frequency or 60)))
    steps = max(1, int(round(dur * freq)))
    interval = dur / steps

    def _emit(step_dy: int, step_dx: int) -> None:
        ev = Quartz.CGEventCreateScrollWheelEvent(None, u, 2, step_dy, step_dx)
        _post(ev)

    sent_dy = sent_dx = 0
    posted = 0
    for i in range(1, steps + 1):
        want_dy = int(round(dy_f * i / steps))
        want_dx = int(round(dx_f * i / steps))
        step_dy, step_dx = want_dy - sent_dy, want_dx - sent_dx
        sent_dy, sent_dx = want_dy, want_dx
        if step_dy != 0 or step_dx != 0:
            _emit(step_dy, step_dx)
            posted += 1
        if i < steps:
            time.sleep(interval)
    return posted


def press_key(combo: str, hold_s: float = 0.03) -> None:
    """Post a synthetic key chord with explicit modifier keyDown/keyUp events.

    Important: posting only keyDown/keyUp for the main key with Command flags (e.g. cmd+v) leaves the
    WindowServer/AppKit modifier state showing Command held. The next plain `return` then becomes Cmd+Return
    (in Safari address bar that opens the URL in a NEW TAB while leaving the current tab on the start page!)
    and plain typing/shortcuts can misbehave. So we post real modifier key events down/up around the chord and
    end with an explicit flags-cleared modifier keyUp.
    """
    keycode, flags, mods = _parse_combo(combo)
    src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    acc = 0
    for m in mods:
        acc |= MODIFIER_FLAGS[m]
        ev = Quartz.CGEventCreateKeyboardEvent(src, MODIFIER_KEYCODES[m], True)
        Quartz.CGEventSetFlags(ev, acc)
        _post(ev)
        time.sleep(0.008)
    down = Quartz.CGEventCreateKeyboardEvent(src, keycode, True)
    if flags:
        Quartz.CGEventSetFlags(down, flags)
    _post(down)
    time.sleep(hold_s)
    up = Quartz.CGEventCreateKeyboardEvent(src, keycode, False)
    if flags:
        Quartz.CGEventSetFlags(up, flags)
    _post(up)
    rem = flags
    for m in reversed(mods):
        rem &= ~MODIFIER_FLAGS[m]
        ev = Quartz.CGEventCreateKeyboardEvent(src, MODIFIER_KEYCODES[m], False)
        Quartz.CGEventSetFlags(ev, rem)
        _post(ev)
        time.sleep(0.008)
    if mods:
        # extra flags-cleared flagsChanged event to make sure no synthetic modifier remains stuck
        ev = Quartz.CGEventCreateKeyboardEvent(src, MODIFIER_KEYCODES[mods[0]], False)
        Quartz.CGEventSetFlags(ev, 0)
        _post(ev)


def type_unicode(text: str, chunk_size: int = 16, settle: float = 0.01) -> None:
    """ASCII / fallback unicode typing via CGEventKeyboardSetUnicodeString. Chinese should use clipboard."""
    if not text:
        return
    for i in range(0, len(text), chunk_size):
        chunk = text[i : i + chunk_size]
        for is_down in (True, False):
            ev = Quartz.CGEventCreateKeyboardEvent(None, 0, is_down)
            try:
                Quartz.CGEventKeyboardSetUnicodeString(ev, len(chunk), chunk)
            except Exception as e:
                raise InputError(f"CGEventKeyboardSetUnicodeString 失败: {e}") from e
            _post(ev)
        time.sleep(settle)


class Clipboard:
    """NSPasteboard helper; saves / restores the previous string content."""

    def _pb(self):
        return AppKit.NSPasteboard.generalPasteboard()

    def get_text(self) -> Optional[str]:
        try:
            pb = self._pb()
            v = pb.stringForType_(AppKit.NSPasteboardTypeString)
            return str(v) if v is not None else None
        except Exception:
            return None

    def set_text(self, text: str) -> None:
        pb = self._pb()
        pb.clearContents()
        ok = pb.setString_forType_(text, AppKit.NSPasteboardTypeString)
        if not ok:
            raise InputError("写入剪贴板失败")

    def snapshot(self) -> dict:
        return {"text": self.get_text()}

    def restore(self, snap: dict) -> None:
        try:
            pb = self._pb()
            pb.clearContents()
            text = snap.get("text")
            if text is not None:
                pb.setString_forType_(text, AppKit.NSPasteboardTypeString)
        except Exception:
            pass

    def paste(self, text: str, wait_s: float = 0.3) -> dict:
        """Write text, send Cmd+V, wait, restore previous clipboard. Returns the snapshot taken."""
        snap = self.snapshot()
        try:
            self.set_text(text)
            time.sleep(0.06)
            press_key("cmd+v")
            time.sleep(max(0.05, wait_s))
        finally:
            self.restore(snap)
        return snap


def scroll(*args, **kwargs) -> int:
    _shield_pointer(True)
    try:
        return _scroll_impl(*args, **kwargs)
    finally:
        _shield_pointer(False)
