"""Window & application discovery via CGWindowListCopyWindowInfo / NSWorkspace."""
from __future__ import annotations

import ctypes
import os
import plistlib
from typing import Optional

import AppKit
import Quartz

from ..models import Rect, WindowInfo

_LIBPROC = None
_PATH_INFO_CACHE: dict[str, tuple[str, str]] = {}


def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _parse_window(d: dict) -> Optional[WindowInfo]:
    try:
        wid = int(d.get("kCGWindowNumber", 0))
        pid = int(d.get("kCGWindowOwnerPID", 0))
    except (TypeError, ValueError):
        return None
    b = d.get("kCGWindowBounds") or {}
    try:
        bx, by, bw, bh = _num(b.get("X")), _num(b.get("Y")), _num(b.get("Width")), _num(b.get("Height"))
    except AttributeError:
        try:
            bx, by, bw, bh = _num(b["X"]), _num(b["Y"]), _num(b["Width"]), _num(b["Height"])
        except Exception:
            bx = by = bw = bh = 0.0
    return WindowInfo(
        window_id=wid,
        pid=pid,
        owner_name=str(d.get("kCGWindowOwnerName") or ""),
        title=str(d.get("kCGWindowName") or ""),
        layer=int(d.get("kCGWindowLayer") or 0),
        bounds=Rect(bx, by, bw, bh),
        is_onscreen=bool(d.get("kCGWindowIsOnscreen", True)),
        alpha=_num(d.get("kCGWindowAlpha", 1.0), 1.0),
        sharing_state=int(d.get("kCGWindowSharingState", 1) if d.get("kCGWindowSharingState") is not None else 1),
    )


def list_windows(on_screen_only: bool = True) -> list[WindowInfo]:
    """All windows in front-to-back order (as returned by the window server)."""
    opts = Quartz.kCGWindowListOptionOnScreenOnly if on_screen_only else Quartz.kCGWindowListOptionAll
    opts |= Quartz.kCGWindowListExcludeDesktopElements
    arr = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []
    out: list[WindowInfo] = []
    for d in arr:
        w = _parse_window(d)
        if w is not None:
            out.append(w)
    return out


def get_window_info(window_id: int) -> Optional[WindowInfo]:
    """Fresh lookup of a single window's bounds (re-read every time before execution)."""
    try:
        wid = int(window_id)
    except (TypeError, ValueError):
        return None
    try:
        arr = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionIncludingWindow, wid) or []
    except Exception:
        arr = []
    for d in arr:
        w = _parse_window(d)
        if w is not None and w.window_id == wid:
            return w
    for w in list_windows(on_screen_only=True):
        if w.window_id == wid:
            return w
    return None


def frontmost_app() -> dict:
    ws = AppKit.NSWorkspace.sharedWorkspace()
    app = ws.frontmostApplication()
    if app is None:
        return {"pid": 0, "bundle_id": "", "name": ""}
    return {
        "pid": int(app.processIdentifier()),
        "bundle_id": str(app.bundleIdentifier() or ""),
        "name": str(app.localizedName() or ""),
    }


def _proc_pidpath(pid: int) -> str:
    """Executable path of a running process (macOS libproc), or "" if unavailable."""
    global _LIBPROC
    try:
        if _LIBPROC is None:
            _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")
            _LIBPROC.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
            _LIBPROC.proc_pidpath.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(4096)
        n = _LIBPROC.proc_pidpath(int(pid), buf, 4096)
        return buf.value.decode("utf-8", "replace") if n > 0 else ""
    except Exception:
        return ""


def _bundle_from_executable_path(path: str) -> tuple[str, str]:
    """(bundle_id, name) from the Info.plist of the .app bundle containing the executable."""
    if not path:
        return "", ""
    cached = _PATH_INFO_CACHE.get(path)
    if cached is not None:
        return cached
    bundle = name = ""
    cur = os.path.dirname(path)
    for _ in range(5):
        if cur.endswith(".app"):
            plist = os.path.join(cur, "Contents", "Info.plist")
            try:
                with open(plist, "rb") as f:
                    d = plistlib.load(f)
                bundle = str(d.get("CFBundleIdentifier") or "")
                name = str(d.get("CFBundleName") or d.get("CFBundleDisplayName") or "")
            except Exception:
                pass
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    if len(_PATH_INFO_CACHE) > 256:
        _PATH_INFO_CACHE.clear()
    _PATH_INFO_CACHE[path] = (bundle, name)
    return bundle, name


def _running_app_for_pid(pid: int):
    try:
        return AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(int(pid))
    except Exception:
        return None


def app_info_for_pid(pid: int, fallback_name: str = "", fallback_bundle: str = "") -> dict:
    """Resolve a process id to {pid, bundle_id, name, active, hidden}.

    NSWorkspace.runningApplications() can mis-report some system apps on newer macOS (e.g. Safari appears with
    pid -1 and is missing from the pid-keyed list), so look the pid up directly and, if its bundle id is still
    missing, read it from the executable's .app Info.plist via proc_pidpath.
    """
    pid = int(pid)
    bundle = name = ""
    active = hidden = False
    app = _running_app_for_pid(pid)
    if app is not None:
        try:
            bundle = str(app.bundleIdentifier() or "")
            name = str(app.localizedName() or "")
            active = bool(app.isActive())
            hidden = bool(app.isHidden())
        except Exception:
            pass
    if not bundle:
        b2, n2 = _bundle_from_executable_path(_proc_pidpath(pid))
        bundle = bundle or b2
        name = name or n2
    bundle = bundle or str(fallback_bundle or "")
    name = name or str(fallback_name or "")
    return {"pid": pid, "bundle_id": bundle, "name": name, "active": active, "hidden": hidden}


def running_apps() -> list[dict]:
    ws = AppKit.NSWorkspace.sharedWorkspace()
    out = []
    for app in ws.runningApplications() or []:
        try:
            out.append(
                {
                    "pid": int(app.processIdentifier()),
                    "bundle_id": str(app.bundleIdentifier() or ""),
                    "name": str(app.localizedName() or ""),
                    "active": bool(app.isActive()),
                    "hidden": bool(app.isHidden()),
                }
            )
        except Exception:
            continue
    return out


def _visible_area(rect: Rect, screen: Rect) -> float:
    x1, y1 = max(rect.x, screen.x), max(rect.y, screen.y)
    x2, y2 = min(rect.right, screen.right), min(rect.bottom, screen.bottom)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def main_screen_rect() -> Rect:
    b = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
    return Rect(float(b.origin.x), float(b.origin.y), float(b.size.width), float(b.size.height))


def active_displays() -> list[dict]:
    """Active displays in CG order: index 1 = main display (same numbering as `screencapture -D`).

    Each entry: {index, id, main, bounds (global points), pixel_width, pixel_height}.
    """
    ids: list[int] = []
    try:
        _err, dids, _count = Quartz.CGGetActiveDisplayList(16, None, None)
        ids = [int(x) for x in list(dids or [])]
    except Exception:
        ids = []
    if not ids:
        ids = [int(Quartz.CGMainDisplayID())]
    main_id = int(Quartz.CGMainDisplayID())
    out: list[dict] = []
    for i, did in enumerate(ids, start=1):
        try:
            b = Quartz.CGDisplayBounds(did)
            bounds = Rect(float(b.origin.x), float(b.origin.y), float(b.size.width), float(b.size.height))
        except Exception:
            bounds = Rect(0, 0, 0, 0)
        try:
            pw, ph = int(Quartz.CGDisplayPixelsWide(did)), int(Quartz.CGDisplayPixelsHigh(did))
        except Exception:
            pw = ph = 0
        out.append({"index": i, "id": did, "main": did == main_id, "bounds": bounds, "pixel_width": pw, "pixel_height": ph})
    return out


def screen_rect(display_index: int = 1) -> Rect:
    """Bounds (global points, top-left origin) of the given display index (1 = main display).

    Falls back to the main display if the index does not exist (e.g. second display disconnected).
    """
    try:
        idx = int(display_index)
    except (TypeError, ValueError):
        idx = 1
    disps = active_displays()
    for d in disps:
        if d["index"] == idx:
            return d["bounds"]
    for d in disps:
        if d["main"]:
            return d["bounds"]
    return main_screen_rect()


def display_id(display_index: int = 1) -> int:
    """CGDirectDisplayID for the given 1-based display index (falls back to main display)."""
    try:
        idx = int(display_index)
    except (TypeError, ValueError):
        idx = 1
    disps = active_displays()
    for d in disps:
        if d["index"] == idx:
            return int(d["id"])
    return int(Quartz.CGMainDisplayID())


def choose_gui_display(displays: list[dict], control_display_id: int, preference: object = "other") -> Optional[dict]:
    """Pick the display for the MCUAAgent window.

    preference: "other"/"auto" -> a display different from the controlled display if one exists
                (so the GUI stays visible while the agent controls the other screen); otherwise
                a 1-based display index ("1", "2", ...); invalid values fall back to the first display.
    """
    if not displays:
        return None
    pref = str(preference if preference is not None else "other").strip().lower()
    if pref in ("", "other", "auto"):
        for d in displays:
            if int(d["id"]) != int(control_display_id):
                return d
        for d in displays:
            if int(d["id"]) == int(control_display_id):
                return d
        return displays[0]
    try:
        idx = int(pref)
        for d in displays:
            if d["index"] == idx:
                return d
    except (TypeError, ValueError):
        pass
    return displays[0]


def pick_main_window(pid: int, windows: Optional[list[WindowInfo]] = None) -> Optional[WindowInfo]:
    """Pick the most relevant normal (layer 0) on-screen window of the given process."""
    screen = main_screen_rect()
    wins = windows if windows is not None else list_windows(on_screen_only=True)
    best: Optional[WindowInfo] = None
    best_key = (0.0, 0, 0.0)
    for idx, w in enumerate(wins):
        if w.pid != pid or w.layer != 0 or w.alpha <= 0.05:
            continue
        if w.bounds.w < 120 or w.bounds.h < 80:
            continue
        vis = _visible_area(w.bounds, screen)
        if vis < 0.25 * w.bounds.area:
            continue
        # Prefer larger visible area; earlier in list (more front) breaks ties; larger window breaks further ties.
        key = (round(vis, 1), -idx, w.bounds.area)
        if key > best_key:
            best_key, best = key, w
    return best


def find_windows_for_pid(pid: int, min_size: tuple[int, int] = (120, 80)) -> list[WindowInfo]:
    out = []
    for w in list_windows(on_screen_only=True):
        if w.pid == pid and w.layer == 0 and w.alpha > 0.05 and w.bounds.w >= min_size[0] and w.bounds.h >= min_size[1]:
            out.append(w)
    return out


def _is_fullscreen_passthrough_overlay(w: WindowInfo) -> bool:
    """Dock layer-20 and Notification Center layer-21 keep full-screen transparent overlay windows that do not
    intercept normal mouse clicks; treating them as the hit target mis-binds activation/occlusion checks."""
    if w.layer <= 0:
        return False
    try:
        scr = screen_rect(1)
        return w.bounds.area >= 0.80 * scr.area
    except Exception:
        return False


def hit_test_window_at(x: float, y: float) -> Optional[WindowInfo]:
    """Topmost on-screen window containing the global point (front-to-back scan, skipping full-screen
    passthrough overlays such as Dock / Notification Center)."""
    scr = screen_rect(1)
    dock_band_y = scr.y + scr.h - 90.0
    my_pid = os.getpid()
    for w in list_windows(on_screen_only=True):
        if w.alpha <= 0.01:
            continue
        if int(w.pid) == int(my_pid):
            # never treat our own GUI / floating call HUD windows as click targets or occluders
            continue
        if _is_fullscreen_passthrough_overlay(w):
            # full-screen Dock overlay DOES receive clicks in the bottom icon strip; other overlays are passthrough
            if not (w.owner_name in ("程序坞", "Dock") and y >= dock_band_y):
                continue
        if w.bounds.contains_point(x, y):
            return w
    return None
