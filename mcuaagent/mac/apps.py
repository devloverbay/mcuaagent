"""App launching / resolving helpers (NSWorkspace via `open`, bundle aliases)."""
from __future__ import annotations

import subprocess
import time
from typing import Any, Optional


def _aliases(cfg: Any) -> dict:
    if cfg is None:
        return {}
    if hasattr(cfg, "section"):
        return cfg.section("apps").get("aliases", {}) or {}
    if isinstance(cfg, dict):
        return (cfg.get("apps") or {}).get("aliases", {}) or cfg.get("aliases", {}) or {}
    return {}


def resolve_app(cfg: Any, target: str) -> dict:
    """Resolve an alias / app name / bundle id into {'raw','bundle','name'}."""
    target = (target or "").strip()
    aliases = _aliases(cfg)
    for k, v in aliases.items():
        if isinstance(v, dict) and str(k).lower() == target.lower():
            return {"raw": target, "bundle": str(v.get("bundle", "")), "name": str(v.get("name", target))}
    for k, v in aliases.items():
        if isinstance(v, dict):
            if target.lower() in (str(v.get("bundle", "")).lower(), str(v.get("name", "")).lower()):
                return {"raw": target, "bundle": str(v.get("bundle", "")), "name": str(v.get("name", target))}
    if "." in target and " " not in target:
        return {"raw": target, "bundle": target, "name": ""}
    return {"raw": target, "bundle": "", "name": target}


def frontmost_matches(cfg: Any, target: str, app_info: dict, window=None) -> bool:
    """Does the frontmost app / window owner match the target (alias / name / bundle)?"""
    if not target:
        return False
    t = resolve_app(cfg, target)
    t_bundle = t["bundle"].lower()
    t_name = t["name"].lower()
    t_raw = t["raw"].lower()
    fa_bundle = str(app_info.get("bundle_id") or "").lower()
    fa_name = str(app_info.get("name") or "").lower()
    owner = str(getattr(window, "owner_name", "") or "").lower()
    if t_bundle and fa_bundle == t_bundle:
        return True
    for cand in (t_name, t_raw):
        if cand and cand in (fa_name, owner):
            return True
    return False


def open_app(cfg: Any, target: str, timeout_s: float = 6.0) -> tuple[bool, str, str]:
    """Launch / activate an application. Returns (ok, method, error)."""
    t = resolve_app(cfg, target)
    attempts: list[tuple[str, list[str]]] = []
    if t["name"]:
        attempts.append(("open -a", ["open", "-a", t["name"]]))
    if t["bundle"]:
        attempts.append(("open -b", ["open", "-b", t["bundle"]]))
    if not attempts:
        attempts.append(("open -a", ["open", "-a", t["raw"]]))
    last_err = ""
    for method, cmd in attempts:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except Exception as e:
            last_err = f"{method}: {e}"
            continue
        if proc.returncode == 0:
            return True, method, ""
        last_err = f"{method}: {(proc.stderr or proc.stdout or '').strip()[:200]}"
    return False, attempts[-1][0], last_err or "open 失败"


def dock_pid() -> int:
    """PID of the macOS Dock process (0 if not running)."""
    try:
        import AppKit

        for app in AppKit.NSWorkspace.sharedWorkspace().runningApplications() or []:
            try:
                if str(app.bundleIdentifier() or "") == "com.apple.dock":
                    return int(app.processIdentifier())
            except Exception:
                continue
    except Exception:
        pass
    return 0


def activate_pid(pid: int, settle_s: float = 0.15) -> bool:
    """Bring an already-running regular app to the front by pid and WAIT until it is the global frontmost app.

    Used in screen mode when a candidate / shortcut belongs to an app on the controlled display: activating its
    app first makes the subsequent AXPress / coordinate click / keyboard shortcut / clipboard paste land on the
    right app. `NSApplicationActivateAllWindows | NSApplicationActivateIgnoringOtherApps` = 3 raises all of the
    app's windows. Returns False for the Dock (clicking a Dock item is what activates the target app) or on failure.
    """
    if not pid:
        return False
    try:
        import time

        import AppKit

        app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(int(pid))
        if app is None:
            return False
        if str(app.bundleIdentifier() or "") == "com.apple.dock":
            return False
        ok = bool(app.activateWithOptions_(3))  # AllWindows | IgnoringOtherApps
        ws = AppKit.NSWorkspace.sharedWorkspace()
        deadline = time.time() + max(0.45, float(settle_s or 0.0))
        frontmost = False
        while time.time() < deadline:
            fa = ws.frontmostApplication()
            if fa is not None and int(fa.processIdentifier()) == int(pid):
                frontmost = True
                break
            time.sleep(0.03)
        if settle_s and settle_s > 0:
            # keep a small settle window for the window server / key window to finish switching
            time.sleep(min(0.15, float(settle_s)))
        return bool(ok and frontmost)
    except Exception:
        return False


def raise_window(pid: int, window=None) -> bool:
    """Raise/focus a specific window of an app via AXRaise (matched by AXTitle / frame against `window`).

    After `activate_pid`, an app with several windows may still have another window as key. Best effort: returns
    False when the window cannot be matched / raised (e.g. no AX permission or unknown window).
    """
    if not pid or window is None:
        return False
    try:
        import ApplicationServices as AS

        app_el = AS.AXUIElementCreateApplication(int(pid))
        if app_el is None:
            return False
        err, wins = AS.AXUIElementCopyAttributeValue(app_el, "AXWindows", None)
        if err != 0 or not wins:
            return False
        want_title = str(getattr(window, "title", "") or "")
        wb = getattr(window, "bounds", None)
        best = None
        for w in list(wins):
            try:
                _, t = AS.AXUIElementCopyAttributeValue(w, "AXTitle", None)
                title = str(t or "")
                pos = size = None
                e1, p = AS.AXUIElementCopyAttributeValue(w, "AXPosition", None)
                e2, sz = AS.AXUIElementCopyAttributeValue(w, "AXSize", None)
                if e1 == 0 and e2 == 0:
                    import Quartz

                    okp, pt = AS.AXValueGetValue(p, AS.kAXValueCGPointType, None)
                    oks, st = AS.AXValueGetValue(sz, AS.kAXValueCGSizeType, None)
                    if okp and oks:
                        pos, size = (float(pt.x), float(pt.y)), (float(st.width), float(st.height))
            except Exception:
                continue
            if pos is None or size is None:
                continue
            if wb is not None:
                if abs(pos[0] - wb.x) <= 3 and abs(pos[1] - wb.y) <= 3 and abs(size[0] - wb.w) <= 3 and abs(size[1] - wb.h) <= 3:
                    best = w
                    break
            if want_title and title and (title == want_title or want_title in title or title in want_title):
                best = best or w
        if best is None:
            return False
        r = AS.AXUIElementPerformAction(best, "AXRaise")
        return r == 0
    except Exception:
        return False


def wait_until_frontmost(cfg: Any, target: str, timeout_s: float = 5.0, poll_s: float = 0.25) -> bool:
    from . import windows

    deadline = time.time() + max(0.1, timeout_s)
    while time.time() < deadline:
        fa = windows.frontmost_app()
        win = windows.pick_main_window(fa["pid"]) if fa.get("pid") else None
        if frontmost_matches(cfg, target, fa, win):
            return True
        time.sleep(poll_s)
    return False
