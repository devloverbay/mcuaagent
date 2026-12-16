"""App launching / resolving helpers (NSWorkspace via `open`, bundle aliases)."""
from __future__ import annotations

import difflib
import os
import plistlib
import re
import subprocess
import time
from typing import Any, Optional

_APP_INDEX_CACHE: dict[str, str] = {}


def _app_name_index() -> dict[str, str]:
    """Case-insensitive map of installed app bundle/display/executable names -> .app path.

    Handles apps whose bundle filename differs from the display name (e.g. /Applications/wpsoffice.app
    with CFBundleDisplayName "WPS Office": `open -a "WPS Office"` fails, `open -a /Applications/wpsoffice.app` works).
    """
    if _APP_INDEX_CACHE:
        return _APP_INDEX_CACHE
    roots = ["/Applications", os.path.expanduser("~/Applications"), "/System/Applications",
             "/System/Applications/Utilities"]
    for root in roots:
        try:
            entries = os.listdir(root)
        except OSError:
            continue
        for entry in entries:
            if not entry.lower().endswith(".app"):
                continue
            path = os.path.join(root, entry)
            names = {entry[:-4]}
            try:
                with open(os.path.join(path, "Contents", "Info.plist"), "rb") as f:
                    info = plistlib.load(f)
                for key in ("CFBundleDisplayName", "CFBundleName", "CFBundleExecutable"):
                    v = info.get(key)
                    if isinstance(v, str) and v.strip():
                        names.add(v.strip())
            except Exception:
                pass
            for nm in names:
                key = nm.strip().lower()
                if key and key not in _APP_INDEX_CACHE:
                    _APP_INDEX_CACHE[key] = path
    return _APP_INDEX_CACHE


def list_installed_apps(*, use_mdfind: bool = True) -> list[dict]:
    """List installed .app bundles (runs filesystem scan + Spotlight `mdfind`) -> [{name,path,bundle,aliases}]."""
    found: dict[str, dict] = {}
    roots = ["/Applications", os.path.expanduser("~/Applications"), "/System/Applications",
             "/System/Applications/Utilities"]
    for root in roots:
        try:
            entries = os.listdir(root)
        except OSError:
            continue
        for entry in entries:
            if not entry.lower().endswith(".app"):
                continue
            path = os.path.join(root, entry)
            if not os.path.isdir(path):
                continue
            idx = _app_name_index()
            # recover names from the index cache by path
            names = sorted({k for k, v in idx.items() if v == path})
            bundle = ""
            try:
                with open(os.path.join(path, "Contents", "Info.plist"), "rb") as f:
                    info = plistlib.load(f)
                bundle = str(info.get("CFBundleIdentifier") or "")
                for key in ("CFBundleDisplayName", "CFBundleName", "CFBundleExecutable"):
                    v = info.get(key)
                    if isinstance(v, str) and v.strip() and v.strip().lower() not in names:
                        names.append(v.strip().lower())
            except Exception:
                pass
            display = names[-1] if names else entry[:-4]
            found[os.path.realpath(path)] = {"name": display, "path": path, "bundle": bundle, "aliases": names}
    if use_mdfind:
        try:
            proc = subprocess.run(["mdfind", "kMDItemContentType == 'com.apple.application-bundle'"],
                                  capture_output=True, text=True, timeout=3.0)
            for line in (proc.stdout or "").splitlines():
                p = line.strip()
                if not p.endswith(".app") or not os.path.isdir(p):
                    continue
                rp = os.path.realpath(p)
                if rp in found:
                    continue
                display = os.path.basename(p)[:-4]
                bundle = ""
                try:
                    with open(os.path.join(p, "Contents", "Info.plist"), "rb") as f:
                        info = plistlib.load(f)
                    bundle = str(info.get("CFBundleIdentifier") or "")
                    display = str(info.get("CFBundleDisplayName") or info.get("CFBundleName") or display)
                except Exception:
                    pass
                found[rp] = {"name": display, "path": p, "bundle": bundle, "aliases": [display.lower(), os.path.basename(p)[:-4].lower()]}
        except Exception:
            pass
    return sorted(found.values(), key=lambda a: a["name"].lower())


def _norm_app(s: str) -> str:
    return re.sub(r"[\s_\-\.]+", "", (s or "").lower())


def suggest_apps(target: str, limit: int = 8) -> list[dict]:
    """Rank installed apps by similarity to `target` (used when `open -a` cannot find the app)."""
    t = (target or "").strip()
    if not t:
        return []
    tn = _norm_app(t)
    scored: list[dict] = []
    for a in list_installed_apps():
        best = 0.0
        for nm in [a.get("name", ""), a.get("bundle", "")] + list(a.get("aliases", [])) + [os.path.basename(a.get("path", ""))[:-4]]:
            if not nm:
                continue
            nn = _norm_app(nm)
            if not nn:
                continue
            if nn == tn:
                s = 1.0
            elif tn and (tn in nn or nn in tn) and min(len(tn), len(nn)) >= 2:
                s = 0.85
            else:
                s = difflib.SequenceMatcher(None, tn, nn).ratio() * 0.75
                # token overlap for multi-word names e.g. "WPS Office" vs "wpsoffice"
                tt = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", t.lower()))
                nt = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", nm.lower()))
                if tt and nt:
                    s = max(s, 0.5 * len(tt & nt) / len(tt) + 0.25 * len(tt & nt) / len(tt | nt))
            best = max(best, s)
        if best > 0:
            scored.append({**a, "score": round(best, 3)})
    scored.sort(key=lambda a: (-a["score"], a.get("name", "").lower()))
    return scored[:max(1, int(limit))]


def _find_installed_app_path(target: str) -> Optional[str]:
    t = (target or "").strip().lower()
    if not t:
        return None
    idx = _app_name_index()
    if t in idx:
        return idx[t]
    # try stripping common suffixes like ".app"
    if t.endswith(".app") and t[:-4] in idx:
        return idx[t[:-4]]
    # Spotlight metadata has localized display names (e.g. /Applications/wpsoffice.app -> kMDItemDisplayName "WPS Office")
    try:
        q = (target or "").strip().replace("'", "\\'")
        if q:
            proc = subprocess.run(
                ["mdfind", f"kMDItemDisplayName == '{q}'c && kMDItemContentType == 'com.apple.application-bundle'"],
                capture_output=True, text=True, timeout=2.5,
            )
            for line in (proc.stdout or "").splitlines():
                p = line.strip()
                if p.endswith(".app") and os.path.isdir(p):
                    _APP_INDEX_CACHE[t] = p
                    return p
    except Exception:
        pass
    return None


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
    # fallback: locate installed .app by display/bundle-file name (e.g. "WPS Office" -> /Applications/wpsoffice.app)
    for nm in (t["name"], t["raw"]):
        p = _find_installed_app_path(nm) if nm else None
        if p:
            item = ("open -a(path)", ["open", "-a", p])
            if item not in attempts:
                attempts.append(item)
            break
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
    # Not found by name/bundle/path: run installed-app discovery command and try high-similarity matches
    try:
        suggestions = suggest_apps(t["raw"] or t["name"] or t["bundle"], limit=6)
    except Exception:
        suggestions = []
    for s in suggestions:
        if float(s.get("score", 0.0)) < 0.5:
            continue
        try:
            proc = subprocess.run(["open", "-a", s["path"]], capture_output=True, text=True, timeout=timeout_s)
            if proc.returncode == 0:
                return True, f"open -a(match:{s['name']})", ""
        except Exception:
            continue
    if suggestions:
        summary = "; ".join(f"{s['name']}({s['path']}, score={s['score']})" for s in suggestions[:5])
        last_err = (last_err or "open 失败") + f"；已用命令扫描本机应用，相近候选：{summary}"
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
