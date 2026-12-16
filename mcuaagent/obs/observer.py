"""Observer: screenshot + AX tree (+ optional OCR / DOM) -> Observation.

Two modes (obs.mode in config):
- "screen" (default): full-screen capture of the main display; reference frame = main display bounds
  (global points); AX trees of all visible app windows + Dock are merged; nodes covered by other
  windows are dropped; OCR fallback runs on the full screen.
- "window": legacy per-window capture (frontmost app main window); also used when observe() is called
  with an explicit app / pid / window_id.
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Optional

from ..candidates.builder import is_interactive_node
from ..constants import TEXT_INPUT_ROLES
from ..mac import apps as mac_apps
from ..mac import capture, windows
from ..mac.ax_tree import AXTreeReader
from ..mac.browser import CHROME_BUNDLES, ChromeCDPProbe
from ..mac.ocr import OCRReader, ocr_item_to_global_rect
from ..models import AXNode, AXTree, Observation, ObservationError, Rect, WindowInfo
from ..verify.rules import a_hash, a_hash_hex, hamming, image_digest

OWN_GUI_TITLE_PREFIX = "MCUAAgent v"
# Top-level menu-bar / open-menu items live outside normal window content; they must not count as "rich AX
# content" when deciding whether OCR fallback is needed for a sparse window.
MENU_BAR_ROLES = ("AXMenuBar", "AXMenuBarItem", "AXMenuItem", "AXMenu")


def should_use_ocr(interactive_count: int, ax_node_count: int, dom_count: int, has_rich_ax_text: bool, n_sparse: int) -> bool:
    """OCR fallback trigger (策划书 3.3.3).

    - few interactive AX+DOM nodes (< n_sparse) or a completely empty tree -> OCR
    - EXCEPT when AX already exposes a long text area value (Terminal/iTerm/editors): the text is
      readable from AXValue, OCR would only add latency and duplicate candidates.
    """
    sparse = interactive_count < n_sparse or (ax_node_count == 0 and dom_count == 0)
    return bool(sparse and not has_rich_ax_text)


def _overlap_area(a: Rect, b: Rect) -> float:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.right, b.right), min(a.bottom, b.bottom)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def is_own_gui_window(w: WindowInfo) -> bool:
    title = w.title or ""
    return title.startswith(OWN_GUI_TITLE_PREFIX) and "GUI Agent" in title


class Observer:
    def __init__(self, cfg, ax_reader: Optional[AXTreeReader] = None, ocr_reader=None, browser_probe=None):
        self.cfg = cfg
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.ax_reader = ax_reader or AXTreeReader(
            max_nodes=int(get("runtime.ax_max_nodes", 2000)),
            max_depth=int(get("runtime.ax_max_depth", 20)),
            call_timeout_ms=int(get("runtime.ax_call_timeout_ms", 300)),
            tree_timeout_ms=int(get("runtime.ax_tree_timeout_ms", 800)),
            include_menu_bar=bool(get("runtime.ax_include_menu_bar", False)),
        )
        self.mode = str(get("obs.mode", "screen") or "screen").lower()
        self.display_index = max(1, int(get("obs.display", 1) or 1))  # 1 = main display, 2 = second display ...
        self.screen_max_apps = int(get("obs.screen_max_apps", 5))
        self.screen_ax_per_app_nodes = int(get("obs.screen_ax_per_app_nodes", 600))
        self.screen_ax_total_timeout_ms = int(get("obs.screen_ax_total_timeout_ms", 1500))
        # Background (non-frontmost) apps get a smaller AX time budget: a slow background app (e.g. WeCom/Electron)
        # otherwise burns the full per-app timeout on EVERY observation. 0 = old behaviour (no special cap).
        self.screen_ax_bg_timeout_ms = int(get("obs.screen_ax_bg_timeout_ms", 300) or 0)
        self.obs_parallel = bool(get("obs.parallel", True))  # P0-3: screenshot capture ∥ AX tree reading
        self.screen_min_visible_ratio = float(get("obs.screen_min_visible_ratio", 0.15))
        self.screen_min_window_w = int(get("obs.screen_min_window_w", 120))
        self.screen_min_window_h = int(get("obs.screen_min_window_h", 80))
        self.include_dock = bool(get("obs.include_dock", True))
        self.exclude_own_gui = bool(get("obs.exclude_own_gui", True))

        self.ocr_enabled = bool(get("ocr.enabled", True)) and ocr_reader is not False
        if ocr_reader is False:
            self.ocr_reader = None
        elif ocr_reader is not None:
            self.ocr_reader = ocr_reader
        elif self.ocr_enabled:
            self.ocr_reader = OCRReader(
                languages=get("ocr.languages", ["zh-Hans", "en-US"]),
                recognition_level=str(get("ocr.recognition_level", "accurate")),
                max_side=int(get("ocr.max_side", 1400)),
                min_confidence=float(get("ocr.min_confidence", 0.25)),
                max_lines=int(get("ocr.max_lines", 120)),
            )
        else:
            self.ocr_reader = None
        self.n_sparse = int(get("runtime.n_sparse", 5))
        self.ocr_rich_text_min_len = int(get("ocr.rich_ax_text_min_len", 80))
        self.capture_timeout_s = float(get("obs.capture_timeout_s", 5.0))
        self.browser_enabled = bool(get("browser.enabled", False))
        if browser_probe is not None:
            self.browser_probe = browser_probe
        elif self.browser_enabled:
            self.browser_probe = ChromeCDPProbe(str(get("browser.cdp_url", "http://127.0.0.1:9222")), timeout_s=float(get("browser.timeout_s", 2.0)))
        else:
            self.browser_probe = None
        self._ocr_cache: dict = {}

    # -------------------------------------------------------------- app lookup
    def find_running_app(self, name: str) -> Optional[dict]:
        t = mac_apps.resolve_app(self.cfg, name)
        low = name.strip().lower()
        for app in windows.running_apps():
            if int(app.get("pid", 0)) <= 0:
                continue
            b, n = app["bundle_id"].lower(), app["name"].lower()
            if t["bundle"] and b == t["bundle"].lower():
                return app
            if t["name"] and n == t["name"].lower():
                return app
            if low and low in (b, n):
                return app
        # Fallback: window owners whose process was not listed correctly by NSWorkspace (e.g. Safari pid).
        seen: set[int] = set()
        for w in windows.list_windows(on_screen_only=False):
            if w.pid in seen or w.pid <= 0 or w.owner_name in ("Window Server", "Dock", "程序坞"):
                continue
            seen.add(w.pid)
            info = windows.app_info_for_pid(w.pid, fallback_name=w.owner_name)
            b, n = str(info.get("bundle_id") or "").lower(), str(info.get("name") or w.owner_name).lower()
            if t["bundle"] and b == t["bundle"].lower():
                return info
            if (t["name"] and n == t["name"].lower()) or (low and low in (b, n)):
                return info
        return None

    # -------------------------------------------------------------- OCR helper
    def _ocr_nodes(self, img, frame: Rect) -> tuple[list[AXNode], int]:
        if self.ocr_reader is None:
            return [], 0
        t0 = time.perf_counter()
        try:
            items = self.ocr_reader.recognize(img)
        except Exception:
            return [], int((time.perf_counter() - t0) * 1000)
        nodes: list[AXNode] = []
        for i, it in enumerate(items):
            rect = ocr_item_to_global_rect(it, frame)
            nodes.append(
                AXNode(
                    index=i, role="AXOCRText", title=it.text, bbox_pt=rect, enabled=True, actions=[],
                    depth=0, source="ocr", confidence=it.confidence,
                )
            )
        return nodes, int((time.perf_counter() - t0) * 1000)

    # ============================================================== SCREEN MODE
    def _observe_screen(self, phase: str, img=None, capture_ms: int = 0, extra_timings: Optional[dict] = None) -> Observation:
        t_all = time.perf_counter()
        scr = windows.screen_rect(self.display_index)
        if scr.w <= 1 or scr.h <= 1:
            raise ObservationError(f"无法获取显示器 #{self.display_index} 的尺寸")
        timings: dict = {"display_index": self.display_index}
        if extra_timings:
            timings.update(extra_timings)

        # ---- window stack / app metadata / AX targets (cheap; lets the AX read overlap the screenshot capture)
        wins = windows.list_windows(on_screen_only=True)
        stack = [w for w in wins if w.alpha > 0.05 and _overlap_area(w.bounds, scr) > 0]
        mypid = os.getpid()
        run_meta = {a["pid"]: a for a in windows.running_apps() if int(a.get("pid", 0)) > 0}
        # Some apps (e.g. Safari on newer macOS, reported with pid -1 by NSWorkspace) are missing / have no
        # bundle id in the pid-keyed list: resolve pid -> bundle by process path for window owners.
        for w in stack:
            meta = run_meta.get(w.pid)
            if meta is None or not meta.get("bundle_id"):
                if w.pid != mypid:
                    info = windows.app_info_for_pid(w.pid, fallback_name=w.owner_name)
                    if info.get("bundle_id") or meta is None:
                        run_meta[w.pid] = {**info, "name": info.get("name") or w.owner_name}
        timings["screen_apps_visible"] = sum(1 for w in stack if w.layer == 0)
        # Windows with kCGWindowSharingState == 0 opt out of screen capture: the screenshot shows whatever is
        # behind them (desktop / other apps), not their content. Their AX nodes are still real, but pixels aren't.
        protected = [
            w for w in stack
            if w.layer == 0 and int(getattr(w, "sharing_state", 1)) == 0 and w.pid != mypid
            and not (self.exclude_own_gui and is_own_gui_window(w))
            and _overlap_area(w.bounds, scr) >= 0.01 * scr.w * scr.h
        ]
        protected_labels = []
        for w in protected:
            label = f"{w.owner_name}: {w.title}".strip(": ") if w.title else (w.owner_name or f"pid {w.pid}")
            if label not in protected_labels:
                protected_labels.append(label)
        timings["protected_windows"] = protected_labels

        # Front-to-back order with window layers as the primary key: higher layer = above lower layer
        # (Dock layer 20 / menu bar 24 / popups above normal layer-0 windows), then CGWindowList order.
        ordered = [w for _, w in sorted(enumerate(stack), key=lambda p: (-p[1].layer, p[0]))]

        def top_window_at(x: float, y: float) -> Optional[WindowInfo]:
            for w in ordered:
                if w.bounds.contains_point(x, y):
                    return w
            return None

        def _is_normal_app_window(w: WindowInfo) -> bool:
            if w.layer != 0 or w.alpha <= 0.05:
                return False
            if w.bounds.w < self.screen_min_window_w or w.bounds.h < self.screen_min_window_h:
                return False
            if w.pid == mypid:
                return False
            if self.exclude_own_gui and is_own_gui_window(w):
                return False
            if w.bounds.area > 0 and _overlap_area(w.bounds, scr) / w.bounds.area < self.screen_min_visible_ratio:
                return False
            return True

        # ---- "frontmost app" of the CONTROLLED display = owner of its frontmost normal window.
        # With multiple displays the MCUAAgent GUI can stay visible/active on another display, making the global
        # NSWorkspace.frontmostApplication point at MCUAAgent itself; the controlled display's own window stack
        # is the right source for its app / window state.
        top_win = next((w for w in ordered if _is_normal_app_window(w)), None)
        if top_win is not None:
            meta = run_meta.get(top_win.pid) or {}
            fa = {"pid": int(top_win.pid), "bundle_id": str(meta.get("bundle_id") or ""), "name": str(meta.get("name") or top_win.owner_name or "")}
            same_pid = [w for w in ordered if w.pid == top_win.pid and _is_normal_app_window(w)]
            front_win = max(same_pid, key=lambda w: _overlap_area(w.bounds, scr))
        else:
            finder = next((a for a in run_meta.values() if a.get("bundle_id") == "com.apple.finder"), None)
            if finder is not None:
                fa = {"pid": int(finder["pid"]), "bundle_id": "com.apple.finder", "name": finder.get("name", "Finder")}
            else:
                fa = windows.frontmost_app()
            front_win = None

        # ---- which processes to read: pids owning visible layer-0 windows on the controlled display, + Dock
        app_order: list[int] = []
        for w in stack:
            if not _is_normal_app_window(w):
                continue
            if w.pid not in app_order:
                if len(app_order) >= self.screen_max_apps:
                    continue
                app_order.append(w.pid)
        dock_pid = next((a["pid"] for a in run_meta.values() if a.get("bundle_id") == "com.apple.dock"), 0)
        targets: list[tuple[int, dict]] = [(pid, run_meta.get(pid, {"pid": pid, "bundle_id": "", "name": ""})) for pid in app_order]
        if self.include_dock and dock_pid and dock_pid != mypid and dock_pid not in app_order:
            targets.append((dock_pid, run_meta.get(dock_pid, {"pid": dock_pid, "bundle_id": "com.apple.dock", "name": "Dock"})))

        # ---- read AX trees within the total budget (frontmost app first, then Dock)
        def _read_ax():
            t_ax = time.perf_counter()
            deadline = t_ax + self.screen_ax_total_timeout_ms / 1000.0
            raw_nodes: list[AXNode] = []
            app_meta: list[dict] = []
            any_truncated = False
            for ti, (pid, meta) in enumerate(targets):
                remaining_ms = self.screen_ax_total_timeout_ms - (time.perf_counter() - t_ax) * 1000.0
                if remaining_ms <= 30:
                    break
                per_app_timeout = self.ax_reader.tree_timeout_ms
                if ti > 0 and self.screen_ax_bg_timeout_ms > 0:
                    # targets[0] is the frontmost app of the controlled display; later ones are background apps/Dock
                    per_app_timeout = min(per_app_timeout, self.screen_ax_bg_timeout_ms)
                ta = time.perf_counter()
                try:
                    tree = self.ax_reader.read(
                        int(pid), str(meta.get("bundle_id", "")), str(meta.get("name", "")),
                        max_nodes=min(self.screen_ax_per_app_nodes, self.ax_reader.max_nodes),
                        tree_timeout_ms=int(max(60, min(remaining_ms, per_app_timeout))),
                    )
                except Exception as e:  # never let one misbehaving app break screen observation
                    tree = AXTree(error=f"AX 读取异常: {e}", app_pid=int(pid))
                ms = int((time.perf_counter() - ta) * 1000)
                any_truncated = any_truncated or tree.truncated
                app_meta.append({
                    "pid": int(pid), "bundle": str(meta.get("bundle_id", "")), "name": str(meta.get("name", "")),
                    "nodes": len(tree.nodes), "truncated": tree.truncated, "error": tree.error, "ms": ms,
                    "menu_skipped": tree.skipped_menu_bars,
                })
                for n in tree.nodes:
                    n.pid = int(pid)
                    raw_nodes.append(n)
            ax_ms = int((time.perf_counter() - t_ax) * 1000)
            return raw_nodes, app_meta, any_truncated, ax_ms

        def _capture():
            t0 = time.perf_counter()
            im = capture.capture_screen_pil(timeout_s=self.capture_timeout_s, display_index=self.display_index)
            return im, int((time.perf_counter() - t0) * 1000)

        parallel_used = False
        if img is not None:
            raw_nodes, app_meta, any_truncated, ax_ms = _read_ax()
        elif self.obs_parallel:
            parallel_used = True
            # P0-3: screenshot capture and AX tree reading run concurrently; total ≈ max(capture, AX) (+ OCR below)
            pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mcuaagent-obs")
            try:
                f_cap = pool.submit(_capture)
                f_ax = pool.submit(_read_ax)
                try:
                    img, capture_ms = f_cap.result()
                except Exception as e:
                    f_ax.cancel()
                    if isinstance(e, ObservationError):
                        raise
                    raise ObservationError(f"截屏失败: {e}")
                try:
                    raw_nodes, app_meta, any_truncated, ax_ms = f_ax.result()
                except Exception as e:  # AX thread should not fail (per-app errors are captured); degrade gracefully
                    raw_nodes, app_meta, any_truncated, ax_ms = [], [{
                        "pid": 0, "bundle": "", "name": "", "nodes": 0, "truncated": False,
                        "error": f"AX 线程异常: {e}", "ms": 0, "menu_skipped": 0}], False, 0
            finally:
                pool.shutdown(wait=False)
        else:
            img, capture_ms = _capture()
            raw_nodes, app_meta, any_truncated, ax_ms = _read_ax()
        timings["capture_ms"] = capture_ms
        timings["ax_ms"] = ax_ms
        timings["ax_apps"] = app_meta
        timings["ax_nodes_raw"] = len(raw_nodes)
        timings["obs_parallel"] = bool(parallel_used)

        # ---- drop nodes covered by another window; assign owning window ids
        nodes: list[AXNode] = []
        for n in raw_nodes:
            if n.bbox_pt is None:
                nodes.append(n)
                continue
            cx, cy = n.bbox_pt.center
            top = top_window_at(cx, cy)
            if n.role == "AXMenuBarItem":
                # The menu bar strip belongs to the Window Server's "Menubar" window (layer 24, another pid),
                # not to the app owning the AXMenuBarItem, so the plain same-pid occlusion rule would drop it.
                on_bar = (top is not None and top.owner_name == "Window Server") or (top is None and scr.contains_point(cx, cy))
                if not on_bar:
                    continue  # covered by another app window / own GUI window
                if top is not None:
                    n.window_id = top.window_id
                nodes.append(n)
                continue
            if top is None or top.pid != n.pid:
                continue  # occluded by another app / off-screen (e.g. auto-hidden Dock)
            n.window_id = top.window_id
            nodes.append(n)
        for i, n in enumerate(nodes):
            n.index = i
        merged = AXTree(
            nodes=nodes, truncated=any_truncated, elapsed_ms=ax_ms, error="", app_pid=int(fa.get("pid") or 0),
            skipped_menu_bars=sum(m.get("menu_skipped", 0) for m in app_meta),
        )
        timings["ax_nodes"] = len(nodes)

        # ---- OCR fallback: evaluate sparsity on real app content (Dock icons / menu-bar items must not mask a
        # sparse app: e.g. Calendar's quick-event popup exposes no AX controls, while 7 AXMenuBarItems would
        # otherwise push interactive_count >= n_sparse and suppress OCR for the actual window)
        interactive = sum(1 for n in nodes if n.source == "ax" and n.pid != dock_pid
                          and n.role not in MENU_BAR_ROLES and is_interactive_node(n))
        timings["interactive_ax_dom"] = interactive
        rich_ax_text = any(
            n.source == "ax" and n.pid != dock_pid and n.role in TEXT_INPUT_ROLES and len(n.value or "") >= self.ocr_rich_text_min_len
            for n in nodes
        )
        timings["rich_ax_text"] = rich_ax_text
        use_ocr = should_use_ocr(interactive, len(nodes), 0, rich_ax_text, self.n_sparse)
        timings["ocr_triggered"] = use_ocr
        timings["dock_pid"] = dock_pid
        timings["dock_included"] = any(m["pid"] == dock_pid for m in app_meta)

        obs = Observation(
            phase=phase, obs_id=f"obs_{int(time.time() * 1000)}_{phase}"[:40],
            app_pid=int(fa.get("pid") or 0), app_bundle=str(fa.get("bundle_id") or ""), app_name=str(fa.get("name") or ""),
            window=front_win, mode="screen", screen_bounds=scr, windows=stack[:30],
            capture_protected=protected_labels,
            screenshot=img, screenshot_phash=a_hash_hex(img), ax=merged, dom_nodes=[], timing_ms=timings,
        )

        if self.ocr_enabled and use_ocr:
            key = (image_digest(img), "screen", round(scr.x), round(scr.y), round(scr.w), round(scr.h))
            cached = self._ocr_cache.get(key)
            if cached is not None:
                raw_ocr, ocr_ms = cached[0], 0  # cache stores (nodes, ocr_ms)
            else:
                pseudo = WindowInfo(window_id=0, pid=0, owner_name="", title="screen", layer=0, bounds=scr)
                raw_ocr, ocr_ms = self._ocr_nodes(img, scr)
                if len(self._ocr_cache) > 40:
                    self._ocr_cache.clear()
                self._ocr_cache[key] = (raw_ocr, ocr_ms)
            # If the AX tree exposed the menu bar entries, OCR text inside the menu bar strip is redundant and
            # harmful: macOS OCR often merges 「Safari浏览器 文件 编辑显示历史记录」 into ONE line whose center lands
            # on the wrong menu (clicking it opens 编辑 instead of the Safari app menu). Drop those OCR nodes.
            bar_boxes = [n2.bbox_pt for n2 in merged.nodes if n2.role == "AXMenuBarItem" and n2.bbox_pt is not None]
            bar_bottom = max((b.bottom for b in bar_boxes), default=0.0)
            if bar_bottom > 1 and bar_bottom <= 80:
                timings["menu_bar_ax_items"] = sum(1 for n2 in merged.nodes if n2.role == "AXMenuBarItem")
            ocr_nodes: list[AXNode] = []
            for n in raw_ocr:
                c = copy.copy(n)
                if c.bbox_pt is not None:
                    if bar_bottom > 1 and bar_bottom <= 80 and c.bbox_pt.center[1] <= bar_bottom + 1.0:
                        continue  # menu bar text is covered by exact AXMenuBarItem candidates
                    tw = top_window_at(*c.bbox_pt.center)
                    if tw is None or tw.pid == mypid or (self.exclude_own_gui and is_own_gui_window(tw)):
                        continue  # text drawn on desktop / covered by our own window
                    if int(getattr(tw, "sharing_state", 1)) == 0:
                        # The pixels here belong to whatever is *behind* this capture-protected window
                        # (desktop widgets etc.) - they must not become candidates attributed to it.
                        continue
                    c.pid = tw.pid
                    c.window_id = tw.window_id
                ocr_nodes.append(c)
            for i, c in enumerate(ocr_nodes):
                c.index = len(nodes) + i
            obs.ocr_nodes = ocr_nodes
            obs.ocr_used = True
            obs.ocr_elapsed_ms = ocr_ms
            timings["ocr_ms"] = ocr_ms
            timings["ocr_nodes"] = len(ocr_nodes)
        obs.timing_ms["observe_total_ms"] = int((time.perf_counter() - t_all) * 1000)
        return obs

    def _observe_after_screen(self, phase: str, settle_ms: int, stable_poll_ms: int, stable_max_ms: int, stable_hamming: int) -> Observation:
        t_all = time.perf_counter()
        t_s = time.perf_counter()
        time.sleep(max(0, settle_ms) / 1000.0)
        settle_actual = int((time.perf_counter() - t_s) * 1000)
        t0 = time.perf_counter()
        img = capture.capture_screen_pil(timeout_s=self.capture_timeout_s, display_index=self.display_index)
        cap_ms = int((time.perf_counter() - t0) * 1000)
        h = a_hash(img)
        t_stable = time.perf_counter()
        while (time.perf_counter() - t_stable) * 1000.0 < stable_max_ms and stable_max_ms > 0:
            time.sleep(max(0, stable_poll_ms) / 1000.0)
            try:
                tc = time.perf_counter()
                img2 = capture.capture_screen_pil(timeout_s=self.capture_timeout_s, display_index=self.display_index)
                cap2 = int((time.perf_counter() - tc) * 1000)
            except ObservationError:
                break
            h2 = a_hash(img2)
            if hamming(h, h2) <= stable_hamming:
                img, h, cap_ms = img2, h2, cap2
                break
            img, h, cap_ms = img2, h2, cap2
        stable_actual = int((time.perf_counter() - t_stable) * 1000)
        obs = self._observe_screen(phase, img=img, capture_ms=cap_ms,
                                   extra_timings={"settle_ms": settle_actual, "stable_ms": stable_actual})
        obs.timing_ms["observe_total_ms"] = int((time.perf_counter() - t_all) * 1000)
        return obs

    # ============================================================== WINDOW MODE (legacy)
    def _build(self, full: dict, win: WindowInfo, img, phase: str) -> Observation:
        timings = dict(full.get("timing_ms", {}))
        obs_id = f"obs_{int(time.time() * 1000)}_{phase}"
        obs = Observation(
            phase=phase, obs_id=obs_id[:40], app_pid=full["pid"], app_bundle=full["bundle_id"], app_name=full["name"],
            window=win, mode="window", screen_bounds=win.bounds, windows=[win] + [w for w in full.get("windows", []) if w.window_id != win.window_id],
            screenshot=img, screenshot_phash=a_hash_hex(img), dom_nodes=full.get("dom_nodes", []), timing_ms=timings,
        )
        # AX tree (window mode: only the target app)
        t0 = time.perf_counter()
        tree = self.ax_reader.read(full["pid"], full["bundle_id"], full["name"])
        timings["ax_ms"] = int((time.perf_counter() - t0) * 1000)
        for n in tree.nodes:
            n.pid = int(full["pid"])
            if n.bbox_pt is not None and n.window_id == 0:
                n.window_id = win.window_id
        obs.ax = tree
        timings["ax_nodes"] = len(tree.nodes)

        interactive = 0
        for n in tree.nodes:
            if n.source == "ax" and is_interactive_node(n):
                interactive += 1
        for n in obs.dom_nodes:
            if is_interactive_node(n):
                interactive += 1
        timings["interactive_ax_dom"] = interactive

        rich_ax_text = any(
            n.source == "ax" and n.role in TEXT_INPUT_ROLES and len(n.value or "") >= self.ocr_rich_text_min_len
            for n in tree.nodes
        )
        timings["rich_ax_text"] = rich_ax_text
        use_ocr = should_use_ocr(interactive, len(tree.nodes), len(obs.dom_nodes), rich_ax_text, self.n_sparse)
        timings["ocr_triggered"] = use_ocr
        if self.ocr_enabled and use_ocr:
            key = (
                image_digest(img), "window",
                round(win.bounds.x), round(win.bounds.y), round(win.bounds.w), round(win.bounds.h),
            )
            cached = self._ocr_cache.get(key)
            if cached is not None:
                nodes, ocr_ms = cached[0], 0  # cache stores (nodes, ocr_ms)
            else:
                nodes, ocr_ms = self._ocr_nodes(img, win.bounds)
                if len(self._ocr_cache) > 40:
                    self._ocr_cache.clear()
                self._ocr_cache[key] = (nodes, ocr_ms)
            for n in nodes:
                n.window_id = win.window_id
            obs.ocr_nodes = nodes
            obs.ocr_used = True
            obs.ocr_elapsed_ms = ocr_ms
            timings["ocr_ms"] = ocr_ms
        obs.timing_ms = timings
        return obs

    def _dom_nodes(self, bundle_id: str) -> list[AXNode]:
        if self.browser_probe is None:
            return []
        if bundle_id not in CHROME_BUNDLES:
            return []
        t0 = time.perf_counter()
        nodes = self.browser_probe.collect()
        self._last_dom_ms = int((time.perf_counter() - t0) * 1000)
        return nodes

    # ============================================================== public API
    def observe(
        self,
        phase: str = "before",
        *,
        app: Optional[str] = None,
        pid: Optional[int] = None,
        window_id: Optional[int] = None,
    ) -> Observation:
        if self.mode == "screen" and app is None and pid is None and window_id is None:
            return self._observe_screen(phase)
        t_all = time.perf_counter()
        fa = windows.frontmost_app()
        if pid is None and window_id is None:
            if app:
                found = self.find_running_app(app)
                if found is None:
                    raise ObservationError(f"应用未运行：{app}")
                full = found
            else:
                full = fa
        elif pid is not None:
            full = next((a for a in windows.running_apps() if a["pid"] == int(pid)), {"pid": int(pid), "bundle_id": "", "name": phase})
            full = {"pid": full["pid"], "bundle_id": full["bundle_id"], "name": full["name"]}
        else:
            full = fa

        if window_id is not None:
            win = windows.get_window_info(int(window_id))
        else:
            win = windows.pick_main_window(int(full["pid"]))
        if win is None:
            raise ObservationError(f"应用「{full.get('name') or full.get('pid')}」没有可观测的普通窗口（可能最小化或未打开窗口）")
        if int(full.get("pid") or 0) != win.pid:
            full = {"pid": win.pid, "bundle_id": "", "name": win.owner_name}
        if not full.get("bundle_id"):
            info = windows.app_info_for_pid(win.pid, fallback_name=full.get("name") or win.owner_name,
                                            fallback_bundle=full.get("bundle_id", ""))
            full = {"pid": win.pid, "bundle_id": info.get("bundle_id", ""), "name": full.get("name") or info.get("name") or win.owner_name}
        full = dict(full)

        t0 = time.perf_counter()
        img = capture.capture_pil(win.window_id, timeout_s=self.capture_timeout_s)
        cap_ms = int((time.perf_counter() - t0) * 1000)

        self._last_dom_ms = 0
        dom = self._dom_nodes(full.get("bundle_id", "")) if window_id is None else []
        timing = {"capture_ms": cap_ms, "dom_ms": self._last_dom_ms}
        full["dom_nodes"] = dom
        full["timing_ms"] = timing
        obs = self._build(full, win, img, phase)
        obs.timing_ms["observe_total_ms"] = int((time.perf_counter() - t_all) * 1000)
        return obs

    def observe_after(
        self,
        phase: str = "after",
        *,
        settle_ms: Optional[int] = None,
        stable_poll_ms: Optional[int] = None,
        stable_max_ms: Optional[int] = None,
        stable_hamming: Optional[int] = None,
        app_hint: Optional[str] = None,
        fast: bool = False,
    ) -> Observation:
        """Wait for the screen to settle after an action, then observe again (screen or window mode).

        fast=True (P0-6): for actions whose strong rule is driven by AX / app state (type_text, matched open_app),
        use the shorter `verify.settle_ms_strong` / `verify.stable_max_ms_strong` (default 80 / 0 ms).
        """
        get = self.cfg.get if hasattr(self.cfg, "get") else (lambda k, d=None: d)
        use_fast = bool(fast and get("verify.fast_strong_pass", True))
        if settle_ms is None:
            settle_ms = int(get("verify.settle_ms_strong", 80)) if use_fast else int(get("verify.settle_ms", 220))
        if stable_poll_ms is None:
            stable_poll_ms = int(get("verify.stable_poll_ms", 150))
        if stable_max_ms is None:
            stable_max_ms = int(get("verify.stable_max_ms_strong", 0)) if use_fast else int(get("verify.stable_max_ms", 500))
        stable_hamming = int(stable_hamming if stable_hamming is not None else get("verify.stable_hash_hamming", 2))
        if self.mode == "screen":
            return self._observe_after_screen(phase, settle_ms, stable_poll_ms, stable_max_ms, stable_hamming)
        t_all = time.perf_counter()
        t_s = time.perf_counter()
        time.sleep(max(0, settle_ms) / 1000.0)
        settle_actual = int((time.perf_counter() - t_s) * 1000)

        def snapshot():
            fa = None
            win = None
            if app_hint:
                found = self.find_running_app(app_hint)
                if found:
                    w = windows.pick_main_window(int(found["pid"]))
                    if w is not None:
                        fa = {"pid": found["pid"], "bundle_id": found.get("bundle_id", ""), "name": found.get("name", "")}
                        win = w
            if win is None:
                fa = windows.frontmost_app()
                win = windows.pick_main_window(int(fa["pid"])) if fa.get("pid") else None
            if win is None:
                raise ObservationError("执行后没有可观测的前台窗口")
            img = capture.capture_pil(win.window_id, timeout_s=self.capture_timeout_s)
            return fa, win, img

        fa, win, img = snapshot()
        h = a_hash(img)
        t_stable = time.perf_counter()
        while (time.perf_counter() - t_stable) * 1000.0 < stable_max_ms and stable_max_ms > 0:
            time.sleep(max(0, stable_poll_ms) / 1000.0)
            try:
                fa2, win2, img2 = snapshot()
            except ObservationError:
                break
            h2 = a_hash(img2)
            if win2.window_id == win.window_id and hamming(h, h2) <= stable_hamming:
                fa, win, img, h = fa2, win2, img2, h2
                break
            fa, win, img, h = fa2, win2, img2, h2

        full = {"pid": fa["pid"], "bundle_id": fa.get("bundle_id", ""), "name": fa.get("name", "")}
        self._last_dom_ms = 0
        stable_actual = int((time.perf_counter() - t_stable) * 1000)
        full["dom_nodes"] = self._dom_nodes(full.get("bundle_id", ""))
        full["timing_ms"] = {"dom_ms": self._last_dom_ms, "settle_ms": settle_actual, "stable_ms": stable_actual}
        obs = self._build(full, win, img, phase)
        obs.timing_ms["observe_total_ms"] = int((time.perf_counter() - t_all) * 1000)
        return obs
