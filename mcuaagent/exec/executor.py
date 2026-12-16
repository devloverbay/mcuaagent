"""ActionExecutor: SafetyGuard -> AXPress (preferred) -> CGEvent click fallback, clipboard typing, open app.

Coordinates are recomputed at execution time from fresh window bounds and fresh AX position/size
(策划书 3.3.4 / 流程图 F3, F4).
"""
from __future__ import annotations

import time
from typing import Optional

from ..candidates import coords
from ..mac import apps, input as mac_input, windows
from ..mac import ax_tree as ax_reader
from ..models import ActionResult, Candidate, Observation, Plan, PlanStep
from ..safety.guard import SafetyDecision, SafetyGuard


class ActionExecutor:
    def __init__(self, cfg, guard: SafetyGuard):
        self.cfg = cfg
        self.guard = guard
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.text_wait_ms = int(get("verify.text_wait_ms", 300))
        self.paste_wait_s = float(get("verify.paste_wait_s", 0.35))
        self.display_index = max(1, int(get("obs.display", 1) or 1))  # controlled display (screen mode)
        self.select_all_before_type = bool(get("execution.select_all_before_type", False))
        # Smooth scroll / swipe defaults (config `scroll:`); per-call args override them.
        self.scroll_unit = str(get("scroll.unit", "line") or "line").lower()
        self.scroll_duration_s = float(get("scroll.duration_s", 0.0) or 0.0)
        self.scroll_speed = float(get("scroll.speed", 0.0) or 0.0)
        self.scroll_frequency = int(get("scroll.frequency", 60) or 60)
        # Freehand drawing defaults (config `draw:`)
        self.draw_duration_s = float(get("draw.duration_s", 0.0) or 0.0)
        self.draw_speed = float(get("draw.speed", 0.0) or 0.0)
        self.draw_frequency = int(get("draw.frequency", 60) or 60)
        self.draw_smooth = bool(get("draw.smooth", True))
        self.draw_stroke_pause_s = float(get("draw.stroke_pause_s", 0.06) or 0.0)
        default_canvas = get("draw.default_canvas_norm", [80.0, 160.0, 920.0, 900.0])
        try:
            self.draw_default_canvas = [float(v) for v in default_canvas][:4]
        except Exception:
            self.draw_default_canvas = [80.0, 160.0, 920.0, 900.0]
        if len(self.draw_default_canvas) != 4:
            self.draw_default_canvas = [80.0, 160.0, 920.0, 900.0]

    # ------------------------------------------------------------- safety
    def _resolve_safety(self, sd: SafetyDecision) -> tuple[bool, str, str]:
        if sd.decision == "allow":
            return True, "allow", sd.rule
        if sd.decision == "confirm":
            cb = self.guard.confirm_callback
            if cb is not None:
                try:
                    if cb(sd):
                        return True, "confirm", sd.rule
                except Exception:
                    pass
            return False, "block", sd.rule or "confirm_required"
        return False, "block", sd.rule

    @staticmethod
    def _blocked(type_: str, sd: SafetyDecision, candidate: Optional[Candidate] = None, blocked_rule: Optional[str] = None) -> ActionResult:
        rule = blocked_rule or sd.rule or "blocked"
        return ActionResult(
            type=type_,
            candidate_id=candidate.id if candidate else "",
            fingerprint=candidate.fingerprint if candidate else "",
            result="blocked",
            safety_decision="block",
            safety_rule=rule,
            error=f"{rule}: {sd.reason}" if sd.reason else rule,
        )

    # ------------------------------------------------------------- shortcut (key_* candidates)
    def _ensure_screen_app_active(self, obs: Optional[Observation], substeps: list[dict]) -> None:
        """Screen mode + multi-display: keyboard events go to the GLOBAL frontmost app, which may be MCUAAgent's GUI
        on the other display (or another app) instead of the app on the controlled display. Activate the controlled
        display's frontmost app (obs.app_pid) before pressing shortcut keys so e.g. ⌘W really closes its window."""
        if obs is None or getattr(obs, "mode", "window") != "screen":
            return
        want_pid = int(getattr(obs, "app_pid", 0) or 0)
        if not want_pid or want_pid == apps.dock_pid():
            return
        try:
            fa_now = windows.frontmost_app()
        except Exception:
            fa_now = {}
        activated = False
        if int(fa_now.get("pid") or 0) != want_pid:
            try:
                activated = bool(apps.activate_pid(want_pid))
            except Exception:
                activated = False
            substeps.append({"method": "activate_app", "pid": want_pid, "ok": activated})
        # multi-window apps: make the controlled display's window itself key (AXRaise), not just the app frontmost
        win = getattr(obs, "window", None)
        if win is not None:
            try:
                raised = bool(apps.raise_window(want_pid, win))
            except Exception:
                raised = False
            substeps.append({"method": "raise_window", "ok": raised, "title": (getattr(win, "title", "") or "")[:40]})
        if activated:
            time.sleep(0.12)

    def _run_shortcut(
        self,
        candidate: Candidate,
        obs: Observation,
        step: Optional[PlanStep] = None,
        plan: Optional[Plan] = None,
    ) -> ActionResult:
        """Execute a keyboard-shortcut candidate (source == "key", actions == ["KEY:<combo>"])."""
        t0 = time.perf_counter()
        combo = ""
        for a in candidate.actions:
            if isinstance(a, str) and a.startswith("KEY:"):
                combo = a[4:].strip()
                break
        if not combo:
            return ActionResult(type="press_key", candidate_id=candidate.id, fingerprint=candidate.fingerprint, result="failed",
                                error="shortcut_missing（候选没有快捷键定义）", latency_ms=int((time.perf_counter() - t0) * 1000))
        sd = self.guard.check_shortcut(combo, step, plan, obs)
        proceed, sdec, srule = self._resolve_safety(sd)
        if not proceed:
            res = self._blocked("press_key", sd, candidate, srule)
            res.text = combo
            res.latency_ms = int((time.perf_counter() - t0) * 1000)
            return res
        substeps: list[dict] = []
        self._ensure_screen_app_active(obs, substeps)
        try:
            mac_input.press_key(combo)
        except Exception as e:
            return ActionResult(type="press_key", candidate_id=candidate.id, fingerprint=candidate.fingerprint, method="cgEvent",
                                result="failed", safety_decision=sdec, safety_rule=srule, text=combo, steps=substeps,
                                error=f"按键失败: {e}", latency_ms=int((time.perf_counter() - t0) * 1000))
        if combo.strip().lower() in ("return", "enter") and step is not None and step.action_hint in ("type_and_send", "send"):
            self.guard.note_sent(plan, step, obs)
        return ActionResult(type="press_key", candidate_id=candidate.id, fingerprint=candidate.fingerprint, method="cgEvent",
                            result="ok", safety_decision=sdec, safety_rule=srule, text=combo, steps=substeps,
                            latency_ms=int((time.perf_counter() - t0) * 1000))

    # ------------------------------------------------------------- click
    def click_candidate(
        self,
        candidate: Candidate,
        obs: Observation,
        step: Optional[PlanStep] = None,
        plan: Optional[Plan] = None,
        action_type: str = "click",
    ) -> ActionResult:
        t0 = time.perf_counter()
        if candidate.source == "key":
            # keyboard shortcut candidates are executed as key presses, not clicks
            return self._run_shortcut(candidate, obs, step, plan)
        sd = self.guard.check_choice(candidate, step, plan, obs)
        proceed, sdec, srule = self._resolve_safety(sd)
        if not proceed:
            res = self._blocked(action_type, sd, candidate, srule)
            res.latency_ms = int((time.perf_counter() - t0) * 1000)
            return res

        screen_mode = getattr(obs, "mode", "window") == "screen"
        win = obs.window
        substeps: list[dict] = []

        def _fail(err: str, method: str = "") -> ActionResult:
            return ActionResult(type=action_type, candidate_id=candidate.id, fingerprint=candidate.fingerprint, result="failed",
                                method=method, safety_decision=sdec, safety_rule=srule, error=err, steps=substeps,
                                latency_ms=int((time.perf_counter() - t0) * 1000))

        if screen_mode:
            # 参照系 = 受控显示器的 bounds（每次重新读取，与候选生成时的 obs.screen_bounds 对照）
            bounds = windows.screen_rect(self.display_index)
            if bounds.w <= 1 or bounds.h <= 1:
                return _fail(f"no_screen（无法获取显示器 #{self.display_index} 的尺寸）")
            if candidate.ax_ref is not None:
                rect_global = ax_reader.get_position_size(candidate.ax_ref)
                if rect_global is None:
                    rect_global = candidate.bbox_pt
            else:
                sb = getattr(obs, "screen_bounds", None)
                if sb is None or abs(sb.x - bounds.x) > 2 or abs(sb.y - bounds.y) > 2 or abs(sb.w - bounds.w) > 2 or abs(sb.h - bounds.h) > 2:
                    return _fail("screen_frame_changed（屏幕分辨率/排列变化，需重新观测）")
                rect_global = candidate.bbox_pt
        else:
            if win is None:
                return _fail("no_window")
            fresh = windows.get_window_info(win.window_id)
            if fresh is None or fresh.bounds.w <= 1 or fresh.bounds.h <= 1:
                return _fail("window_not_found（窗口可能已关闭）")
            bounds = fresh.bounds
            if candidate.ax_ref is not None:
                rect_global = ax_reader.get_position_size(candidate.ax_ref)
                if rect_global is None:
                    rect_global = candidate.bbox_pt
            else:
                if not fresh.same_frame(win, tol=2.0):
                    return _fail("window_bounds_changed（窗口已移动/缩放，需重新观测）")
                rect_global = candidate.bbox_pt
        if rect_global is None:
            return _fail("no_geometry（候选缺少位置信息）")

        pn = coords.center_point_norm(rect_global, bounds)
        x_pt, y_pt = coords.norm_to_pt(pn[0], pn[1], bounds)
        point_norm = [round(pn[0], 1), round(pn[1], 1)]

        if screen_mode:
            # 候选来自后台可见窗口时，先把该 app 激活到前台（Dock 图标除外——点 Dock 图标本身才会激活目标 app），
            # 这样随后的 AXPress / 点击 / 剪贴板粘贴才会落到正确的 app。
            want_pid = int(candidate.pid or 0)
            fa_now = windows.frontmost_app()
            if want_pid and want_pid != int(fa_now.get("pid") or 0) and want_pid != apps.dock_pid():
                activated = apps.activate_pid(want_pid)
                substeps.append({"method": "activate_app", "pid": want_pid, "ok": activated})
                time.sleep(0.15)
                if candidate.ax_ref is not None:
                    refreshed = ax_reader.get_position_size(candidate.ax_ref)
                    if refreshed is not None:
                        rect_global = refreshed
                        pn = coords.center_point_norm(rect_global, bounds)
                        x_pt, y_pt = coords.norm_to_pt(pn[0], pn[1], bounds)
                        point_norm = [round(pn[0], 1), round(pn[1], 1)]
            # focus issue: an already-frontmost app with several windows may have a different key window; raise the
            # controlled display's window when the candidate belongs to it.
            if want_pid and screen_mode and win is not None and int(candidate.window_id or 0) == int(win.window_id):
                try:
                    raised = bool(apps.raise_window(want_pid, win))
                except Exception:
                    raised = False
                substeps.append({"method": "raise_window", "ok": raised, "title": (win.title or "")[:40]})
                if raised:
                    time.sleep(0.08)

        # 1) AXPress first (single left click only)
        if action_type == "click" and candidate.ax_ref is not None and "AXPress" in candidate.actions:
            ok, err = ax_reader.press(candidate.ax_ref)
            substeps.append({"method": "axpress", "ok": ok, "error": err})
            if ok:
                return ActionResult(type=action_type, candidate_id=candidate.id, fingerprint=candidate.fingerprint, point_norm=point_norm,
                                    method="axpress", result="ok", latency_ms=int((time.perf_counter() - t0) * 1000),
                                    safety_decision=sdec, safety_rule=srule, steps=substeps)

        # 2) Coordinate click fallback with occlusion check
        top = windows.hit_test_window_at(x_pt, y_pt)
        if screen_mode:
            expected_pid = int(candidate.pid or 0)
            occluded = ""
            if top is None:
                occluded = "no_window_at_point（点击位置当前没有窗口）"
            elif expected_pid and top.pid != expected_pid:
                occluded = f"occluded_by:{top.owner_name or top.pid}（window={top.window_id}）"
            if occluded:
                substeps.append({"method": "occlusion_check", "ok": False, "top_window": getattr(top, "window_id", 0), "top_owner": getattr(top, "owner_name", "")})
                return _fail(occluded, method="cgEvent")
        else:
            if top is not None and top.window_id != win.window_id and top.pid != win.pid:
                substeps.append({"method": "occlusion_check", "ok": False, "top_window": top.window_id, "top_owner": top.owner_name})
                return _fail(f"occluded_by:{top.owner_name or top.pid}（window={top.window_id}）", method="cgEvent")
        try:
            if action_type == "double_click":
                mac_input.mouse_click(x_pt, y_pt, button="left", clicks=2)
            elif action_type == "right_click":
                mac_input.mouse_click(x_pt, y_pt, button="right", clicks=1)
            else:
                mac_input.mouse_click(x_pt, y_pt, button="left", clicks=1)
        except Exception as e:
            return _fail(f"CGEvent 点击失败: {e}", method="cgEvent")
        substeps.append({"method": "cgEvent", "ok": True, "x_pt": round(x_pt, 1), "y_pt": round(y_pt, 1)})
        return ActionResult(type=action_type, candidate_id=candidate.id, fingerprint=candidate.fingerprint, point_norm=point_norm,
                            method="cgEvent", result="ok", latency_ms=int((time.perf_counter() - t0) * 1000),
                            safety_decision=sdec, safety_rule=srule, steps=substeps)

    # ------------------------------------------------------------- text
    def type_text(self, text: str, step: Optional[PlanStep], plan: Optional[Plan], obs: Optional[Observation]) -> ActionResult:
        t0 = time.perf_counter()
        sd = self.guard.check_text(text, step, plan, obs)
        proceed, sdec, srule = self._resolve_safety(sd)
        if not proceed:
            res = self._blocked("type_text", sd, None, srule)
            res.text = ""
            res.latency_ms = int((time.perf_counter() - t0) * 1000)
            return res
        clip = mac_input.Clipboard()
        snap = clip.snapshot()
        substeps: list[dict] = []
        try:
            clip.set_text(text)
            time.sleep(0.06)
            # screen mode: ⌘V must go to the controlled display's app/window, not to whatever is globally frontmost
            self._ensure_screen_app_active(obs, substeps)
            if self.select_all_before_type:
                # replace any leftover text in the focused field instead of appending to it (e.g. Calendar quick-event
                # input kept "回学校" from an earlier run, so typing "早八" produced "回学校早八")
                mac_input.press_key("cmd+a")
                time.sleep(0.04)
                substeps.append({"method": "select_all_before_type", "combo": "cmd+a", "ok": True})
            mac_input.press_key("cmd+v")
            time.sleep(max(0.05, self.text_wait_ms / 1000.0))
        except Exception as e:
            return ActionResult(type="type_text", method="clipboard", result="failed", safety_decision=sdec, safety_rule=srule,
                                steps=substeps, error=f"剪贴板粘贴失败: {e}", latency_ms=int((time.perf_counter() - t0) * 1000), text=text)
        finally:
            try:
                clip.restore(snap)
            except Exception:
                pass
        return ActionResult(type="type_text", method="clipboard", result="ok", safety_decision=sdec, safety_rule=srule,
                            steps=substeps, latency_ms=int((time.perf_counter() - t0) * 1000), text=text)

    # ------------------------------------------------------------- keys
    def press_key(self, combo: str, step: Optional[PlanStep], plan: Optional[Plan], obs: Optional[Observation]) -> ActionResult:
        t0 = time.perf_counter()
        sd = self.guard.check_key(combo, step, plan, obs)
        proceed, sdec, srule = self._resolve_safety(sd)
        if not proceed:
            res = self._blocked("press_key", sd, None, srule)
            res.latency_ms = int((time.perf_counter() - t0) * 1000)
            return res
        substeps: list[dict] = []
        self._ensure_screen_app_active(obs, substeps)
        try:
            mac_input.press_key(combo)
        except Exception as e:
            return ActionResult(type="press_key", method="cgEvent", result="failed", safety_decision=sdec, safety_rule=srule,
                                steps=substeps, error=f"按键失败: {e}", latency_ms=int((time.perf_counter() - t0) * 1000), text=combo)
        if combo.strip().lower() in ("return", "enter") and step is not None and step.action_hint in ("type_and_send", "send"):
            self.guard.note_sent(plan, step, obs)
        return ActionResult(type="press_key", method="cgEvent", result="ok", safety_decision=sdec, safety_rule=srule,
                            steps=substeps, latency_ms=int((time.perf_counter() - t0) * 1000), text=combo)

    # ------------------------------------------------------------- apps
    def open_app(self, target: str, step: Optional[PlanStep], plan: Optional[Plan], obs: Optional[Observation]) -> ActionResult:
        t0 = time.perf_counter()
        sd = self.guard.check_open_app(target)
        proceed, sdec, srule = self._resolve_safety(sd)
        if not proceed:
            res = self._blocked("open_app", sd, None, srule)
            res.latency_ms = int((time.perf_counter() - t0) * 1000)
            return res
        ok, method, err = apps.open_app(self.cfg, target)
        return ActionResult(
            type="open_app", method=method or "open", result="ok" if ok else "failed",
            safety_decision=sdec, safety_rule=srule, text=target, error="" if ok else err,
            latency_ms=int((time.perf_counter() - t0) * 1000),
        )

    # ------------------------------------------------------------- drawing
    def draw_strokes(
        self,
        strokes: list,
        obs: Observation,
        canvas_norm: Optional[list] = None,
        *,
        step: Optional[PlanStep] = None,
        plan: Optional[Plan] = None,
        duration_s: Optional[float] = None,
        speed: Optional[float] = None,
        smooth: Optional[bool] = None,
    ) -> ActionResult:
        """Draw JSON strokes with mouse-down/drag/up.

        strokes: [{"points": [[x,y],...] (0..1000 relative to canvas), "closed": bool, "smooth": bool}, ...]
        canvas_norm: [x0,y0,x1,y1] in the observation reference frame (norm1000) bounding the drawing area.
        """
        t0 = time.perf_counter()
        fake = Candidate(id="draw_1", source="draw", text="绘图笔画", role="AXDrawStroke",
                         fingerprint="draw|0|AXDrawStroke|strokes", rank=1)
        sd = self.guard.check_choice(fake, step, plan, obs) if hasattr(self.guard, "check_choice") else SafetyDecision("allow", "", "")
        proceed, sdec, srule = self._resolve_safety(sd)
        if not proceed:
            return self._blocked("draw", sd, fake, srule)
        if obs is None or getattr(obs, "screenshot", None) is None:
            return ActionResult(type="draw", method="cgEvent", result="failed", error="缺少当前观测/画布参照",
                                safety_decision=sdec, safety_rule=srule, latency_ms=0)
        frame = obs.frame_bounds()
        if frame is None or frame.w <= 1 or frame.h <= 1:
            return ActionResult(type="draw", method="cgEvent", result="failed", error="无法获取屏幕/窗口参照框",
                                safety_decision=sdec, safety_rule=srule, latency_ms=0)
        try:
            cn = [float(v) for v in (canvas_norm if canvas_norm is not None else self.draw_default_canvas)][:4]
        except Exception:
            cn = list(self.draw_default_canvas)
        if len(cn) != 4:
            cn = list(self.draw_default_canvas)
        x0, y0, x1, y1 = cn
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        x0, x1 = max(0.0, min(1000.0, x0)), max(0.0, min(1000.0, x1))
        y0, y1 = max(0.0, min(1000.0, y0)), max(0.0, min(1000.0, y1))
        if (x1 - x0) < 20 or (y1 - y0) < 20:
            x0, y0, x1, y1 = [float(v) for v in self.draw_default_canvas]
        canvas_px_pt = (frame.x + x0 / 1000.0 * frame.w, frame.y + y0 / 1000.0 * frame.h,
                        frame.x + x1 / 1000.0 * frame.w, frame.y + y1 / 1000.0 * frame.h)
        cw, ch = canvas_px_pt[2] - canvas_px_pt[0], canvas_px_pt[3] - canvas_px_pt[1]
        dur = self.draw_duration_s if duration_s is None else max(0.0, float(duration_s or 0.0))
        spd = self.draw_speed if speed is None else max(0.0, float(speed or 0.0))
        sm_default = self.draw_smooth if smooth is None else bool(smooth)
        substeps: list[dict] = []
        self._ensure_screen_app_active(obs, substeps)
        total_events = 0
        total_dur = 0.0
        drawn = 0
        try:
            for st in (strokes or []):
                if not isinstance(st, dict):
                    continue
                raw_pts = st.get("points") or []
                pts_global: list[tuple[float, float]] = []
                for p in raw_pts:
                    if not isinstance(p, (list, tuple)) or len(p) < 2:
                        continue
                    try:
                        lx, ly = float(p[0]), float(p[1])
                    except (TypeError, ValueError):
                        continue
                    lx = max(0.0, min(1000.0, lx))
                    ly = max(0.0, min(1000.0, ly))
                    pts_global.append((canvas_px_pt[0] + lx / 1000.0 * cw, canvas_px_pt[1] + ly / 1000.0 * ch))
                if len(pts_global) < 2:
                    continue
                closed = bool(st.get("closed", False)) and len(pts_global) >= 3
                sm = bool(st.get("smooth", sm_default))
                st_dur = st.get("duration_s")
                try:
                    st_dur = float(st_dur) if st_dur is not None else dur
                except (TypeError, ValueError):
                    st_dur = dur
                info = mac_input.draw_polyline(pts_global, closed=closed, smooth=sm, duration_s=st_dur, speed=spd,
                                               frequency=self.draw_frequency)
                total_events += int(info.get("events", 0))
                total_dur += float(info.get("duration_s", 0.0))
                drawn += 1
                substeps.append({"method": "draw_stroke", "index": drawn, "points": len(pts_global), "closed": closed,
                                 "smooth": sm, "events": info.get("events", 0), "duration_s": info.get("duration_s", 0.0),
                                 "distance": info.get("distance", 0.0)})
                if self.draw_stroke_pause_s > 0:
                    time.sleep(self.draw_stroke_pause_s)
        except Exception as e:
            return ActionResult(type="draw", method="cgEvent", result="failed", error=f"绘图失败: {e}",
                                safety_decision=sdec, safety_rule=srule, steps=substeps,
                                latency_ms=int((time.perf_counter() - t0) * 1000))
        if drawn == 0:
            return ActionResult(type="draw", method="cgEvent", result="failed", error="没有可绘制的有效笔画（strokes 为空或点数不足）",
                                safety_decision=sdec, safety_rule=srule, steps=substeps,
                                latency_ms=int((time.perf_counter() - t0) * 1000))
        canvas_rect = [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)]  # x,y,w,h norm1000
        substeps.insert(0, {"method": "draw_canvas", "canvas_norm": canvas_rect})
        summary = (f"strokes={drawn},events={total_events},canvas_norm={canvas_rect},"
                   f"duration={total_dur:.2f}s,speed={spd:g}px/s")
        return ActionResult(type="draw", method="cgEvent", result="ok", safety_decision=sdec, safety_rule=srule,
                            text=summary, latency_ms=int((time.perf_counter() - t0) * 1000), steps=substeps)

    # ------------------------------------------------------------- misc
    def scroll(
        self,
        dy: float,
        obs: Optional[Observation],
        dx: float = 0,
        *,
        duration_s: Optional[float] = None,
        speed: Optional[float] = None,
        unit: Optional[str] = None,
        move_to_window: bool = True,
    ) -> ActionResult:
        """Scroll/swipe with configurable duration and speed.

        - `duration_s`: spread the scroll over this many seconds (0 = single immediate CGEvent).
        - `speed`: >0 means total distance = speed × duration_s (unit/s), direction from (dy, dx);
          when speed=0 the given dy/dx are the total distance.
        Defaults come from config `scroll.duration_s` / `scroll.speed` / `scroll.unit` / `scroll.frequency`.
        """
        t0 = time.perf_counter()
        dur = self.scroll_duration_s if duration_s is None else max(0.0, float(duration_s or 0.0))
        spd = self.scroll_speed if speed is None else max(0.0, float(speed or 0.0))
        uni = str(unit or self.scroll_unit or "line").lower()
        if uni not in ("line", "pixel"):
            uni = "line"
        try:
            if move_to_window and obs is not None and getattr(obs, "window", None) is not None:
                b = obs.window.bounds
                mac_input.mouse_move(b.x + b.w / 2.0, b.y + b.h / 2.0, settle=0.03)
            events = mac_input.scroll(float(dy), float(dx), unit=uni, duration_s=dur, speed=spd,
                                      frequency=self.scroll_frequency)
            summary = f"dy={dy:g},dx={dx:g},unit={uni},duration={dur:g}s,speed={spd:g}/s,events={events}"
            return ActionResult(
                type="scroll", method="cgEvent", result="ok", text=summary,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                steps=[{"method": "scroll", "dy": float(dy), "dx": float(dx), "unit": uni,
                        "duration_s": dur, "speed": spd, "frequency": self.scroll_frequency, "events": events}],
            )
        except Exception as e:
            return ActionResult(type="scroll", method="cgEvent", result="failed", error=f"滑动失败: {e}",
                                latency_ms=int((time.perf_counter() - t0) * 1000))
