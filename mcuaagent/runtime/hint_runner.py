"""Async Hint Pipeline runner (new three-API architecture, pure-coordinate clicking).

Roles:
  * Planner API (LLMPlanner): start + replan only.
  * Predictor API (`PredictorAPIClient`): goal + plan + executed + latest screenshot -> structured hint TEXT +
    step_index / task_complete / needs_replan / prev_step_ok. Never coordinates.
  * Local async Executor loop: receives hint, calls the separate 执行 API asynchronously, performs the local OS
    action (SafetyGuard + single-writer), waits settle, decides step success by screenshot comparison (ROI pixel
    diff + window/app/title change + delayed recheck), records executed, asks Predictor again; on failure asks
    Predictor again (or replan after repeated identical failures / max_hints).
  * 执行 API (`ExecutionAPIClient`): only hint + one screenshot (+ brief previous attempts) -> action + norm1000 point;
    pure coordinate click, NO AX tree / OCR / candidate list / marks.

The Executor loop is a local async service using asyncio + AsyncClient (requests are async); the 执行 API and
Predictor API are separate clients with independent endpoint/model/timeout config.
"""
from __future__ import annotations

import asyncio
import copy
import difflib
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

from ..candidates import coords
from ..decision.hint_clients import (
    ExecutionAPIClient, HintAPIError, PredictorAPIClient, NEED_POINT_ACTIONS, normalize_action,
)
from ..decision.planner_llm import LLMPlanner
from ..exec.executor import ActionExecutor
from ..exec.text_strokes import apply_text_strokes_override
from ..mac import apps as mac_apps
from ..mac import capture, windows
from ..mac.capture import data_url_from_pil
from ..models import AXTree, ActionResult, Candidate, Observation, Plan, PlanStep, Rect, TaskResult
from ..safety.guard import SafetyGuard
from ..verify.rules import EXPLICIT_CHECK_TYPES, RuleEngine, a_hash_hex, region_diff_ratio
from .coord_prefetch import (
    CoordPrefetchConfig, CoordPrefetchState, obs_snapshot, result_summary, screenshot_hash,
    validate_prefetch_state,
)
from .failure_explain import explain_failure, format_clarification
from .trace import TraceWriter


def _overlap(a: Rect, b: Rect) -> float:
    x1, y1 = max(a.x, b.x), max(a.y, b.y)
    x2, y2 = min(a.right, b.right), min(a.bottom, b.bottom)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def capture_light_observation(cfg: Any, phase: str = "before") -> Observation:
    """Screenshot-only observation: display screenshot + cheap CGWindowList metadata. NO AX tree, NO OCR."""
    get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
    t0 = time.perf_counter()
    display_index = max(1, int(get("obs.display", 1) or 1))
    scr = windows.screen_rect(display_index)
    if scr.w <= 1 or scr.h <= 1:
        raise RuntimeError(f"无法获取显示器 #{display_index} 的尺寸")
    img = capture.capture_screen_pil(timeout_s=float(get("obs.capture_timeout_s", 8.0) or 8.0), display_index=display_index)
    wins = windows.list_windows(on_screen_only=True)
    stack = [w for w in wins if w.alpha > 0.05 and _overlap(w.bounds, scr) > 0]
    # keep CGWindowList front-to-back order (same as hit_test_window_at); full-screen passthrough overlays
    # (Dock / Notification Center full-screen layer-20/21 windows) are skipped when choosing top normal window
    ordered = list(stack)
    mypid = os.getpid()
    try:
        run_meta = {int(a.get("pid", 0)): a for a in windows.running_apps() if int(a.get("pid", 0)) > 0}
    except Exception:
        run_meta = {}

    def _own(w) -> bool:
        return w.pid == mypid or (w.title or "").startswith(("MCUAAgent v", "MacAgent v"))

    def _normal(w) -> bool:
        if w.layer != 0 or w.alpha <= 0.05 or _own(w) or w.pid <= 0:
            return False
        if w.bounds.w < 120 or w.bounds.h < 80:
            return False
        if w.bounds.area > 0 and _overlap(w.bounds, scr) / w.bounds.area < 0.15:
            return False
        return True

    # choose the primary window of the frontmost app instead of a transient popup (e.g. Safari address bar
    # Favorites/Reading List overlay is a separate layer-0 window with an empty title and smaller area)
    first_norm = next((w for w in ordered if _normal(w)), None)
    top_win = None
    if first_norm is not None:
        same = [w for w in ordered if _normal(w) and int(w.pid) == int(first_norm.pid)]
        if same:
            largest = max(w.bounds.area for w in same)
            top_win = next((w for w in same if w.title and w.bounds.area >= 0.45 * largest), None)
            if top_win is None:
                top_win = next((w for w in same if w.bounds.area >= 0.85 * largest), same[0])
    if top_win is not None:
        meta = run_meta.get(top_win.pid) or {}
        bundle = str(meta.get("bundle_id") or "")
        name = str(meta.get("name") or top_win.owner_name or "")
        if not bundle:
            try:
                info = windows.app_info_for_pid(top_win.pid, fallback_name=top_win.owner_name)
                bundle = str(info.get("bundle_id") or bundle)
                name = str(info.get("name") or name)
            except Exception:
                pass
        pid = int(top_win.pid)
    else:
        try:
            fa = windows.frontmost_app()
        except Exception:
            fa = {}
        pid = int(fa.get("pid") or 0)
        bundle = str(fa.get("bundle_id") or "")
        name = str(fa.get("name") or "")
    protected = []
    for w in stack:
        if w.layer == 0 and int(getattr(w, "sharing_state", 1)) == 0 and not _own(w) and _overlap(w.bounds, scr) >= 0.01 * scr.w * scr.h:
            label = f"{w.owner_name}: {w.title}".strip(": ")
            if label not in protected:
                protected.append(label)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    obs = Observation(
        phase=phase, app_pid=pid, app_name=name, app_bundle=bundle, window=top_win, mode="screen",
        screen_bounds=scr, windows=ordered, capture_protected=protected, screenshot=img,
        screenshot_phash=a_hash_hex(img), ax=AXTree(nodes=[]), dom_nodes=[], ocr_nodes=[], ocr_used=False,
        timing_ms={"observe_total_ms": elapsed_ms, "capture_ms": elapsed_ms, "ax_ms": 0, "ocr_ms": 0},
    )
    return obs


def light_obs_summary(obs: Observation) -> dict:
    win = obs.window
    return {
        "app": obs.app_name or obs.app_bundle,
        "bundle": obs.app_bundle,
        "window_title": win.title if win else "",
        "window_id": win.window_id if win else None,
        "window_bounds_pt": win.bounds.to_dict() if win else None,
        "screen_bounds_pt": obs.screen_bounds.to_dict() if obs.screen_bounds else None,
        "capture_protected_windows": getattr(obs, "capture_protected", []),
        "note": "light observation: screenshot + window metadata only (no AX tree / OCR); all clicks are pure coordinates.",
    }


def _frame_hash(obs: Observation) -> str:
    img = getattr(obs, "screenshot", None)
    if img is None:
        return ""
    try:
        h = hashlib.blake2b(digest_size=10)
        h.update(f"{img.size[0]}x{img.size[1]}".encode())
        h.update(img.convert("RGB").tobytes())
        return h.hexdigest()
    except Exception:
        return obs.screenshot_phash or ""


def _plan_signature(plan: Plan) -> str:
    return json.dumps({"steps": [s.to_dict() for s in (plan.steps or [])], "done_rule": plan.done_rule or {}},
                      ensure_ascii=False, sort_keys=True)


def _hint_sig(hint: Any) -> str:
    h = hint if isinstance(hint, dict) else {}
    return f"{normalize_action(h.get('action'))}|{str(h.get('target') or '')}|{str(h.get('text') or '')}|{str(h.get('keys') or '')}"


def _hints_duplicate(a: Any, b: Any) -> bool:
    """True if two hints are the same action with essentially the same target (exact or near-duplicate).

    A success-branch prefetch is computed from the pre-action screenshot, so it often predicts the just-
    succeeded click again with slightly reworded target text (e.g. "备忘录窗口顶部工具栏中的标记按钮" vs
    "备忘录顶部工具栏中的标记按钮"); replaying it blindly toggles toolbars/modes. Treat near-identical
    same-action targets as duplicates too and fall back to a live Predictor on the fresh screenshot.
    """
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if _hint_sig(a) == _hint_sig(b):
        return True
    act_a, act_b = normalize_action(a.get("action"), ""), normalize_action(b.get("action"), "")
    if not act_a or act_a != act_b or act_a in ("wait", "scroll", "open_app"):
        return False
    ta = " ".join(str(a.get("target") or "").split()).lower()
    tb = " ".join(str(b.get("target") or "").split()).lower()
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    return difflib.SequenceMatcher(None, ta, tb).ratio() >= 0.85


def _hist_entry(rec: dict) -> dict:
    hint = rec.get("hint") or {}
    return {
        "step": rec.get("step_id"), "instruction": rec.get("instruction", "")[:80],
        "action": hint.get("action", ""), "choice": hint.get("target", "")[:60],
        "passed": rec.get("verify") == "CHANGED", "rule": "pixel_diff",
        "reason": str(rec.get("note") or rec.get("verify") or "")[:180],
        "source": "hint_pipeline",
    }


def _stroke_polylines_global(canvas_norm, strokes, frame) -> list[list[tuple[float, float]]]:
    """Recompute the global screen-space polylines the local executor draws for a draw action.

    Used by pixel verification to check that ink actually appeared along the intended stroke path (a thin
    2px stroke changes far less of the canvas ROI than a normal click, while an unrelated toolbar/caret
    change can flip a whole-ROI diff without the stroke being drawn at all).
    """
    if frame is None or getattr(frame, "w", 0) <= 1 or getattr(frame, "h", 0) <= 1:
        return []
    try:
        x0, y0, x1, y1 = [float(v) for v in (canvas_norm or [])][:4]
    except Exception:
        return []
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    x0, x1 = max(0.0, min(1000.0, x0)), max(0.0, min(1000.0, x1))
    y0, y1 = max(0.0, min(1000.0, y0)), max(0.0, min(1000.0, y1))
    if x1 - x0 < 5 or y1 - y0 < 5:
        return []
    cx0, cy0 = frame.x + x0 / 1000.0 * frame.w, frame.y + y0 / 1000.0 * frame.h
    cw, ch = (x1 - x0) / 1000.0 * frame.w, (y1 - y0) / 1000.0 * frame.h
    out: list[list[tuple[float, float]]] = []
    for st in (strokes or []):
        if not isinstance(st, dict):
            continue
        pts: list[tuple[float, float]] = []
        for p in (st.get("points") or []):
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                continue
            try:
                lx, ly = float(p[0]), float(p[1])
            except (TypeError, ValueError):
                continue
            lx, ly = max(0.0, min(1000.0, lx)), max(0.0, min(1000.0, ly))
            pts.append((cx0 + lx / 1000.0 * cw, cy0 + ly / 1000.0 * ch))
        if len(pts) < 2:
            continue
        if st.get("closed") and pts[0] != pts[-1]:
            pts.append(pts[0])
        out.append(pts)
    return out


class HintPipelineRunner:
    """Async local Executor loop + Predictor API + separate 执行 API; planner called only start/replan."""

    def __init__(
        self,
        cfg,
        *,
        planner: LLMPlanner,
        executor: ActionExecutor,
        safety: SafetyGuard,
        on_event: Optional[Callable[[str, dict], None]] = None,
        runs_dir: Optional[str] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        predictor_client: Optional[PredictorAPIClient] = None,
        execution_client: Optional[ExecutionAPIClient] = None,
        capture_fn: Optional[Callable[[Any, str], Observation]] = None,
        rule_engine: Any = None,
    ):
        self.cfg = cfg
        get = cfg.get if hasattr(cfg, "get") else (lambda k, d=None: d)
        self.planner = planner
        self.executor = executor
        self.safety = safety
        self.on_event = on_event
        self.runs_dir = runs_dir or str(get("logging.runs_dir", "runs"))
        self.should_stop = should_stop or (lambda: False)
        self._predictor = predictor_client
        self._execution = execution_client
        self._capture_fn = capture_fn or capture_light_observation
        self.rule_engine = rule_engine
        self.image_max_side = int(get("hint_pipeline.image_max_side", 1024) or 1024)
        self.max_attempts = max(1, int(get("hint_pipeline.max_attempts", 2) or 2))
        self.max_hints = max(1, int(get("hint_pipeline.max_hints", 25) or 25))
        self.settle_ms = max(0, int(get("hint_pipeline.settle_ms", 120) or 0))
        self.navigation_settle_ms = max(0, int(get("hint_pipeline.navigation_settle_ms", 600) or 0))
        self.navigation_recheck_delay_ms = max(0, int(get("hint_pipeline.navigation_recheck_delay_ms", 500) or 0))
        self.navigation_rechecks = max(0, int(get("hint_pipeline.navigation_rechecks", 6) or 0))
        self.open_app_settle_ms = max(0, int(get("hint_pipeline.open_app_settle_ms", 900) or 0))
        self.recheck_delay_ms = max(0, int(get("hint_pipeline.recheck_delay_ms", 250) or 0))
        self.pixel_diff_threshold = float(get("hint_pipeline.pixel_diff_threshold", 0.004) or 0.004)
        self.draw_pixel_diff_threshold = float(get("draw.pixel_diff_threshold", 0.002) or 0.002)
        self.roi_margin_norm = float(get("hint_pipeline.roi_margin_norm", 12.0) or 12.0)
        self.analysis_width = int(get("verify.image_analysis_width", 720) or 720)
        self.open_app_wait_s = float(get("verify.open_app_wait_s", 5.0) or 5.0)
        self.history_for_llm = int(get("runtime.history_for_llm", 4) or 4)
        self.spec_prefetch = bool(get("hint_pipeline.speculative_prefetch", False))
        self.spec_prefetch_failure = bool(get("hint_pipeline.speculative_prefetch_failure", False))
        self.coord_cfg = CoordPrefetchConfig.from_cfg(cfg)
        self.direct_first_step = bool(get("hint_pipeline.direct_first_step", False))
        self.prefetch_wait_ms = max(0, int(get("hint_pipeline.prefetch_wait_ms", 2000) or 0))
        self.initial_stabilize_ms = max(0, int(get("obs.initial_stabilize_ms", 0) or 0))
        self.initial_stable_diff = float(get("obs.initial_stable_diff", 0.002) or 0.002)
        self.trace: Optional[TraceWriter] = None
        self._last_obs: Optional[Observation] = None
        self._prefetch_task: Optional[asyncio.Task] = None
        self._prefetch_meta: Optional[dict] = None
        self._fail_prefetch_task: Optional[asyncio.Task] = None
        self._fail_prefetch_meta: Optional[dict] = None
        self._coord_prefetch: Optional[CoordPrefetchState] = None
        self._last_failure_context: dict = {}
        self.timings = {"plan_ms": 0, "predictor_ms": 0, "execution_ms": 0, "obs_ms": 0, "action_ms": 0,
                        "verify_ms": 0, "settle_ms": 0, "hints": 0, "attempts": 0, "changed": 0, "unchanged": 0,
                        "replans": 0, "predictor_calls": 0, "execution_calls": 0,
                        "prefetch_calls": 0, "prefetch_ms": 0, "prefetch_hits": 0, "prefetch_misses": 0,
                        "prefetch_hidden_ms": 0,
                        "fail_prefetch_calls": 0, "fail_prefetch_ms": 0, "fail_prefetch_hits": 0,
                        "fail_prefetch_misses": 0, "fail_prefetch_hidden_ms": 0,
                        "coord_prefetch_calls": 0, "coord_prefetch_hits": 0, "coord_prefetch_misses": 0,
                        "coord_prefetch_validation_failures": 0, "coord_prefetch_cancelled": 0,
                        "coord_prefetch_ms": 0,
                        "direct_first_steps": 0}

    # ------------------------------------------------------------------ helpers
    def _emit(self, kind: str, **data: Any) -> None:
        if self.on_event:
            try:
                self.on_event(kind, data)
            except Exception:
                pass

    def _note(self, text: str) -> None:
        self._emit("note", text=text)

    def _stop(self) -> bool:
        try:
            return bool(self.should_stop())
        except Exception:
            return False

    def _light_observe(self, phase: str, step_no: int, trace_prefix: str) -> Observation:
        t0 = time.perf_counter()
        obs = self._capture_fn(self.cfg, phase)
        ms = int((time.perf_counter() - t0) * 1000)
        self.timings["obs_ms"] += ms
        self._emit("obs", obs=obs, step=step_no, phase=phase)
        if self.trace is not None:
            self.trace.save_image(f"{trace_prefix}.png", obs.screenshot)
            self.trace.save_json(f"{trace_prefix}_obs.json", light_obs_summary(obs))
        return obs

    def _summary(self, obs: Observation) -> dict:
        return light_obs_summary(obs)

    def _finish(self, result: TaskResult, status: str, *, detail: str = "", reason: str = "",
                attribution: str = "", hints_used: int = 0, done_source: str = "") -> TaskResult:
        result.status = status
        result.detail = detail
        result.reason = reason
        result.attribution = attribution
        result.steps_used = hints_used
        result.done_source = done_source
        result.finished_at = time.time()
        result.elapsed_ms = int((result.finished_at - result.started_at) * 1000)
        if status in ("FAILED", "PAUSED", "ABORTED", "ERROR"):
            try:
                result.failure_explanation = explain_failure(
                    status=status, detail=detail, reason=reason, attribution=attribution,
                    steps_used=hints_used, context=self._last_failure_context,
                )
            except Exception:
                result.failure_explanation = ""
        if self.trace is not None:
            self.trace.save_json("timings.json", {**self.timings, "elapsed_ms": result.elapsed_ms,
                                                  "status": status})
            self.trace.finish(result)
        self._emit("note", text=(
            f"\n  [finish] {status} · hints={hints_used} elapsed={result.elapsed_ms}ms"
            + (f" · 归因 {attribution}" if attribution else "")
            + (f"\n          原因：{reason}" if reason else "")
            + (f"\n          breakdown: plan={self.timings['plan_ms']}ms predictor={self.timings['predictor_ms']}ms"
               f"×{self.timings['predictor_calls']} execution={self.timings['execution_ms']}ms×{self.timings['execution_calls']}"
               f" prefetch={self.timings.get('prefetch_ms', 0)}ms×{self.timings.get('prefetch_calls', 0)}"
               f"(hit={self.timings.get('prefetch_hits', 0)} hidden={self.timings.get('prefetch_hidden_ms', 0)}ms)"
               f" fail_prefetch={self.timings.get('fail_prefetch_ms', 0)}ms×{self.timings.get('fail_prefetch_calls', 0)}"
               f"(hit={self.timings.get('fail_prefetch_hits', 0)} hidden={self.timings.get('fail_prefetch_hidden_ms', 0)}ms)"
               f" coord_prefetch={self.timings.get('coord_prefetch_ms', 0)}ms×{self.timings.get('coord_prefetch_calls', 0)}"
               f"(hit={self.timings.get('coord_prefetch_hits', 0)} miss={self.timings.get('coord_prefetch_misses', 0)}"
               f" vfail={self.timings.get('coord_prefetch_validation_failures', 0)}"
               f" cancel={self.timings.get('coord_prefetch_cancelled', 0)})"
               f" direct={self.timings.get('direct_first_steps', 0)}"
               f" obs={self.timings['obs_ms']}ms action={self.timings['action_ms']}ms verify={self.timings['verify_ms']}ms"
               f" hints={self.timings['hints']} attempts={self.timings['attempts']}"
               f" CHANGED={self.timings['changed']} UNCHANGED={self.timings['unchanged']} replans={self.timings['replans']}")
            + (f"\n          coord_prefetch: calls={self.timings.get('coord_prefetch_calls', 0)}"
               f" hits={self.timings.get('coord_prefetch_hits', 0)}"
               f" misses={self.timings.get('coord_prefetch_misses', 0)}"
               f" validation_failures={self.timings.get('coord_prefetch_validation_failures', 0)}"
               f" cancelled={self.timings.get('coord_prefetch_cancelled', 0)}"
               f" bg_ms={self.timings.get('coord_prefetch_ms', 0)}")
            + (f"\n          解释：{result.failure_explanation}" if result.failure_explanation else "")
            + f"\n          trace：{result.trace_dir}"
        ))
        if status in ("FAILED", "PAUSED") and bool(self.cfg.get("reflection.enabled", False)):
            try:
                from .reflection import reflect_failure_async
                reflect_failure_async(self.cfg, result.trace_dir, on_event=self._note)
            except Exception:
                pass
        return result

    def _image_url(self, obs: Observation) -> str:
        return data_url_from_pil(obs.screenshot, max_side=self.image_max_side)

    async def _cancel_task(self, task: Optional[asyncio.Task]) -> None:
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass

    async def _cancel_prefetch(self, which: str = "all") -> None:
        if which in ("all", "success"):
            task = self._prefetch_task
            self._prefetch_task = None
            self._prefetch_meta = None
            await self._cancel_task(task)
            if self._coord_prefetch is not None:
                await self._cancel_coord_prefetch("prefetch_cancelled")
        if which in ("all", "failure"):
            task = self._fail_prefetch_task
            self._fail_prefetch_task = None
            self._fail_prefetch_meta = None
            await self._cancel_task(task)

    # ------------------------------------------------------ optional one-step coordinate prefetch
    def _save_coord_trace(self, state: Optional[CoordPrefetchState], decision: str, reason: str, *,
                          checks: Optional[dict] = None, patch_similarity: Any = None,
                          extra: Optional[dict] = None) -> None:
        if self.trace is None or state is None:
            return
        payload: dict[str, Any] = {
            "step_no": int(state.target_step_no), "parent_step_no": int(state.extra.get("parent_step_no", 0) or 0),
            "decision": decision, "reason": reason,
            "action": state.action, "target": state.target, "hint_sig": state.hint_sig, "branch": state.branch,
            "plan_sig": state.plan_sig, "plan_version": int(state.plan_version),
            "parent_cursor": int(state.parent_cursor), "target_cursor": int(state.target_cursor),
            "source_hash": state.source_hash, "source_snapshot": state.source_snapshot,
            "launched_at": round(float(state.launched_at), 6),
            "launched_wall_at": round(float(state.launched_wall_at), 6),
            "finished_at": (round(float(state.finished_at), 6) if state.finished_at is not None else None),
            "latency_ms": int(state.latency_ms),
            "task_done": (bool(state.task.done()) if state.task is not None else None),
            "result": result_summary(state.result), "checks": checks or {},
            "patch_similarity": patch_similarity, "error": state.error,
        }
        if extra:
            payload.update(extra)
        state.trace_saved = True
        try:
            self.trace.save_json(f"step_{int(state.target_step_no):03d}_coord_prefetch.json", payload)
        except Exception:
            pass

    def _launch_coord_prefetch(self, *, plan: Plan, plan_sig: str, plan_version: int, parent_cursor: int,
                               target_cursor: int, target_step_no: int, hint: dict, action: str,
                               obs: Observation, image_data_url: str) -> None:
        """Launch a pure-localization background task for the next hint using the pre-action screenshot.

        Called from inside the Predictor success-branch prefetch task as soon as it returns a usable next hint;
        only creates a background task (no hashing/network here) so the Predictor prefetch result is available
        immediately and its completion/statistics are not delayed by coordinate localization.
        """
        if not self.coord_cfg.enabled or not self.coord_cfg.success_branch:
            return
        if action not in NEED_POINT_ACTIONS or self._execution is None or not callable(getattr(self._execution, "execute", None)):
            return
        if getattr(obs, "screenshot", None) is None:
            return
        if self._stop():
            return
        # Normally the previous slot was consumed/rejected at attempt 1 of the current hint; if an old one is
        # still present (unexpected stale state), cancel it synchronously before replacing the single slot.
        old = self._coord_prefetch
        if old is not None:
            self._coord_prefetch = None
            if old.task is not None and not old.task.done():
                old.task.cancel()
            self.timings["coord_prefetch_cancelled"] += 1
            self._save_coord_trace(old, "cancelled", "stale_coord_slot_replaced")
            self._note("  [coord-prefetch] 旧的坐标预取未消费 → 已取消并替换")
        hint_for_coord = dict(hint)
        hint_for_coord["action"] = action
        now = time.perf_counter()
        source_hash = str(getattr(obs, "screenshot_phash", "") or "") or screenshot_hash(obs.screenshot)
        state = CoordPrefetchState(
            plan_sig=plan_sig, plan_version=int(plan_version), parent_cursor=int(parent_cursor),
            target_cursor=int(target_cursor), target_step_no=int(target_step_no),
            hint_sig=_hint_sig(hint), action=action, branch="success",
            target=str(hint.get("target") or "")[:160],
            source_snapshot=obs_snapshot(obs), source_hash=source_hash, source_screenshot=obs.screenshot,
            launched_at=now, launched_wall_at=time.time(), hint=hint_for_coord,
            image_data_url=image_data_url,
            extra={"parent_step_no": int(target_step_no) - 1},
        )
        self._coord_prefetch = state
        self.timings["coord_prefetch_calls"] += 1
        state.task = asyncio.create_task(self._run_coord_prefetch(state),
                                         name=f"coord-prefetch-step{target_step_no}")
        self._note(f"  [coord-prefetch] 已发出下一步坐标预取（next_step={target_step_no} action={action} "
                   f"target={state.target[:50]}；用动作前旧截图后台定位，不阻塞 Predictor prefetch）")

    async def _run_coord_prefetch(self, state: CoordPrefetchState) -> None:
        """Background pure-localization call: only ExecutionAPIClient.execute; never ActionExecutor/input."""
        t0 = time.perf_counter()
        try:
            if self._stop():
                state.error = "stopped"
                state.result = {"ok": False, "status": "failed", "action": state.action,
                                "error": "stopped", "reason": "stopped"}
                return
            try:
                res = await self._execution.execute(state.hint, state.image_data_url, [],
                                                    image_pil=state.source_screenshot)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                state.error = err
                state.result = {"ok": False, "status": "failed", "action": state.action,
                                "error": err, "reason": err[:200]}
            else:
                state.result = res if isinstance(res, dict) else {
                    "ok": False, "status": "failed", "action": state.action,
                    "error": "execution result not dict", "reason": "执行 API 坐标预取返回非 JSON 对象"}
        except asyncio.CancelledError:
            state.error = state.error or "cancelled"
            raise
        finally:
            ms = int((time.perf_counter() - t0) * 1000)
            state.latency_ms = ms
            state.finished_at = time.perf_counter()
            self.timings["coord_prefetch_ms"] += ms

    async def _cancel_coord_prefetch(self, reason: str, *, count_cancelled: bool = True,
                                     save_trace: bool = True) -> None:
        state = self._coord_prefetch
        if state is None:
            return
        self._coord_prefetch = None
        task = state.task
        was_pending = task is not None and not task.done()
        if was_pending:
            await self._cancel_task(task)
        if count_cancelled:
            self.timings["coord_prefetch_cancelled"] += 1
        state.consumed = True
        if save_trace and not state.trace_saved:
            self._save_coord_trace(state, "cancelled", reason)
        self._note(f"  [coord-prefetch] 已取消/清理（{reason}）")

    def _coord_context_error(self, state: CoordPrefetchState, *, plan: Plan, cursor: int, step_no: int,
                             hint: dict, action: str) -> str:
        if state.branch != "success":
            return "branch_not_success"
        if state.plan_sig != _plan_signature(plan):
            return "plan_sig_changed"
        if int(state.plan_version) != int(getattr(plan, "version", 0) or 0):
            return "plan_version_changed"
        if int(state.target_cursor) != int(cursor):
            return "target_cursor_changed"
        if int(state.target_step_no) != int(step_no):
            return "target_step_no_changed"
        act = normalize_action(action, "")
        if normalize_action(state.action, "") != act:
            return f"action_mismatch:{state.action}!={act}"
        if state.hint_sig != _hint_sig(hint):
            return "hint_sig_changed"
        return ""

    async def _reject_coord_prefetch(self, reason: str, *, kind: str = "validation_failure") -> None:
        """Reject/drop a cached coordinate prefetch before attempt 1 (non-point action / context mismatch)."""
        state = self._coord_prefetch
        if state is None:
            return
        self._coord_prefetch = None
        state.consumed = True
        task = state.task
        if task is not None and not task.done():
            await self._cancel_task(task)
            self.timings["coord_prefetch_cancelled"] += 1
        self.timings["coord_prefetch_misses"] += 1
        if kind == "validation_failure":
            self.timings["coord_prefetch_validation_failures"] += 1
        self._save_coord_trace(state, "miss", reason, checks={"reason": reason})
        self._note(f"  [coord-prefetch] 未就绪/校验失败（{reason}） → 回退同步执行 API")

    async def _try_use_coord_prefetch(self, *, hint: dict, action: str, plan: Plan, cursor: int,
                                      step_no: int, obs: Observation) -> Optional[dict]:
        """Validate and consume cached coordinates for attempt 1 of a point action.

        Never waits for an unfinished background task: if not done(), cancels it and returns None so the
        caller immediately falls back to the normal synchronous Execution API call. Returns cached exec_res
        only on a validated hit; the caller still submits the real action through _perform_hint/SafetyGuard.
        """
        state = self._coord_prefetch
        if state is None:
            return None
        self._coord_prefetch = None
        state.consumed = True
        out = validate_prefetch_state(
            state, new_obs=obs, hint=hint, action=action, cursor=cursor, step_no=step_no,
            plan_sig=_plan_signature(plan), plan_version=int(getattr(plan, "version", 0) or 0),
            cfg=self.coord_cfg,
        )
        if out.get("ok") and out.get("kind") == "hit":
            self.timings["coord_prefetch_hits"] += 1
            self._save_coord_trace(
                state, "hit", "validated", checks=out.get("checks"),
                patch_similarity=out.get("patch_similarity"),
                extra={"confidence": out.get("confidence"), "point_norm": out.get("point_norm"),
                       "bbox_norm": out.get("bbox_norm")},
            )
            self._note(
                f"  [coord-prefetch] 命中：新截图校验通过，复用坐标，跳过本轮同步执行 API"
                f"（action={action} point={out.get('point_norm')} conf={float(out.get('confidence') or 0):.2f} "
                f"patch_sim={out.get('patch_similarity')} bg={state.latency_ms}ms）"
            )
            return out.get("result")
        kind = out.get("kind")
        if kind == "not_ready":
            task = state.task
            if task is not None and not task.done():
                await self._cancel_task(task)
                self.timings["coord_prefetch_cancelled"] += 1
            self.timings["coord_prefetch_misses"] += 1
            self._save_coord_trace(state, "miss", "not_ready:task_not_done", checks=out.get("checks"))
            self._note("  [coord-prefetch] 未就绪（后台定位尚未完成） → 不等待，立即回退同步执行 API")
            return None
        # context mismatch or validation failure: never use stale/unvalidated coordinates
        task = state.task
        if kind == "context_mismatch" and task is not None and not task.done():
            await self._cancel_task(task)
            self.timings["coord_prefetch_cancelled"] += 1
        self.timings["coord_prefetch_misses"] += 1
        self.timings["coord_prefetch_validation_failures"] += 1
        reason = str(out.get("reason") or "validation_failed")
        self._save_coord_trace(state, "miss", reason, checks=out.get("checks"),
                               patch_similarity=out.get("patch_similarity"))
        self._note(f"  [coord-prefetch] 校验失败（{reason}） → 回退同步执行 API")
        return None

    async def _join_prefetch_task(self, pf_task: asyncio.Task, wait_ms: int):
        """Wait bounded for a prefetch task, polling should_stop. Returns (result, timed_out, stopped, was_done)."""
        was_done = pf_task.done()
        if not was_done:
            limit = max(0.0, float(wait_ms or 0) / 1000.0)
            deadline = time.perf_counter() + limit
            if limit > 0:
                self._note(f"  [spec] 超前预测尚在运行，最多再等 {int(wait_ms)}ms（可响应停止）")
            while not pf_task.done() and time.perf_counter() < deadline:
                if self._stop():
                    return None, False, True, was_done
                await asyncio.sleep(min(0.03, max(0.0, deadline - time.perf_counter())))
        if self._stop():
            return None, False, True, was_done
        if pf_task.done():
            try:
                return pf_task.result(), False, False, was_done
            except asyncio.CancelledError:
                return None, False, False, was_done
            except Exception:
                return None, False, False, was_done
        pf_task.cancel()
        try:
            await pf_task
        except (asyncio.CancelledError, Exception):
            pass
        return None, True, False, was_done

    def _direct_first_hint(self, plan: Plan, obs: Observation) -> Optional[dict]:
        """Synthesize the first hint directly from plan step 0 so startup doesn't wait for a live Predictor."""
        if not plan.steps:
            return None
        step = plan.steps[0]
        act = normalize_action(step.action_hint, "")
        if not act:
            return None
        instr = (step.instruction or "")[:240]
        if act == "open_app":
            target = str(step.app_target or "").strip() or instr
            if not target:
                return None
            try:
                if mac_apps.frontmost_matches(self.cfg, target,
                                              {"bundle_id": obs.app_bundle, "name": obs.app_name}, obs.window):
                    return None  # already frontmost: let Predictor decide complete/next
            except Exception:
                pass
            return {"action": "open_app", "target": target, "context": instr, "confidence": 0.8}
        if act in ("click", "right_click", "double_click"):
            return {"action": act, "target": instr, "context": "按计划第一步直接执行",
                    "confidence": 0.75}
        if act == "draw":
            return {"action": "draw", "target": "当前画布/绘图区域", "context": instr,
                    "text": instr, "confidence": 0.75}
        if act in ("type", "type_and_enter", "type_and_send"):
            text = str(step.text_intent or "").strip()
            if not text:
                return None
            return {"action": act, "target": instr, "context": "按计划第一步直接执行",
                    "text": text, "confidence": 0.75}
        if act == "scroll":
            return {"action": "scroll", "target": instr,
                    "dy": float(step.scroll_dy if step.scroll_dy is not None else -10.0),
                    "dx": float(step.scroll_dx if step.scroll_dx is not None else 0.0),
                    "confidence": 0.7}
        return None

    def _start_prefetch(self, *, task: str, plan: Plan, cursor: int, executed: list[dict], hint: dict,
                        obs: Observation, step_no: int) -> None:
        """Speculatively ask Predictor for the NEXT hint while the current hint is being executed.

        Two independent prefetch branches can run in parallel with execution:
          * success branch (assumes current hint succeeds -> next hint; used after CHANGED)
          * failure branch (optional `speculative_prefetch_failure`: assumes current hint fails -> alternative
            hint; used after UNCHANGED/failure so failure recovery doesn't wait for a live Predictor)
        Both run concurrently with 执行 API + local action + settle + screenshot. Only valid non-terminal hints are
        reused; completion/replan decisions always wait for a live call with the real post-action screenshot.
        """
        if not self.spec_prefetch or self._predictor is None or not hint or hint.get("action") == "wait":
            return
        # cancel/reset any previous stale prefetch tasks
        for old in (self._prefetch_task, self._fail_prefetch_task):
            if old is not None and not old.done():
                old.cancel()
        self._prefetch_task = None
        self._prefetch_meta = None
        self._fail_prefetch_task = None
        self._fail_prefetch_meta = None
        try:
            img_url = self._image_url(obs)
        except Exception:
            return
        plan_dict = plan.to_dict()
        n_steps = len(plan.steps)
        predictor = self._predictor
        started = time.perf_counter()
        instruction = (plan.steps[cursor].instruction if cursor < len(plan.steps) else "")[:120]
        plan_sig = _plan_signature(plan)

        def _make_task(mode: str):
            is_fail = (mode == "failure")
            synthetic = {
                "step_id": cursor + 1, "instruction": instruction, "hint": hint,
                "attempts": ([{"attempt": 1, "status": "UNCHANGED", "action": hint.get("action"),
                               "target": hint.get("target", "")}] if is_fail else []),
                "verify": "UNCHANGED" if is_fail else "CHANGED",
                "note": ("speculative assumption: current hint failed (pre-action screenshot)" if is_fail
                         else "speculative assumption: current hint succeeded (pre-action screenshot)"),
            }
            executed_spec = list(executed) + [synthetic]
            prev_fail = ({"step_index": cursor, "hint": hint,
                          "reason": "假设当前 hint 最终失败（截图无变化/动作失败）；请换策略/目标描述或快捷键，不要重复同一 hint"}
                         if is_fail else None)
            prefix = "fail_prefetch" if is_fail else "prefetch"

            async def _do() -> dict:
                t0 = time.perf_counter()
                try:
                    resp = await predictor.predict(
                        task=task, plan_dict=plan_dict, cursor=cursor, executed=executed_spec,
                        image_data_url=img_url, previous_failure=prev_fail, max_attempts=self.max_attempts,
                        speculative=True, speculative_failure=is_fail,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                ms = int((time.perf_counter() - t0) * 1000)
                self.timings[f"{prefix}_ms"] += ms
                self.timings[f"{prefix}_calls"] += 1
                h = resp.get("hint") if isinstance(resp, dict) else None
                try:
                    si = int(resp.get("step_index", -1)) if isinstance(resp, dict) else -1
                except (TypeError, ValueError):
                    si = -1
                usable = bool(
                    isinstance(resp, dict) and resp.get("ok")
                    and not resp.get("task_complete") and not resp.get("needs_replan")
                    and not resp.get("invalid_hint")
                    and isinstance(h, dict) and h.get("action")
                    and 0 <= si < n_steps
                )
                # Optional one-step coordinate prefetch: only for the success branch, only after Predictor
                # already returned a usable non-terminal next hint, and only for coordinate-needing actions.
                # Creating the background task is cheap/no-await so Predictor prefetch returns immediately.
                if (usable and mode == "success" and self.coord_cfg.enabled
                        and self.coord_cfg.success_branch and isinstance(h, dict)):
                    h_action = normalize_action(h.get("action"), "")
                    if h_action in NEED_POINT_ACTIONS:
                        self._launch_coord_prefetch(
                            plan=plan, plan_sig=plan_sig,
                            plan_version=int(getattr(plan, "version", 0) or 0),
                            parent_cursor=int(cursor), target_cursor=int(si),
                            target_step_no=int(step_no) + 1, hint=h, action=h_action,
                            obs=obs, image_data_url=img_url,
                        )
                return {"pred": resp, "latency_ms": ms, "usable": usable, "mode": mode}

            meta = {"plan_sig": plan_sig, "cursor": cursor, "step_no": step_no,
                    "launched_at": started, "hint_sig": _hint_sig(hint), "mode": mode}
            return asyncio.create_task(_do(), name=f"hint-prefetch-{mode}-step{step_no}"), meta

        self._prefetch_task, self._prefetch_meta = _make_task("success")
        if self.spec_prefetch_failure:
            self._fail_prefetch_task, self._fail_prefetch_meta = _make_task("failure")
            self._note("  [spec] 超前预测已发出（成功+失败分支，与当前执行 API/本地动作并行，隐藏成功/失败后的 Predictor 等待）")
        else:
            self._note("  [spec] 超前预测已发出（与当前执行 API/本地动作并行，尝试隐藏下一次 Predictor 等待）")

    def _clarification_finish(self, result: TaskResult, plan: Plan, *, hints_used: int = 0) -> TaskResult:
        q = str(getattr(plan, "clarification_question", "") or "").strip()
        opts = list(getattr(plan, "clarification_options", []) or [])
        result.clarification_question = q
        result.clarification_options = opts
        msg = format_clarification(q, opts)
        self._note(f"  [question] 需要向用户补充信息：{msg}")
        return self._finish(result, "NEEDS_INPUT", detail="需要用户补充信息", reason=msg,
                            hints_used=hints_used, done_source="clarification_question")

    async def _replan(self, plan: Plan, task: str, obs: Observation, executed: list[dict], failure_reason: str) -> Optional[Plan]:
        history = [_hist_entry(r) for r in executed[-self.history_for_llm:]]
        try:
            new_plan = await asyncio.to_thread(self.planner.replan, plan, task, self._summary(obs), history, failure_reason)
        except Exception as e:
            self._note(f"  [plan] replan 异常：{type(e).__name__}: {e}")
            new_plan = None
        if new_plan is None:
            return None
        if plan.done_rule:
            new_plan.done_rule = plan.done_rule
        if _plan_signature(new_plan) == _plan_signature(plan):
            self._note("  [plan] 重规划结果与当前计划相同，判定无法继续推进")
            return None
        new_plan.version = int(getattr(plan, "version", 0) or 0) + 1
        new_plan.cursor = 0
        if self.trace is not None:
            self.trace.save_json(f"plan_v{new_plan.version}.json", new_plan.to_dict())
        self._emit("plan", plan=new_plan)
        return new_plan

    def _top_window_at(self, obs: Observation, x_pt: float, y_pt: float):
        scr = getattr(obs, "screen_bounds", None) or obs.frame_bounds()
        try:
            scr_area = scr.area if scr is not None else 0.0
        except Exception:
            scr_area = 0.0
        my_pid = os.getpid()
        for w in (getattr(obs, "windows", None) or []):
            if w.alpha <= 0.05 or not w.bounds.contains_point(x_pt, y_pt):
                continue
            if int(getattr(w, "pid", 0) or 0) == int(my_pid):
                # own GUI / floating call HUD windows must never become the click target
                continue
            # full-screen Dock / Notification Center passthrough overlays are not click targets for normal clicks;
            # the Dock overlay is the real target only in the bottom icon strip (approx last 90pt)
            if w.layer > 0 and scr_area > 0 and w.bounds.area >= 0.80 * scr_area:
                in_dock_strip = bool(scr is not None and y_pt >= scr.y + scr.h - 90.0)
                if not (in_dock_strip and w.owner_name in ("程序坞", "Dock")):
                    continue
            return w
        return None

    def _point_candidate(self, obs: Observation, point_norm, bbox_norm, action: str, step: PlanStep,
                         plan: Plan, conf: float = 0.7):
        """Build a coordinate candidate for local CGEvent click with occlusion/window binding."""
        frame = obs.frame_bounds()
        if frame is None or frame.w <= 1 or frame.h <= 1:
            return None, "no_frame", None
        x = max(0.0, min(1000.0, float(point_norm[0])))
        y = max(0.0, min(1000.0, float(point_norm[1])))
        px, py = coords.norm_to_pt(x, y, frame)
        top = self._top_window_at(obs, px, py)
        if top is None:
            return None, "no_window_at_point", None
        # Another app's normal window covering the point means we are about to click the wrong app
        if top.layer == 0 and obs.app_pid and int(top.pid) != int(obs.app_pid) and int(top.pid) != os.getpid():
            return None, f"occluded_by:{top.owner_name or top.pid}", None
        # ROI bbox in norm1000: execution API bbox if sane & near point, else point ± roi_margin_norm
        bb = None
        if isinstance(bbox_norm, (list, tuple)) and len(bbox_norm) == 4:
            try:
                bx, by, bw, bh = [float(v) for v in bbox_norm]
                if bw > 0 and bh > 0 and (bx - 80) <= x <= (bx + bw + 80) and (by - 80) <= y <= (by + bh + 80):
                    bb = [bx, by, bw, bh]
            except (TypeError, ValueError):
                bb = None
        if bb is None:
            m = self.roi_margin_norm
            x0, y0 = max(0.0, x - m), max(0.0, y - m)
            bb = [x0, y0, min(1000.0, x + m) - x0, min(1000.0, y + m) - y0]
        # Candidate geometry around point (for executor click & logging); actual click uses center of this rect
        size = max(8.0, min(frame.w, frame.h) * 0.012)
        rect = Rect(px - size / 2.0, py - size / 2.0, size, size)
        bn = coords.rect_to_norm(rect, frame)
        cand = Candidate(
            id="hint_1", source="vision", text=f"纯坐标点 ({x:.0f},{y:.0f})", role="AXVisualPoint",
            role_description="hint_pipeline 纯坐标点击点", actions=["CLICK:point"], enabled=True,
            bbox_pt=rect, bbox_norm=bn, point_norm=(x, y), score=conf, rank=1,
            fingerprint=f"hint|point|{x:.1f},{y:.1f}|{int(round(bn[0]))},{int(round(bn[1]))}",
            pid=int(top.pid), window_id=int(top.window_id),
        )
        return cand, "", {"point_norm": [x, y], "roi_norm": bb, "top": top}

    async def _perform_hint(self, *, hint: dict, exec_res: Optional[dict], obs: Observation, step: PlanStep,
                            plan: Plan, action: str) -> tuple[ActionResult, list[ActionResult], dict]:
        """Perform the OS action for one execution-API reply. Returns (final_action, sub_actions, meta)."""
        meta: dict = {"point_norm": None, "roi_norm": None, "error": "", "expected_app": ""}
        sub: list[ActionResult] = []
        exec_step = copy.copy(step)
        mapped = {"click": "click", "right_click": "right_click", "double_click": "double_click",
                  "type": "click", "type_and_enter": "type_and_enter", "type_and_send": "type_and_send",
                  "key": "click", "open_app": "open_app", "scroll": "scroll", "draw": "draw"}
        exec_step.action_hint = mapped.get(action, step.action_hint or "click")
        # SafetyGuard judges neutral point clicks / keys from the subgoal text; include the hint target/context
        # so "点击发送/删除/支付" in the hint cannot bypass safety checks.
        exec_step.instruction = " ".join(x for x in [step.instruction, str(hint.get("target") or ""),
                                                     str(hint.get("context") or ""),
                                                     str(hint.get("text") or "") if action == "draw" else ""] if x)[:240]
        t0 = time.perf_counter()

        async def _run_click(point, bbox, button_action: str) -> ActionResult:
            cand, err, meta2 = self._point_candidate(obs, point, bbox, button_action, exec_step, plan,
                                                     conf=float((exec_res or {}).get("confidence", 0.7) or 0.7))
            if cand is None:
                meta["error"] = err
                return ActionResult(type=button_action, result="failed", error=err, latency_ms=1)
            meta.update(meta2)
            return await asyncio.to_thread(self.executor.click_candidate, cand, obs, exec_step, plan,
                                           action_type=button_action)

        if action in ("click", "right_click", "double_click"):
            pt = (exec_res or {}).get("point_norm")
            if not pt:
                return ActionResult(type=action, result="failed", error="执行 API 未给坐标", latency_ms=1), sub, meta
            act = await _run_click(pt, (exec_res or {}).get("bbox_norm"), action)
            sub.append(act)
            return act, sub, meta
        if action in ("type", "type_and_enter", "type_and_send"):
            pt = (exec_res or {}).get("point_norm")
            if not pt:
                return ActionResult(type=action, result="failed", error="执行 API 未给输入框坐标", latency_ms=1), sub, meta
            click_act = await _run_click(pt, (exec_res or {}).get("bbox_norm"), "click")
            sub.append(click_act)
            if click_act.result != "ok":
                return click_act, sub, meta
            text = str(hint.get("text") or (exec_res or {}).get("text") or "")
            if not text:
                try:
                    text = await asyncio.to_thread(self.planner.write_text, exec_step.text_intent or exec_step.instruction,
                                                   "", context_summary=exec_step.instruction)
                except Exception:
                    text = ""
            if not text:
                return ActionResult(type="type_text", result="failed", error="没有可输入的文字", latency_ms=1), sub, meta
            self._emit("text", text=text)
            t_act = await asyncio.to_thread(self.executor.type_text, text, exec_step, plan, obs)
            sub.append(t_act)
            act = t_act
            if t_act.result == "ok" and action in ("type_and_enter", "type_and_send"):
                await asyncio.sleep(max(0.0, float(self.cfg.get("verify.text_send_pause_s", 0.2) or 0.2)))
                s_act = await asyncio.to_thread(self.executor.press_key, "return", exec_step, plan, obs)
                sub.append(s_act)
                act = s_act
            return act, sub, meta
        if action == "key":
            keys = str(hint.get("keys") or (exec_res or {}).get("keys") or "").strip()
            if not keys:
                return ActionResult(type="press_key", result="failed", error="hint 缺少快捷键 keys", latency_ms=1), sub, meta
            act = await asyncio.to_thread(self.executor.press_key, keys, exec_step, plan, obs)
            sub.append(act)
            return act, sub, meta
        if action == "open_app":
            target = str(hint.get("target") or hint.get("text") or (exec_res or {}).get("text") or "").strip()
            if not target:
                return ActionResult(type="open_app", result="failed", error="hint 缺少 open_app 目标", latency_ms=1), sub, meta
            meta["expected_app"] = target
            act = await asyncio.to_thread(self.executor.open_app, target, exec_step, plan, obs)
            sub.append(act)
            if act.result == "ok":
                # open -a returns before the app becomes frontmost; give it a fixed settle, then obs verifies
                # that the target app really became frontmost (app_changed alone is not enough if it opened behind)
                await asyncio.sleep(self.open_app_settle_ms / 1000.0)
            return act, sub, meta
        if action == "scroll":
            dy = float(hint.get("dy", -10) if hint.get("dy") is not None else (exec_res or {}).get("dy", -10) or -10)
            dx = float(hint.get("dx", 0) if hint.get("dx") is not None else (exec_res or {}).get("dx", 0) or 0)
            act = await asyncio.to_thread(self.executor.scroll, dy, obs, dx=dx,
                                          duration_s=hint.get("duration_s"), speed=hint.get("speed"))
            sub.append(act)
            return act, sub, meta
        if action == "draw":
            if not isinstance(exec_res, dict) or not exec_res.get("ok"):
                why = str((exec_res or {}).get("reason") or (exec_res or {}).get("error") or "绘图规划失败")[:180]
                return ActionResult(type="draw", result="failed", error=why, latency_ms=1), sub, meta
            strokes = exec_res.get("strokes") or []
            canvas = exec_res.get("canvas_norm") or self.cfg.get("draw.default_canvas_norm", [80, 160, 920, 900])
            try:
                cx0, cy0, cx1, cy1 = [max(0.0, min(1000.0, float(v))) for v in list(canvas)[:4]]
                if cx1 < cx0:
                    cx0, cx1 = cx1, cx0
                if cy1 < cy0:
                    cy0, cy1 = cy1, cy0
                if cx1 - cx0 >= 20 and cy1 - cy0 >= 20:
                    meta["roi_norm"] = [round(cx0, 1), round(cy0, 1), round(cx1 - cx0, 1), round(cy1 - cy0, 1)]
            except Exception:
                pass
            meta["canvas_norm"] = list(canvas) if isinstance(canvas, (list, tuple)) else canvas
            try:
                meta["draw_path"] = _stroke_polylines_global(canvas, strokes, obs.frame_bounds())
            except Exception:
                meta["draw_path"] = []
            act = await asyncio.to_thread(
                self.executor.draw_strokes, strokes, obs, canvas, step=exec_step, plan=plan,
                duration_s=step.draw_duration_s, speed=step.draw_speed,
            )
            sub.append(act)
            return act, sub, meta
        return ActionResult(type=action, result="failed", error=f"hint_pipeline 暂不支持动作 {action}（请 replan）", latency_ms=1), sub, meta

    def _draw_stroke_diff(self, before: Observation, after: Observation, draw_path) -> tuple[bool, float, float]:
        """Detect whether new ink pixels appeared along the intended draw stroke path.

        A thin mouse-drawn line changes only ~0.05–0.2% of a large canvas ROI (below the old 0.2% ROI
        threshold, causing successful tiny strokes to be retried forever), while an unrelated toolbar/caret
        change can make the ROI diff large even when the stroke was not drawn at all. Sampling small patches
        around the planned polyline (in full-resolution screenshot pixels) is both more sensitive and safer.
        Returns (changed, changed_fraction, ratio_inside_path_bbox).
        """
        b_img, a_img = before.screenshot, after.screenshot
        if b_img is None or a_img is None or b_img.size != a_img.size:
            return False, 0.0, 0.0
        frame = before.frame_bounds()
        if frame is None or frame.w <= 1 or frame.h <= 1:
            return False, 0.0, 0.0
        w, h = b_img.size
        sx, sy = float(w) / float(frame.w), float(h) / float(frame.h)
        samples: list[tuple[float, float]] = []
        for poly in (draw_path or []):
            if not isinstance(poly, (list, tuple)) or len(poly) < 2:
                continue
            for i, p in enumerate(poly):
                try:
                    gx, gy = float(p[0]), float(p[1])
                except (TypeError, ValueError, IndexError):
                    continue
                samples.append((gx, gy))
                if i + 1 < len(poly):
                    try:
                        nx, ny = float(poly[i + 1][0]), float(poly[i + 1][1])
                        samples.append(((gx + nx) / 2.0, (gy + ny) / 2.0))
                    except (TypeError, ValueError, IndexError):
                        pass
        if not samples:
            return False, 0.0, 0.0
        if len(samples) > 80:
            stride = len(samples) / 80.0
            samples = [samples[min(len(samples) - 1, int(i * stride))] for i in range(80)]
        try:
            b_rgb = b_img.convert("RGB")
            a_rgb = a_img.convert("RGB")
            bp, ap = b_rgb.load(), a_rgb.load()
        except Exception:
            return False, 0.0, 0.0
        rad = max(3, int(round(6.0 * max(sx, sy))))  # ~6pt tolerance around the intended path
        stride = 2 if rad > 8 else 1
        changed = total = 0
        xs_px: list[int] = []
        ys_px: list[int] = []
        for gx, gy in samples:
            cx = int(round((gx - frame.x) * sx))
            cy = int(round((gy - frame.y) * sy))
            if cx < -rad or cy < -rad or cx > w + rad or cy > h + rad:
                continue
            xs_px.append(cx)
            ys_px.append(cy)
            total += 1
            x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
            y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
            hit = False
            for yy in range(y0, y1, stride):
                for xx in range(x0, x1, stride):
                    rb, gb, bb = bp[xx, yy]
                    ra, ga, ba = ap[xx, yy]
                    if abs(rb - ra) > 24 or abs(gb - ga) > 24 or abs(bb - ba) > 24:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                changed += 1
        frac = (changed / float(total)) if total else 0.0
        ratio = 0.0
        if xs_px and ys_px:
            pad = rad + 2
            bx0, by0 = max(0, min(xs_px) - pad), max(0, min(ys_px) - pad)
            bx1, by1 = min(w, max(xs_px) + pad + 1), min(h, max(ys_px) + pad + 1)
            bw, bh = bx1 - bx0, by1 - by0
            if bw >= 2 and bh >= 2:
                bbox_norm = [bx0 / w * 1000.0, by0 / h * 1000.0, bw / w * 1000.0, bh / h * 1000.0]
                ratio = region_diff_ratio(b_img, a_img, bbox_norm=bbox_norm, margin_norm=0.0,
                                          analysis_width=max(w, 720), pixel_threshold=22)
        ok = (frac >= 0.40 and changed >= 2) or ratio > self.draw_pixel_diff_threshold
        return ok, frac, ratio

    def _verify_change(self, before: Observation, after: Observation, *, point_norm, roi_norm, action_type: str,
                       expected_app: str = "", draw_path=None) -> dict:
        """Single-step success = screenshot comparison shows change (ROI around target + window/app/title change)."""
        t0 = time.perf_counter()
        threshold = (min(self.pixel_diff_threshold, self.draw_pixel_diff_threshold)
                     if action_type == "draw" else self.pixel_diff_threshold)
        out: dict[str, Any] = {"status": "UNCHANGED", "method": "roi_pixel_diff", "ratio": 0.0,
                               "threshold": threshold, "roi_norm": roi_norm,
                               "window_changed": False, "delayed_recheck": False}
        if before is None or after is None or before.screenshot is None or after.screenshot is None:
            out["status"] = "UNKNOWN"; out["reason"] = "缺少前后截图"
            self.timings["verify_ms"] += int((time.perf_counter() - t0) * 1000)
            return out
        # app / window / title change is already a strong change signal (open_app, dialog open/close, switch)
        b_app, a_app = (before.app_pid, before.app_bundle), (after.app_pid, after.app_bundle)
        b_win, a_win = before.window, after.window
        if b_app != a_app:
            out.update(status="CHANGED", window_changed=True, reason="app_changed")
        elif (b_win is None) != (a_win is None) or (b_win and a_win and (b_win.window_id != a_win.window_id)):
            # A window-id swap alone is not a successful action: popups/dropdowns are separate windows of the
            # same app and appear/disappear without the main UI changing. Only count it when the window identity
            # changed meaningfully (title or bounds), otherwise fall through to pixel comparison below.
            title_changed = bool((b_win.title if b_win else "") or (a_win.title if a_win else "")) and \
                ((b_win.title if b_win else "") != (a_win.title if a_win else ""))
            ba = (b_win.bounds.area if b_win else 0.0) or 0.0
            aa = (a_win.bounds.area if a_win else 0.0) or 0.0
            area_changed = bool(ba > 0 and aa > 0 and (aa > ba * 1.25 or aa < ba * 0.8))
            if title_changed or area_changed:
                out.update(status="CHANGED", window_changed=True, reason="window_title_changed" if title_changed else "window_changed")
        elif b_win and a_win and ((b_win.title or "") != (a_win.title or "")):
            out.update(status="CHANGED", window_changed=True, reason="window_title_changed")
        if before.screenshot.size != after.screenshot.size:
            out.update(status="CHANGED", window_changed=True, reason="screenshot_size_changed")
        if out["status"] != "CHANGED":
            if action_type == "draw":
                if draw_path:
                    ok_draw, frac, path_ratio = self._draw_stroke_diff(before, after, draw_path)
                    out["draw_path_fraction"] = round(frac, 3)
                    out["draw_path_ratio"] = round(path_ratio, 5)
                    roi_ratio = region_diff_ratio(before.screenshot, after.screenshot, bbox_norm=roi_norm,
                                                  margin_norm=self.roi_margin_norm, analysis_width=self.analysis_width)
                    out["roi_ratio"] = round(roi_ratio, 5)
                    if ok_draw:
                        out.update(status="CHANGED", ratio=round(max(path_ratio, frac), 5),
                                   reason="draw_stroke_pixels_changed")
                    else:
                        out["ratio"] = round(path_ratio, 5)
                else:
                    # No stroke geometry available: use full-res canvas ROI only; never count a whole-frame
                    # toolbar/caret change as ink (draw failures often hide/show the markup toolbar).
                    ratio = region_diff_ratio(before.screenshot, after.screenshot, bbox_norm=roi_norm,
                                              margin_norm=self.roi_margin_norm,
                                              analysis_width=max(before.screenshot.width, 720))
                    out["ratio"] = round(ratio, 5)
                    if ratio > threshold:
                        out.update(status="CHANGED", reason="draw_roi_diff")
            else:
                ratio = region_diff_ratio(before.screenshot, after.screenshot, bbox_norm=roi_norm,
                                          margin_norm=self.roi_margin_norm, analysis_width=self.analysis_width)
                out["ratio"] = round(ratio, 5)
                if ratio > threshold:
                    out["status"] = "CHANGED"
                else:
                    # Fallback: a dialog/menu may open outside the clicked ROI; check the whole frame for a
                    # substantial visual change (threshold filters out menu-bar clock / caret noise).
                    full = region_diff_ratio(before.screenshot, after.screenshot, bbox_norm=None,
                                             margin_norm=0.0, analysis_width=self.analysis_width)
                    out["full_frame_ratio"] = round(full, 5)
                    if full > threshold:
                        out.update(status="CHANGED", ratio=round(full, 5), reason="full_frame_diff")
        if expected_app and out.get("status") == "CHANGED":
            try:
                ok = mac_apps.frontmost_matches(self.cfg, expected_app,
                                                {"bundle_id": after.app_bundle, "name": after.app_name}, after.window)
            except Exception:
                ok = False
            if not ok:
                out.update(status="UNCHANGED", ratio=0.0, reason=f"open_app_target_not_frontmost:{expected_app}",
                           window_changed=False)
        self.timings["verify_ms"] += int((time.perf_counter() - t0) * 1000)
        return out

    def _record_attempt(self, step_index: int, step: PlanStep, hint: dict, action: str, point, roi,
                        exec_res: Optional[dict], run_act: ActionResult, verify: dict, attempt: int) -> dict:
        return {
            "attempt": attempt, "status": "CHANGED" if verify.get("status") == "CHANGED" else
            ("UNCHANGED" if verify.get("status") == "UNCHANGED" else "UNKNOWN"),
            "action": action, "point_norm": point,
            "target": hint.get("target", ""), "text": hint.get("text", ""), "keys": hint.get("keys", ""),
            "result": run_act.result, "error": run_act.error or "",
            "verify": verify,
            "execution_api": {k: (exec_res or {}).get(k) for k in
                              ("status", "confidence", "reason", "bbox_norm", "grid_chain", "grid_used", "grid_refined")},
        }

    async def _predict(self, *, task: str, plan: Plan, cursor: int, executed: list[dict], obs: Observation,
                       previous_failure: Optional[dict], step_no: int,
                       trace_name: Optional[str] = None) -> dict:
        t0 = time.perf_counter()
        try:
            resp = await self._predictor.predict(
                task=task, plan_dict=plan.to_dict(), cursor=cursor, executed=list(executed),
                image_data_url=self._image_url(obs), previous_failure=previous_failure, max_attempts=self.max_attempts,
            )
        except Exception as e:
            resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        self.timings["predictor_ms"] += int((time.perf_counter() - t0) * 1000)
        self.timings["predictor_calls"] += 1
        if self.trace is not None:
            self.trace.save_json(trace_name or f"step_{step_no:03d}_predictor.json", resp)
        return resp

    # ------------------------------------------------------------------ async main loop
    async def _run_async(self, task: str) -> TaskResult:
        self.trace = TraceWriter(self.runs_dir, task, self.cfg)
        result = TaskResult(task=task, trace_dir=str(self.trace.dir))
        own_predictor = self._predictor is None
        own_execution = self._execution is None
        if own_predictor:
            self._predictor = PredictorAPIClient(self.cfg)
        if own_execution:
            self._execution = ExecutionAPIClient(self.cfg)
        try:
            try:
                obs = await asyncio.to_thread(self._light_observe, "initial", 0, "initial")
            except Exception as e:
                return self._finish(result, "FAILED", detail="观测失败", reason=f"截图观测失败: {e}", attribution="OBS_ERROR")
            if self.initial_stabilize_ms > 0:
                # The first frame may catch a window/sidebar/space transition mid-animation (traffic lights shifted
                # off-screen, etc.) which makes the first coordinate click miss and falsely change the ROI.
                # Wait briefly until two consecutive screenshots are stable (bounded).
                t_stab = time.perf_counter()
                deadline = t_stab + self.initial_stabilize_ms / 1000.0
                prev_obs = obs
                i = 0
                while time.perf_counter() < deadline:
                    await asyncio.sleep(0.12)
                    i += 1
                    nxt = await asyncio.to_thread(self._light_observe, "initial_stable", 0, f"initial_stable_{i}")
                    try:
                        diff = region_diff_ratio(prev_obs.screenshot, nxt.screenshot,
                                                 analysis_width=self.analysis_width)
                    except Exception:
                        diff = 1.0
                    same_app = (prev_obs.app_pid == nxt.app_pid and prev_obs.app_bundle == nxt.app_bundle and
                                (prev_obs.window.window_id if prev_obs.window else 0) ==
                                (nxt.window.window_id if nxt.window else 0))
                    obs = nxt
                    prev_obs = nxt
                    if same_app and diff <= self.initial_stable_diff:
                        break
                waited = int((time.perf_counter() - t_stab) * 1000)
                if i > 0:
                    self._note(f"  [obs] 初始画面稳定等待 {waited}ms（diff={diff:.5f}，防止窗口/动画过渡中误点）")
                    if self.trace is not None:
                        self.trace.save_image("initial.png", obs.screenshot)
                        self.trace.save_json("initial_obs.json", light_obs_summary(obs))
            t_plan = time.perf_counter()
            plan = await asyncio.to_thread(self.planner.plan, task, self._summary(obs))
            self.timings["plan_ms"] += int((time.perf_counter() - t_plan) * 1000)
            self.trace.save_json("plan_v0.json", plan.to_dict())
            self._emit("plan", plan=plan, ms=self.timings["plan_ms"])
            direct_answer = str(getattr(plan, "direct_answer", "") or "").strip()
            if direct_answer:
                # Pure chat/Q&A input: answer directly in text, no GUI observation/action needed beyond planning.
                self._finish(result, "SUCCESS", detail="直接回答（未执行动作）", reason=direct_answer,
                             hints_used=0, done_source="direct_answer")
                return result
            if str(getattr(plan, "clarification_question", "") or "").strip():
                return self._clarification_finish(result, plan, hints_used=0)
            self._note(f"  [hint] 架构：Planner(开始/replan) + Predictor(只出 hint，支持超前预取) + 本地异步 Executor 循环 + 执行 API(hint+一张图，纯坐标)；"
                       f"轻量观测=纯截图+窗口元数据（无 AX 树/OCR/候选）"
                       + ("；超前预取=下一 hint 的 Predictor 询问与当前执行/等待并行" if self.spec_prefetch else ""))

            executed: list[dict] = []
            hints_used = 0
            cursor = 0
            previous_failure: Optional[dict] = None
            failure_counts: dict[str, int] = {}
            last_obs = obs
            step_no = 1
            spec_pred: Optional[dict] = None   # prefetched Predictor reply for the current cursor state
            spec_pred_tag = ""
            spec_saved_ms = 0
            spec_complete_candidate = False    # prefetch predicted task completion under assumed success
            direct_first_pred: Optional[dict] = None
            if self.direct_first_step:
                fh = self._direct_first_hint(plan, obs)
                if fh:
                    direct_first_pred = {
                        "ok": True, "step_index": 0, "task_complete": False, "needs_replan": False,
                        "prev_step_ok": None, "prev_step_note": "",
                        "reason": "按计划第一步直接执行（跳过首个 Predictor 同步等待）",
                        "hint": fh, "invalid_hint": "", "direct_first": True,
                    }

            while True:
                if self._stop():
                    return self._finish(result, "ABORTED", detail="用户停止", reason="stopped by user", attribution="ABORTED", hints_used=hints_used)
                if spec_complete_candidate and self.rule_engine is not None and (plan.done_rule or {}):
                    spec_complete_candidate = False
                    try:
                        checks = [c for c in RuleEngine.extract_checks(plan.done_rule or {})
                                  if str(c.get("type", "")) in EXPLICIT_CHECK_TYPES]
                    except Exception:
                        checks = []
                    if checks:
                        try:
                            ok_fast = bool(await asyncio.to_thread(self.rule_engine.rule_done, plan, last_obs))
                        except Exception:
                            ok_fast = False
                        if ok_fast:
                            self.timings["fast_completion"] = self.timings.get("fast_completion", 0) + 1
                            self._note("  [done_rule] 真实截图通过本地完成条件校验，且超前预测指向完成 → 跳过最后一次 Predictor 同步等待")
                            return self._finish(result, "SUCCESS", detail="任务完成（本地 done_rule 校验）",
                                                reason="done_rule satisfied on post-action screenshot",
                                                hints_used=hints_used, done_source="done_rule_fast")
                        self._note("  [done_rule] 快速完成校验未通过，回退到真实截图询问 Predictor")
                spec_complete_candidate = False
                if hints_used >= self.max_hints:
                    # Max hints already executed: no more hints will run, so clean any unused cached coordinate
                    # prefetch before the final completion check/finish stats.
                    await self._cancel_coord_prefetch("max_hints_final_check")
                    # The last action may have just completed the task, so give the Predictor one final
                    # completion check on the freshest real screenshot before TIMEOUT.
                    final_pred = await self._predict(
                        task=task, plan=plan, cursor=cursor, executed=executed, obs=last_obs,
                        previous_failure=previous_failure, step_no=step_no,
                        trace_name=f"step_{step_no:03d}_final_predictor.json",
                    )
                    self._note(f"  [predictor] 达到 max_hints={self.max_hints}，做最后一次完成检查：task_complete={final_pred.get('task_complete')} "
                               f"reason={str(final_pred.get('reason') or '')[:90]}")
                    if final_pred.get("ok") and final_pred.get("task_complete"):
                        ok_final = True
                        if self.rule_engine is not None and (plan.done_rule or {}):
                            try:
                                checks = [c for c in RuleEngine.extract_checks(plan.done_rule or {})
                                          if str(c.get("type", "")) in EXPLICIT_CHECK_TYPES]
                            except Exception:
                                checks = []
                            if checks:
                                try:
                                    ok_final = bool(await asyncio.to_thread(self.rule_engine.rule_done, plan, last_obs))
                                except Exception:
                                    ok_final = True
                                if ok_final:
                                    self._note("  [done_rule] task_complete 通过本地完成条件校验")
                                else:
                                    self._note("  [done_rule] 最终 task_complete 被拒绝：完成条件尚未满足")
                        if ok_final:
                            return self._finish(result, "SUCCESS", detail="任务完成（Predictor 判定）",
                                                reason=f"task_complete: {str(final_pred.get('reason') or '')[:160]}",
                                                hints_used=hints_used, done_source="predictor")
                    return self._finish(result, "FAILED", detail="超过最大 hint 数",
                                        reason=f"hints_used {hints_used} >= max_hints={self.max_hints}",
                                        attribution="TIMEOUT", hints_used=hints_used)
                # ---- Predictor API (async): sees goal + plan + executed + latest screenshot
                if direct_first_pred is not None:
                    pred = direct_first_pred
                    direct_first_pred = None
                    self.timings["direct_first_steps"] += 1
                    self._note("  [direct] 按计划直接执行第一步（跳过首个 Predictor 同步等待；Predictor 预取随执行并行发出）")
                    if self.trace is not None:
                        self.trace.save_json(f"step_{step_no:03d}_predictor.json", {**pred, "direct_consumed": True})
                elif spec_pred is not None:
                    pred = spec_pred
                    spec_pred = None
                    tag = spec_pred_tag
                    spec_pred_tag = ""
                    self._note(f"  [spec] 命中超前预测 hint" + (f"（失败分支）" if tag else "")
                               + f"（推断等待已与上一步执行并行隐藏约 {spec_saved_ms}ms）")
                    if self.trace is not None:
                        self.trace.save_json(f"step_{step_no:03d}_predictor.json", {**pred, "speculative_consumed": True})
                else:
                    t_pred = time.perf_counter()
                    pred = await self._predict(task=task, plan=plan, cursor=cursor, executed=executed, obs=last_obs,
                                               previous_failure=previous_failure, step_no=step_no)
                if not pred.get("ok"):
                    self._last_failure_context = {
                        "last_error": str(pred.get("error") or "Predictor 调用失败"),
                        "last_hint": self._last_failure_context.get("last_hint") or {},
                    }
                    return self._finish(result, "FAILED", detail="Predictor 调用失败", reason=str(pred.get("error") or "unknown")[:240],
                                        attribution="ENV", hints_used=hints_used)
                prev_ok = pred.get("prev_step_ok")
                prev_note = pred.get("prev_step_note") or ""
                self._note(f"  [predictor] step_index={pred.get('step_index')} task_complete={pred.get('task_complete')} "
                           f"needs_replan={pred.get('needs_replan')} prev_ok={prev_ok} reason={str(pred.get('reason') or '')[:90]}")
                if prev_ok is False and executed:
                    self._note(f"  [predictor] 上一步复核未通过：{prev_note[:100]}")
                if pred.get("task_complete"):
                    # Objective completion guard: Predictor is vision-only and can mistake similar pages/domains
                    # (e.g. example.com vs example.org both show "Example Domain"). Before accepting SUCCESS,
                    # evaluate the plan's explicit done_rule on the latest screenshot (may lazily OCR once).
                    rej = ""
                    if self.rule_engine is not None and (plan.done_rule or {}):
                        try:
                            checks = [c for c in RuleEngine.extract_checks(plan.done_rule or {})
                                      if str(c.get("type", "")) in EXPLICIT_CHECK_TYPES]
                        except Exception:
                            checks = []
                        if checks:
                            try:
                                ok_done = bool(await asyncio.to_thread(self.rule_engine.rule_done, plan, last_obs))
                            except Exception:
                                ok_done = True
                            if not ok_done:
                                rej = ("Predictor 判定 task_complete，但本地 done_rule 校验未通过（截图中尚未满足完成条件）："
                                       + json.dumps(plan.done_rule, ensure_ascii=False)[:400])
                                self.timings["completion_rejects"] = self.timings.get("completion_rejects", 0) + 1
                                self._note(f"  [done_rule] task_complete 被拒绝（{self.timings['completion_rejects']}/3）：完成条件尚未满足，回问 Predictor")
                            else:
                                self._note("  [done_rule] task_complete 通过本地完成条件校验")
                    if rej:
                        hints_used += 1
                        previous_failure = {"reason": rej[:600], "step_index": cursor, "done_rule": plan.done_rule}
                        await self._cancel_coord_prefetch("completion_rejected")
                        if self.timings.get("completion_rejects", 0) >= 3:
                            return self._finish(result, "FAILED", detail="完成条件未满足", reason=rej[:240],
                                                attribution="VERIFY_WRONG", hints_used=hints_used)
                        if hints_used >= self.max_hints:
                            return self._finish(result, "FAILED", detail="超过最大 hint 数", reason=rej[:240],
                                                attribution="TIMEOUT", hints_used=hints_used)
                        await asyncio.sleep(0.05)
                        continue
                    await self._cancel_coord_prefetch("task_complete")
                    return self._finish(result, "SUCCESS", detail="任务完成（Predictor 判定）",
                                        reason=f"task_complete: {str(pred.get('reason') or '')[:160]}",
                                        hints_used=hints_used, done_source="predictor")
                if pred.get("needs_replan"):
                    self.timings["replans"] += 1
                    why = f"Predictor needs_replan: {pred.get('reason') or prev_note or 'screenshot/plan mismatch'}"
                    await self._cancel_coord_prefetch("needs_replan")
                    new_plan = await self._replan(plan, task, last_obs, executed, why)
                    if new_plan is None:
                        return self._finish(result, "FAILED", detail="重规划失败", reason=why, attribution="PLAN_WRONG", hints_used=hints_used)
                    if str(getattr(new_plan, "clarification_question", "") or "").strip():
                        return self._clarification_finish(result, new_plan, hints_used=hints_used)
                    plan = new_plan; cursor = 0; previous_failure = None; failure_counts.clear()
                    continue
                hint = pred.get("hint")
                step_index = int(pred.get("step_index", cursor) or 0)
                if pred.get("invalid_hint"):
                    hints_used += 1
                    previous_failure = {"reason": str(pred.get("invalid_hint"))[:240], "step_index": cursor}
                    self._note(f"  [hint] Predictor 给出了无效 hint：{str(pred.get('invalid_hint'))[:120]} → 回问 Predictor 修正")
                    await asyncio.sleep(0.05)
                    continue
                if not isinstance(hint, dict) or not hint.get("action"):
                    # Predictor neither completed, replanned, nor gave a hint (often "waiting for page load"):
                    # auto-wait briefly and ask again instead of failing the task.
                    hints_used += 1
                    hint = {"action": "wait", "wait_ms": 800.0, "target": "等待界面稳定/加载", "confidence": 0.4}
                    self._note(f"  [hint] Predictor 未给 hint 也未判定完成/重规划（{str(pred.get('reason') or '')[:70]}）→ 自动 wait 800ms 后重问")
                if not plan.steps:
                    return self._finish(result, "FAILED", detail="计划为空", reason="当前计划没有子目标", attribution="PLAN_WRONG", hints_used=hints_used)
                if step_index >= len(plan.steps):
                    h_act = normalize_action((hint or {}).get("action"), "") if isinstance(hint, dict) else ""
                    if h_act and h_act != "wait":
                        # All planned steps are done, but Predictor still gives a concrete corrective hint
                        # (e.g. the drawn shape is the wrong color -> re-open the color palette). Execute the
                        # hint in the context of the last plan step instead of replan-looping on the same plan.
                        step_index = len(plan.steps) - 1
                        self._note(f"  [hint] 计划步骤已执行完，但 Predictor 给出补救 hint（{h_act} "
                                   f"{str(hint.get('target') or '')[:40]}）→ 在最后一步上下文继续执行")
                    else:
                        # plan steps all executed but Predictor didn't mark task_complete -> ask Planner to repair plan
                        self.timings["replans"] += 1
                        why = f"计划步骤已全部执行（step_index={step_index}/{len(plan.steps)}），但任务尚未完成：{pred.get('reason') or ''}"
                        await self._cancel_coord_prefetch("replan")
                        new_plan = await self._replan(plan, task, last_obs, executed, why)
                        if new_plan is None:
                            return self._finish(result, "FAILED", detail="计划已执行完但未完成", reason=why, attribution="VERIFY_WRONG", hints_used=hints_used)
                        if str(getattr(new_plan, "clarification_question", "") or "").strip():
                            return self._clarification_finish(result, new_plan, hints_used=hints_used)
                        plan = new_plan; cursor = 0; previous_failure = None; failure_counts.clear()
                        continue
                cursor = step_index
                plan.cursor = cursor
                step = plan.steps[cursor]
                action = normalize_action(hint.get("action"), "click")
                hint["action"] = action
                hints_used += 1
                self.timings["hints"] += 1
                self._note(f"  [hint #{hints_used}] step={cursor + 1}「{step.instruction[:40]}」action={action} "
                           f"target={str(hint.get('target') or '')[:60]} text={str(hint.get('text') or '')[:40]!r} "
                           f"keys={hint.get('keys') or ''} conf={float(hint.get('confidence') or 0):.2f}")
                self._last_failure_context = {"last_hint": dict(hint), "last_action": action}
                if self.trace is not None:
                    self.trace.save_json(f"step_{step_no:03d}_hint.json", {"hint": hint, "step_index": cursor,
                                                                          "predictor": pred, "executed_count": len(executed)})
                # Cached coordinates from the previous step's Predictor prefetch are single-use for this hint:
                # if the actual action is not coordinate-based or context (plan/cursor/step/hint) already drifted,
                # reject/cancel before launching the next prefetch or executing anything.
                if self._coord_prefetch is not None:
                    st = self._coord_prefetch
                    if action not in NEED_POINT_ACTIONS:
                        why = f"action_not_point:{action}"
                    else:
                        why = self._coord_context_error(st, plan=plan, cursor=cursor, step_no=step_no,
                                                        hint=hint, action=action)
                    if why:
                        await self._reject_coord_prefetch(why)
                if action == "wait":
                    await self._cancel_coord_prefetch("wait_action")
                    try:
                        wait_ms = max(200.0, min(5000.0, float(hint.get("wait_ms", 800) or 800)))
                    except (TypeError, ValueError):
                        wait_ms = 800.0
                    self._note(f"  [wait] 等待 {wait_ms:.0f}ms 后重新截图预测（{str(hint.get('target') or '界面加载/过渡')[:60]}）")
                    await asyncio.sleep(wait_ms / 1000.0)
                    last_obs = await asyncio.to_thread(self._light_observe, "wait", step_no, f"step_{step_no:03d}_wait")
                    executed.append({"step_id": cursor + 1, "instruction": step.instruction, "hint": hint,
                                     "attempts": [], "verify": "WAITED", "note": f"wait {wait_ms:.0f}ms"})
                    previous_failure = None
                    step_no += 1
                    continue

                # start speculative Predictor call for the NEXT hint before calling 执行 API / local action
                # (draw changes the visual result itself, so the next Predictor must see the post-draw screenshot
                #  rather than reason from the stale pre-draw frame: skip prefetch for draw)
                if self.spec_prefetch and action != "draw":
                    self._start_prefetch(task=task, plan=plan, cursor=cursor, executed=executed, hint=hint,
                                         obs=last_obs, step_no=step_no)
                elif self.spec_prefetch and action == "draw":
                    self._note("  [spec] draw 结果强依赖新画面，跳过超前预测（画完后用最新截图同步问 Predictor）")

                # ---- Executor loop for this hint: async 执行 API calls + local action + pixel-diff verify
                hint_attempts: list[dict] = []
                hint_success = False
                last_after: Optional[Observation] = last_obs
                current_obs: Observation = last_obs
                failed_points: list[tuple[str, list[float], str]] = []
                for attempt in range(1, self.max_attempts + 1):
                    if self._stop():
                        return self._finish(result, "ABORTED", detail="用户停止", reason="stopped by user", attribution="ABORTED", hints_used=hints_used)
                    # Always use the freshest screenshot (including the result of a failed previous attempt), so the
                    # execution API can correct a missed point and Predictor never reasons from a stale frame.
                    before_obs = current_obs
                    exec_res: Optional[dict] = None
                    if action == "draw":
                        t_e = time.perf_counter()
                        plan_fn = getattr(self._execution, "plan_drawing", None)
                        if not callable(plan_fn):
                            exec_res = {"ok": False, "status": "failed", "action": "draw",
                                        "error": "当前执行客户端不支持 plan_drawing", "reason": "当前执行客户端不支持 plan_drawing"}
                        else:
                            try:
                                exec_res = await plan_fn(hint, self._image_url(before_obs), list(hint_attempts))
                            except Exception as e:
                                exec_res = {"ok": False, "status": "failed", "action": "draw",
                                            "error": f"{type(e).__name__}: {e}", "reason": f"{type(e).__name__}: {e}"[:200]}
                        self.timings["execution_ms"] += int((time.perf_counter() - t_e) * 1000)
                        self.timings["execution_calls"] += 1
                        # For explicit handwritten-text requests (e.g. 手写“你好”), VLM-invented freehand
                        # strokes are often illegible. Keep the API's canvas_norm but replace strokes with
                        # deterministic system-font outline polylines (still drawn via mouse by draw_strokes).
                        if isinstance(exec_res, dict) and exec_res.get("ok"):
                            try:
                                drawn_text = apply_text_strokes_override(exec_res, hint, before_obs)
                                if drawn_text:
                                    self._note(
                                        f"  [draw] 文字绘制“{drawn_text}” → 本地字体轮廓矢量笔画"
                                        f"（font={(exec_res.get('text_render') or {}).get('font', '')}，"
                                        f"strokes={exec_res.get('count')}，替代模型自由笔画）"
                                    )
                            except Exception as e:
                                self._note(f"  [draw] 文字轮廓渲染跳过：{type(e).__name__}: {e}")
                        if self.trace is not None:
                            self.trace.save_json(f"step_{step_no:03d}_try{attempt}_execution.json", exec_res)
                        self._note(f"  [执行 API] attempt={attempt} status={exec_res.get('status')} action=draw "
                                   f"canvas={exec_res.get('canvas_norm')} strokes={exec_res.get('count', len(exec_res.get('strokes') or []))} "
                                   f"points={exec_res.get('total_points', '')} conf={float(exec_res.get('confidence') or 0):.2f} "
                                   f"reason={str(exec_res.get('reason') or exec_res.get('error') or '')[:80]}")
                        if not exec_res.get("ok"):
                            self._last_failure_context["last_exec_reason"] = str(
                                exec_res.get("reason") or exec_res.get("error") or "")[:200]
                            hint_attempts.append({"attempt": attempt, "status": "FAILED", "action": "draw",
                                                  "verify": {"status": "UNKNOWN"},
                                                  "error": str(exec_res.get("reason") or exec_res.get("error") or "")[:180],
                                                  "execution_api": {k: exec_res.get(k) for k in ("status", "reason")}})
                            self.timings["attempts"] += 1
                            continue
                    elif action in NEED_POINT_ACTIONS:
                        exec_res = None
                        if attempt == 1:
                            # Only the first attempt may reuse a validated coordinate prefetch; never wait for an
                            # unfinished background task. The actual action below still goes through _perform_hint
                            # / ActionExecutor / SafetyGuard exactly like a synchronous Execution API reply.
                            exec_res = await self._try_use_coord_prefetch(
                                hint=hint, action=action, plan=plan, cursor=cursor,
                                step_no=step_no, obs=before_obs)
                            if exec_res is not None:
                                if self.trace is not None:
                                    self.trace.save_json(f"step_{step_no:03d}_try{attempt}_execution.json",
                                                         {**exec_res, "coord_prefetched": True})
                                self._note(f"  [coord-prefetch] 复用坐标 action={exec_res.get('action')} "
                                           f"point={exec_res.get('point_norm')} bbox={exec_res.get('bbox_norm')} "
                                           f"conf={float(exec_res.get('confidence') or 0):.2f} "
                                           f"reason={str(exec_res.get('reason') or '')[:60]}")
                        if exec_res is None:
                            # Normal synchronous Execution API path. Attempt 2+ always lands here with the full
                            # previous_attempts list (never reuses stale prefetched coordinates).
                            t_e = time.perf_counter()
                            try:
                                exec_res = await self._execution.execute(hint, self._image_url(before_obs), list(hint_attempts),
                                                                         image_pil=before_obs.screenshot)
                            except Exception as e:
                                exec_res = {"ok": False, "status": "failed", "error": f"{type(e).__name__}: {e}", "reason": str(e)[:200]}
                            self.timings["execution_ms"] += int((time.perf_counter() - t_e) * 1000)
                            self.timings["execution_calls"] += 1
                            if self.trace is not None:
                                self.trace.save_json(f"step_{step_no:03d}_try{attempt}_execution.json", exec_res)
                            self._note(f"  [执行 API] attempt={attempt} status={exec_res.get('status')} action={exec_res.get('action')} "
                                       f"point={exec_res.get('point_norm')} bbox={exec_res.get('bbox_norm')} conf={float(exec_res.get('confidence') or 0):.2f} "
                                       + (f"grid={exec_res.get('grid_chain')}{'(精修)' if exec_res.get('grid_refined') else '(格子中心)'} " if exec_res.get("grid_used") else "")
                                       + f"reason={str(exec_res.get('reason') or exec_res.get('error') or '')[:70]}")
                        if not exec_res.get("ok"):
                            self._last_failure_context["last_exec_reason"] = str(
                                exec_res.get("reason") or exec_res.get("error") or "")[:200]
                            hint_attempts.append({"attempt": attempt, "status": "FAILED", "action": action,
                                                  "verify": {"status": "UNKNOWN"}, "error": str(exec_res.get("reason") or exec_res.get("error") or "")[:160],
                                                  "execution_api": {k: exec_res.get(k) for k in ("status", "reason")}})
                            self.timings["attempts"] += 1
                            continue
                        # The execution API sometimes repeats the exact same point on retry even after a
                        # no-change attempt. Clicking the identical spot on an unchanged screen again is
                        # pointless (and may toggle/spam the same control) — skip and let Predictor react.
                        pt = exec_res.get("point_norm")
                        ph_now = before_obs.screenshot_phash
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                            dup = any(a == action and ph == ph_now and
                                      abs(float(p0[0]) - float(pt[0])) <= 3.0 and
                                      abs(float(p0[1]) - float(pt[1])) <= 3.0
                                      for a, p0, ph in failed_points)
                            if dup:
                                hint_attempts.append({"attempt": attempt, "status": "UNCHANGED", "action": action,
                                                      "point_norm": list(pt), "verify": {"status": "UNKNOWN"},
                                                      "error": "执行 API 重复相同坐标（截图未变），跳过重复点击",
                                                      "target": hint.get("target", "")})
                                self.timings["attempts"] += 1
                                self.timings["unchanged"] += 1
                                self._note(f"  [执行 API] attempt={attempt} 与上次失败尝试坐标相同且截图未变 → 跳过重复点击")
                                continue
                    t_a = time.perf_counter()
                    final_act, sub_actions, meta = await self._perform_hint(
                        hint=hint, exec_res=exec_res, obs=before_obs, step=step, plan=plan, action=action)
                    self.timings["action_ms"] += int((time.perf_counter() - t_a) * 1000)
                    if final_act.result != "ok" or final_act.safety_decision != "allow":
                        self._last_failure_context["last_error"] = (
                            final_act.error or final_act.result or ("动作被安全策略拦截" if final_act.safety_decision != "allow" else "")
                        )
                        self._last_failure_context["last_safety"] = (
                            f"{final_act.safety_decision}:{final_act.safety_rule}"
                            if final_act.safety_decision != "allow" else ""
                        )
                    self._emit("action", step=step_no, retry=attempt - 1, action=final_act, actions=sub_actions)
                    if self.trace is not None:
                        self.trace.save_json(f"step_{step_no:03d}_try{attempt}_action.json", {
                            "primary": final_act.to_dict(), "actions": [a.to_dict() for a in sub_actions],
                            "point_norm": meta.get("point_norm"), "roi_norm": meta.get("roi_norm"),
                        })
                    # settle + screenshot compare
                    keys_low = str(hint.get("keys") or "").lower()
                    is_nav = action in ("type_and_enter", "type_and_send") or (
                        action == "key" and ("return" in keys_low or "enter" in keys_low))
                    if final_act.result == "ok":
                        settle_s = (self.navigation_settle_ms if is_nav else self.settle_ms) / 1000.0
                        if settle_s > 0:
                            await asyncio.sleep(settle_s)
                        after_obs = await asyncio.to_thread(self._light_observe, "after", step_no, f"step_{step_no:03d}_try{attempt}_after")
                    else:
                        after_obs = None
                    if after_obs is not None:
                        # even when verification fails, keep the newest frame for retry / next Predictor
                        last_after = after_obs
                        current_obs = after_obs
                    expected_app = meta.get("expected_app", "")
                    verify = self._verify_change(before_obs, after_obs, point_norm=meta.get("point_norm"),
                                                 roi_norm=meta.get("roi_norm"), action_type=final_act.type,
                                                 expected_app=expected_app, draw_path=meta.get("draw_path"))
                    verify["delayed_recheck"] = False
                    self._last_failure_context["last_verify"] = verify
                    if final_act.result == "ok" and verify.get("status") == "UNCHANGED":
                        # Navigation/page loads can take several seconds on slow networks: poll more than once
                        # until the page/screenshot actually changes instead of a single fixed sleep.
                        n_recheck = self.navigation_rechecks if is_nav else (1 if self.recheck_delay_ms > 0 else 0)
                        delay_ms = self.navigation_recheck_delay_ms if is_nav else self.recheck_delay_ms
                        for ri in range(1, n_recheck + 1):
                            if delay_ms <= 0:
                                break
                            await asyncio.sleep(delay_ms / 1000.0)
                            after2 = await asyncio.to_thread(self._light_observe, "after_recheck", step_no,
                                                             f"step_{step_no:03d}_try{attempt}_after{ri + 1}")
                            last_after = after2
                            current_obs = after2
                            verify2 = self._verify_change(before_obs, after2, point_norm=meta.get("point_norm"),
                                                          roi_norm=meta.get("roi_norm"), action_type=final_act.type,
                                                          expected_app=expected_app, draw_path=meta.get("draw_path"))
                            verify2["delayed_recheck"] = True
                            if verify2.get("status") == "CHANGED":
                                after_obs = after2
                                verify = verify2
                                break
                            verify["recheck_ratio"] = verify2.get("ratio")
                            verify["delayed_recheck"] = False
                    if self.trace is not None:
                        self.trace.save_json(f"step_{step_no:03d}_try{attempt}_verify.json", verify)
                    self._note(f"  [verify] single-step={verify.get('status')} ratio={verify.get('ratio')} "
                               f"threshold={verify.get('threshold')} roi={meta.get('roi_norm')} "
                               + (f"reason={verify.get('reason')}" if verify.get("reason") else "")
                               + (" (delayed recheck)" if verify.get("delayed_recheck") else ""))
                    rec_attempt = self._record_attempt(cursor, step, hint, action, meta.get("point_norm"), meta.get("roi_norm"),
                                                       exec_res, final_act, verify, attempt)
                    hint_attempts.append(rec_attempt)
                    self.timings["attempts"] += 1
                    if verify.get("status") == "CHANGED":
                        self.timings["changed"] += 1
                        hint_success = True
                        last_after = after_obs
                        break
                    self.timings["unchanged"] += 1
                    if isinstance(exec_res, dict) and isinstance(exec_res.get("point_norm"), (list, tuple)):
                        failed_points.append((action, list(exec_res.get("point_norm") or []), before_obs.screenshot_phash))
                    if final_act.result != "ok":
                        self._note(f"  [exec] 动作未成功：{final_act.error or final_act.result}")
                # ---- hint finished (success or failed): record executed, then Predictor again
                if hint_success:
                    hr = {"step_id": cursor + 1, "instruction": step.instruction, "hint": hint,
                          "attempts": hint_attempts, "verify": "CHANGED", "note": "screenshot changed"}
                    executed.append(hr)
                    last_obs = last_after or last_obs
                    cursor = min(cursor, len(plan.steps) - 1)
                    previous_failure = None
                    # discard the failure-branch prefetch on success
                    await self._cancel_prefetch("failure")
                    # Consume the prefetched next-hint prediction that was running while we executed.
                    pf_task, pf_meta = self._prefetch_task, self._prefetch_meta
                    self._prefetch_task = None
                    self._prefetch_meta = None
                    if action == "draw" and pf_task is not None:
                        # A draw's visual outcome must be inspected from the fresh screenshot; a prediction made
                        # from the pre-draw frame is stale and would replay the same drawing hint forever.
                        await self._cancel_task(pf_task)
                        await self._cancel_coord_prefetch("draw_stale_prefetch")
                        pf_task, pf_meta = None, None
                        self.timings["prefetch_misses"] += 1
                        self._note("  [spec] draw 后画面已变化，丢弃旧截图超前预测，改用真实截图同步问 Predictor")
                    if pf_task is not None and pf_meta is not None:
                        same_plan = (pf_meta.get("plan_sig") == _plan_signature(plan) and
                                     int(pf_meta.get("cursor", -1)) == int(cursor) and
                                     int(pf_meta.get("step_no", -1)) == int(step_no))
                        if same_plan:
                            elapsed_ms = int((time.perf_counter() - float(pf_meta.get("launched_at", time.perf_counter()))) * 1000)
                            pf, pf_timeout, stopped, was_done = await self._join_prefetch_task(pf_task, self.prefetch_wait_ms)
                            if stopped:
                                return self._finish(result, "ABORTED", detail="用户停止", reason="stopped by user",
                                                    attribution="ABORTED", hints_used=hints_used)
                            pf_pred = (pf or {}).get("pred") if isinstance(pf, dict) else None
                            pf_hint = pf_pred.get("hint") if isinstance(pf_pred, dict) else None
                            # A speculative prefetch sees the pre-action screenshot; it often repeats the hint just
                            # executed verbatim (e.g. type_and_enter the same URL again). Never replay the just-
                            # succeeded action blindly — fall back to a live Predictor call on the fresh screenshot.
                            duplicate = bool(pf and pf.get("usable") and isinstance(pf_hint, dict)
                                             and _hints_duplicate(pf_hint, hint))
                            if pf and pf.get("usable") and not duplicate:
                                spec_pred = pf.get("pred")
                                spec_pred_tag = ""
                                lat = int(pf.get("latency_ms", 0) or 0)
                                # how much of the predictor latency overlapped with execution/action/obs
                                spec_saved_ms = min(lat, elapsed_ms)
                                self.timings["prefetch_hits"] += 1
                                self.timings["prefetch_hidden_ms"] += spec_saved_ms
                                self._note(f"  [spec] 下一步 hint 已就绪（Predictor {lat}ms，其中 {spec_saved_ms}ms 被并行隐藏"
                                           + ("" if was_done else f"，直接复用等待 {max(0, lat - elapsed_ms)}ms") + "）")
                            else:
                                self.timings["prefetch_misses"] += 1
                                await self._cancel_coord_prefetch("success_prefetch_discarded")
                                if pf_timeout:
                                    self._note(f"  [spec] 超前预测等待超过 {self.prefetch_wait_ms}ms 仍未完成 → 取消，改用真实截图同步问 Predictor")
                                elif duplicate:
                                    self._note("  [spec] 超前预测重复了刚成功的动作（旧截图预取）→ 丢弃，改用真实截图同步问 Predictor")
                                elif isinstance(pf_pred, dict) and pf_pred.get("task_complete") and not pf_pred.get("needs_replan"):
                                    spec_complete_candidate = True
                                    self._note("  [spec] 超前预测指向任务完成；下一步先用真实截图做本地 done_rule 校验（通过则免去最后一次 Predictor 等待）")
                                else:
                                    self._note("  [spec] 超前预测未得到可复用的下一步 hint（完成/重规划/无效），改用真实截图同步问 Predictor")
                        else:
                            await self._cancel_task(pf_task)
                            await self._cancel_coord_prefetch("prefetch_context_changed")
                    step_no += 1
                    continue
                # failure branch: cancel the success-assumption prefetch, keep failure-assumption prefetch
                await self._cancel_prefetch("success")
                if action == "draw" and self._fail_prefetch_task is not None:
                    # A failed draw may have changed the app state (e.g. exited drawing mode / showed caret), so
                    # the stale pre-action failure prediction is unreliable; ask Predictor on the fresh frame.
                    await self._cancel_prefetch("failure")
                    self.timings["fail_prefetch_misses"] += 1
                    self._note("  [spec] draw 未生效后画面可能已变化，丢弃旧截图失败分支预测，改用最新截图同步问 Predictor")
                # failed after all attempts -> ask Predictor again (new hint), force replan on repeated identical failures
                hr = {"step_id": cursor + 1, "instruction": step.instruction, "hint": hint,
                      "attempts": hint_attempts, "verify": "UNCHANGED", "note": "image did not change after attempts"}
                executed.append(hr)
                if last_after is not None:
                    last_obs = last_after
                sig = f"{cursor}|{action}|{hint.get('target', '')}|{hint.get('keys', '')}"
                failure_counts[sig] = failure_counts.get(sig, 0) + 1
                pf_reason = "截图对比无变化 / 动作失败，hint 未生效"
                if action == "draw":
                    pf_reason = (
                        "draw 后沿笔画路径没有检测到新墨迹（绘图未生效）。常见原因：已退出绘图模式"
                        "（底部标记/绘图工具栏消失、正文出现文本光标）或笔画起点落在绘图区域外。"
                        "下一步先看截图是否仍在绘图模式；若工具栏消失，先点击工具栏中的标记/绘图按钮"
                        "（圆圈内笔尖图标）重新进入，再给 draw；若仍在绘图模式，换一块画布空白区域并"
                        "确保笔画起点和整条路径都落在画布内（不要越过标题/工具栏/现有绘图对象上边界）。"
                    )
                previous_failure = {"step_index": cursor, "hint": hint, "attempts": hint_attempts[-2:],
                                    "reason": pf_reason}
                step_no += 1
                if failure_counts[sig] >= 3:
                    await self._cancel_prefetch("failure")
                    self.timings["replans"] += 1
                    why = f"同一 hint 连续失败 3 次：{action} {str(hint.get('target') or '')[:60]}"
                    new_plan = await self._replan(plan, task, last_obs, executed, why)
                    if new_plan is None:
                        return self._finish(result, "FAILED", detail="执行失败", reason=why, attribution="EXEC_FAIL", hints_used=hints_used)
                    if str(getattr(new_plan, "clarification_question", "") or "").strip():
                        return self._clarification_finish(result, new_plan, hints_used=hints_used)
                    plan = new_plan; cursor = 0; previous_failure = None; failure_counts.clear()
                    continue
                # consume failure-branch prefetch (started with current hint) so recovery doesn't wait for live Predictor
                pf_task, pf_meta = self._fail_prefetch_task, self._fail_prefetch_meta
                self._fail_prefetch_task = None
                self._fail_prefetch_meta = None
                if pf_task is not None and pf_meta is not None:
                    same_plan = (pf_meta.get("plan_sig") == _plan_signature(plan) and
                                 int(pf_meta.get("cursor", -1)) == int(cursor) and
                                 int(pf_meta.get("step_no", -1)) == int(step_no - 1))
                    if same_plan:
                        elapsed_ms = int((time.perf_counter() - float(pf_meta.get("launched_at", time.perf_counter()))) * 1000)
                        pf, pf_timeout, stopped, was_done = await self._join_prefetch_task(pf_task, self.prefetch_wait_ms)
                        if stopped:
                            return self._finish(result, "ABORTED", detail="用户停止", reason="stopped by user",
                                                attribution="ABORTED", hints_used=hints_used)
                        pf_pred = (pf or {}).get("pred") if isinstance(pf, dict) else None
                        pf_hint = pf_pred.get("hint") if isinstance(pf_pred, dict) else None
                        duplicate = bool(pf and pf.get("usable") and isinstance(pf_hint, dict)
                                         and _hints_duplicate(pf_hint, hint))
                        if pf and pf.get("usable") and not duplicate:
                            spec_pred = pf.get("pred")
                            spec_pred_tag = "failure"
                            lat = int(pf.get("latency_ms", 0) or 0)
                            spec_saved_ms = min(lat, elapsed_ms)
                            self.timings["fail_prefetch_hits"] += 1
                            self.timings["fail_prefetch_hidden_ms"] += spec_saved_ms
                            self._note(f"  [spec] 失败后使用超前预测 hint（Predictor {lat}ms，其中 {spec_saved_ms}ms 被并行隐藏），无需同步等待")
                        else:
                            self.timings["fail_prefetch_misses"] += 1
                            if pf_timeout:
                                self._note(f"  [spec] 失败分支超前预测等待超过 {self.prefetch_wait_ms}ms 仍未完成 → 取消，同步问 Predictor")
                            elif duplicate:
                                self._note("  [spec] 失败分支超前预测重复了失败 hint → 丢弃，同步问 Predictor")
                            else:
                                self._note("  [spec] 失败分支超前预测未得到可复用的替代 hint，同步问 Predictor")
                    else:
                        await self._cancel_task(pf_task)
                # loop again -> Predictor sees executed (with failure attempts) + latest screenshot
        finally:
            await self._cancel_prefetch()
            # Persist timings after final cancellation so coord_prefetch_cancelled / ms are up to date even when
            # a background coordinate prefetch was still active at finish/abort time.
            if self.trace is not None and result.status:
                try:
                    self.trace.save_json("timings.json", {**self.timings, "elapsed_ms": result.elapsed_ms,
                                                          "status": result.status})
                except Exception:
                    pass
            if own_predictor and self._predictor is not None:
                try:
                    await self._predictor.aclose()
                except Exception:
                    pass
            if own_execution and self._execution is not None:
                try:
                    await self._execution.aclose()
                except Exception:
                    pass

    def run(self, task: str) -> TaskResult:
        return asyncio.run(self._run_async(task))
