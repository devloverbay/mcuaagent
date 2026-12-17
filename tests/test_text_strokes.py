"""Tests for deterministic font-outline strokes when a draw hint asks to handwrite explicit text."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from helpers import make_cfg, make_image, make_obs, make_window

from mcuaagent.exec.text_strokes import (
    apply_text_strokes_override, extract_text_to_draw, render_text_strokes,
)
from mcuaagent.models import ActionResult, Plan, PlanStep, Rect
from mcuaagent.runtime.hint_runner import HintPipelineRunner, _stroke_polylines_global


def test_extract_text_to_draw_only_for_explicit_text_hints():
    assert extract_text_to_draw({"action": "draw", "text": "手写“你好”两个字，笔画清晰、大小适中"}) == "你好"
    assert extract_text_to_draw({"action": "draw", "text": "用画笔写下「Hello」"}) == "Hello"
    # shape-only draw hints must not be treated as text
    assert extract_text_to_draw({"action": "draw", "text": "一个红色圆形，线条闭合、简洁"}) == ""
    assert extract_text_to_draw({"action": "draw", "text": "在画布上画一个“爱心”"}) == ""
    # target may contain quoted existing ink, but hint text is authoritative
    assert extract_text_to_draw({
        "action": "draw", "text": "手写“你好”两个字，尽量避开已有笔迹",
        "target": "空白区域（避开已有“PPPP”笔迹）",
    }) == "你好"


def test_render_text_strokes_makes_legible_nonstretched_outline_in_canvas():
    hint = {"action": "draw", "text": "手写“你好”两个字，笔画清晰", "target": "画布中央"}
    canvas = [170.0, 95.0, 500.0, 300.0]
    frame_aspect = 1470.0 / 956.0
    res = render_text_strokes("你好", canvas, frame_aspect=frame_aspect)
    assert res and res["ok"] and res["action"] == "draw"
    assert res["text"] == "你好" and res["count"] >= 4 and res["total_points"] > 80
    pts = [p for st in res["strokes"] for p in st["points"]]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    assert all(0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0 for x, y in pts)
    # strokes are in canvas-local norm1000 and fill most of the canvas vertically (legible size)
    assert max(ys) - min(ys) >= 700.0
    # preserve glyph pixel aspect on a non-square canvas: glyph bbox 193.2 x 94.1 (~2.05)
    canvas_px_w = (canvas[2] - canvas[0]) / 1000.0 * 1470.0
    canvas_px_h = (canvas[3] - canvas[1]) / 1000.0 * 956.0
    disp_w_px = (max(xs) - min(xs)) / 1000.0 * canvas_px_w
    disp_h_px = (max(ys) - min(ys)) / 1000.0 * canvas_px_h
    assert 1.8 <= (disp_w_px / disp_h_px) <= 2.3
    # square canvas without aspect also yields valid strokes
    res2 = render_text_strokes("Hello", [100, 100, 900, 900], frame_aspect=1.0)
    assert res2 and res2["count"] >= 2


def test_apply_text_override_keeps_canvas_and_replaces_nonsense_model_strokes():
    exec_res = {
        "ok": True, "status": "action", "action": "draw",
        "canvas_norm": [170.0, 95.0, 500.0, 300.0],
        "strokes": [{"points": [[200, 150], [220, 150], [220, 200]], "closed": False, "smooth": True}],
        "count": 1, "total_points": 3, "confidence": 0.8, "reason": "模型自由笔画",
    }
    obs = _screen_obs(make_image((20, 20, 20), (2940, 1912)))
    hint = {"action": "draw", "text": "手写“你好”两个字，笔画清晰", "target": "画布中央"}
    drawn = apply_text_strokes_override(exec_res, hint, obs)
    assert drawn == "你好"
    assert exec_res["canvas_norm"] == [170.0, 95.0, 500.0, 300.0]
    assert exec_res["model_strokes_count"] == 1 and exec_res["model_strokes_points"] == 3
    assert exec_res["count"] >= 4 and exec_res["count"] == len(exec_res["strokes"])
    assert exec_res["text_render"]["text"] == "你好" and "系统字体轮廓" in exec_res["reason"]
    assert all(st["smooth"] is False for st in exec_res["strokes"])
    # non-text draw hint is left untouched
    plain = {
        "ok": True, "status": "action", "action": "draw", "canvas_norm": [100, 100, 900, 900],
        "strokes": [{"points": [[100, 100], [500, 500]], "smooth": True}],
        "count": 1, "total_points": 2, "confidence": 0.9, "reason": "circle",
    }
    before = json.dumps(plain, ensure_ascii=False)
    assert apply_text_strokes_override(plain, {"action": "draw", "text": "一个红色圆形"}, obs) == ""
    assert json.dumps(plain, ensure_ascii=False) == before


def _screen_obs(img, *, phase="before", title="测试窗口", app="WPS Office",
                bundle="com.kingsoft.wpsoffice.mac", pid=100, window_id=1, bounds=(0, 0, 1000, 1000)):
    win = make_window(window_id=window_id, pid=pid, title=title, owner=app, bounds=bounds)
    return make_obs(phase=phase, title=title, app=app, bundle=bundle, pid=pid, window_id=window_id,
                    bounds=bounds, screenshot=img, mode="screen", screen_bounds=Rect(0, 0, 1000, 1000),
                    window=win, windows=[win], nodes=[])


def test_runner_draw_text_hint_draws_font_outline_strokes_and_verifies_ink(tmp_path):
    state = {"img": make_image(color=(20, 20, 20), size=(500, 500))}

    class _Planner:
        def plan(self, task, obs_summary):
            return Plan(goal="画你好", steps=[PlanStep(1, "手写你好", action_hint="draw")], done_rule={})

        def replan(self, *a, **k):
            return None

        def write_text(self, intent, task, context_summary=""):
            return intent

    class _Predictor:
        def __init__(self):
            self.replies = [
                {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False,
                 "prev_step_ok": None, "reason": "开始画",
                 "hint": {"action": "draw", "target": "空白画布", "text": "手写“你好”两个字，笔画清晰"}},
                {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False,
                 "prev_step_ok": True, "reason": "已画出清晰可辨的你好", "hint": None},
            ]

        async def predict(self, **kw):
            return self.replies.pop(0)

        async def aclose(self):
            pass

    class _Execution:
        def __init__(self):
            self.draw_calls = []

        async def plan_drawing(self, hint, image_data_url, previous_attempts=None):
            self.draw_calls.append(hint)
            # Deliberately nonsensical VLM strokes — the runner must replace them with font outlines.
            return {
                "ok": True, "status": "action", "action": "draw",
                "canvas_norm": [170.0, 95.0, 500.0, 300.0],
                "strokes": [{"points": [[200, 150], [220, 150], [220, 200]], "closed": False, "smooth": True}],
                "count": 1, "total_points": 3, "confidence": 0.85, "reason": "模型笔画",
            }

        async def execute(self, *a, **k):
            raise AssertionError("draw must not call execute()")

        async def aclose(self):
            pass

    class _DrawExecutor:
        def __init__(self):
            self.calls = []

        def draw_strokes(self, strokes, obs, canvas_norm=None, *, step=None, plan=None, duration_s=None, speed=None, **kw):
            self.calls.append({"strokes": strokes, "canvas_norm": canvas_norm})
            frame = obs.frame_bounds()
            paths = _stroke_polylines_global(canvas_norm, strokes, frame)
            sx = state["img"].width / float(frame.w)
            sy = state["img"].height / float(frame.h)
            dr = ImageDraw.Draw(state["img"])
            for poly in paths:
                dr.line([(int(round(x * sx)), int(round(y * sy))) for x, y in poly],
                        fill=(240, 240, 240), width=2)
            return ActionResult(type="draw", result="ok", method="cgEvent", text="drawn", latency_ms=1)

    def fake_capture(cfg, phase):
        return _screen_obs(state["img"].copy(), phase=phase)

    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__direct_first_step=False,
                   hint_pipeline__speculative_prefetch=False, hint_pipeline__max_attempts=1,
                   hint_pipeline__max_hints=4, hint_pipeline__settle_ms=0,
                   hint_pipeline__recheck_delay_ms=0, hint_pipeline__pixel_diff_threshold=0.004,
                   draw__pixel_diff_threshold=0.002, logging__runs_dir=str(tmp_path),
                   reflection__enabled=False)
    executor = _DrawExecutor()
    execution = _Execution()
    events = []
    runner = HintPipelineRunner(cfg, planner=_Planner(), executor=executor, safety=object(),
                                on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
                                predictor_client=_Predictor(), execution_client=execution,
                                capture_fn=fake_capture)
    result = runner.run("画你好")
    assert result.status == "SUCCESS"
    assert len(execution.draw_calls) == 1 and len(executor.calls) == 1
    used_strokes = executor.calls[0]["strokes"]
    assert len(used_strokes) >= 4 and sum(len(s["points"]) for s in used_strokes) > 80
    assert all(s["smooth"] is False for s in used_strokes)
    assert executor.calls[0]["canvas_norm"] == [170.0, 95.0, 500.0, 300.0]
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "[draw] 文字绘制“你好”" in notes and "本地字体轮廓矢量笔画" in notes
    assert "single-step=CHANGED" in notes
    run_dir = Path(result.trace_dir)
    ex = json.loads((run_dir / "step_001_try1_execution.json").read_text())
    assert ex["text_render"]["text"] == "你好" and ex["model_strokes_count"] == 1
    assert ex["count"] >= 4


def test_hints_duplicate_recognizes_near_reworded_prefetch_target():
    from mcuaagent.runtime.hint_runner import _hints_duplicate
    a = {"action": "click", "target": "备忘录窗口顶部工具栏中的标记/绘图按钮（圆圈内带笔尖的图标）"}
    b = {"action": "click", "target": "备忘录顶部工具栏中的标记/绘图按钮（圆圈内带笔尖的图标）"}
    assert _hints_duplicate(a, b)
    assert not _hints_duplicate({"action": "click", "target": "按钮一"},
                                {"action": "click", "target": "按钮二"})
    assert not _hints_duplicate({"action": "draw", "target": "画布", "text": "你好"},
                                {"action": "click", "target": "画布"})
