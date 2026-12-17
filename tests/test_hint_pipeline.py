"""Tests for the async Hint Pipeline: Predictor hint (no coords) -> Executor async loop -> 执行 API (pure coords)."""
from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from PIL import Image, ImageDraw

from helpers import make_cfg, make_image, make_obs, make_window

from mcuaagent.decision.hint_clients import (
    ExecutionAPIClient, PredictorAPIClient, parse_drawing_reply, parse_execution_reply, parse_grid_choice_reply,
    parse_predictor_reply,
)
from mcuaagent.models import ActionResult, Plan, PlanStep, Rect
from mcuaagent.runtime.hint_runner import HintPipelineRunner


def test_parse_predictor_reply_hint_without_coords():
    r = parse_predictor_reply({
        "step_index": 2, "task_complete": False, "needs_replan": False, "prev_step_ok": True,
        "reason": "点击新建", "hint": {"action": "click", "target": "表格左上角新建按钮",
                                       "context": "顶部工具栏", "done_when": "出现新建菜单", "confidence": 0.88},
    }, n_steps=4, fallback_cursor=0)
    assert r["ok"] and r["step_index"] == 2 and not r["task_complete"] and r["prev_step_ok"] is True
    h = r["hint"]
    assert h["action"] == "click" and h["target"] == "表格左上角新建按钮" and h["confidence"] == pytest.approx(0.88)
    assert "point_norm" not in h and "x" not in h  # Predictor never outputs coordinates in the contract
    # task_complete forces hint None; string hint is coerced
    r2 = parse_predictor_reply({"step_index": 9, "task_complete": True, "hint": {"action": "click", "target": "x"}}, n_steps=3)
    assert r2["task_complete"] and r2["hint"] is None and r2["step_index"] == 3
    r3 = parse_predictor_reply({"step_index": 0, "hint": "点击保存按钮"}, n_steps=2)
    assert r3["hint"]["action"] == "click" and r3["hint"]["target"] == "点击保存按钮"
    # wait action (loading/animation) is allowed; wait_ms clamped
    r4 = parse_predictor_reply({"step_index": 1, "hint": {"action": "wait", "target": "等待页面加载", "wait_ms": 50}},
                               n_steps=3)
    assert r4["hint"]["action"] == "wait" and r4["hint"]["wait_ms"] == 200.0
    # draw action: text carries what to draw; aliases accepted; empty draw content is invalid
    r4d = parse_predictor_reply({"step_index": 2, "hint": {"action": "draw", "target": "备忘录空白画布",
                                                           "draw": "一只简笔画小熊猫"}}, n_steps=3)
    assert r4d["hint"]["action"] == "draw" and r4d["hint"]["text"] == "一只简笔画小熊猫"
    r4e = parse_predictor_reply({"step_index": 2, "hint": {"action": "draw"}}, n_steps=3)
    assert r4e["hint"] is None and "draw hint 缺少" in r4e["invalid_hint"]
    # invalid key combo does not become a blind key press; returned as invalid_hint for Predictor feedback
    r5 = parse_predictor_reply({"step_index": 1, "hint": {"action": "key", "keys": "Safari 当前标签页"}}, n_steps=3)
    assert r5["hint"] is None and "不是合法组合键" in r5["invalid_hint"]
    r6 = parse_predictor_reply({"step_index": 1, "hint": {"action": "key", "keys": "cmd+l"}}, n_steps=3)
    assert r6["hint"]["keys"] == "cmd+l" and not r6["invalid_hint"]


def test_parse_drawing_reply_normalizes_strokes_canvas_and_rejects_empty():
    r = parse_drawing_reply({
        "canvas_norm": [900, 800, 100, 200],  # unordered -> corrected
        "strokes": [
            {"closed": True, "smooth": True, "points": [[100, 100], [200, 120], [150, 220]]},
            {"points": [[1200, -5], [500, 500]]},
            {"points": [[1, 1]]},  # too few points ignored
        ],
        "confidence": 0.8, "reason": "熊猫轮廓",
    }, default_canvas=[80, 160, 920, 900])
    assert r["ok"] and r["canvas_norm"] == [100.0, 200.0, 900.0, 800.0]
    assert len(r["strokes"]) == 2 and r["count"] == 2 and r["total_points"] == 5
    assert r["strokes"][1]["points"][0] == [1000.0, 0.0]  # clamped
    bad = parse_drawing_reply({"strokes": []})
    assert not bad["ok"] and "strokes" in bad["reason"]
    bad2 = parse_drawing_reply({"strokes": [{"points": [[1, 1]]}]})
    assert not bad2["ok"] and "有效笔画" in bad2["reason"]


def test_execution_client_plan_drawing_calls_execution_api_with_screenshot_and_strokes():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = body["messages"][-1]["content"]
        text = content[0]["text"] if isinstance(content, list) else content
        has_image = isinstance(content, list) and any(p.get("type") == "image_url" for p in content)
        seen.append({"text": text, "image": has_image, "max_tokens": body.get("max_tokens"),
                     "system": body["messages"][0]["content"]})
        out = {"canvas_norm": [100, 200, 900, 900],
               "strokes": [{"closed": True, "smooth": True, "points": [[100, 100], [400, 100], [400, 400]]}],
               "confidence": 0.85, "reason": "ok"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(out, ensure_ascii=False)}}]})

    cfg = make_cfg(hint_pipeline__execution__base_url="https://e.test/v1", hint_pipeline__execution__model="m",
                   draw__max_tokens=2500, draw__default_canvas_norm=[80, 160, 920, 900])
    client = ExecutionAPIClient(cfg, transport=httpx.MockTransport(handler))
    res = asyncio.run(client.plan_drawing({"action": "draw", "target": "备忘录画布", "text": "一只简笔画小熊猫"},
                                          "data:image/png;base64,AAA", [{"attempt": 1, "status": "FAILED"}]))
    asyncio.run(client.aclose())
    assert res["ok"] and res["action"] == "draw" and res["canvas_norm"] == [100.0, 200.0, 900.0, 900.0]
    assert res["count"] == 1 and res["total_points"] == 3
    assert len(seen) == 1 and seen[0]["image"] and "绘图执行 API" in seen[0]["system"]
    assert "一只简笔画小熊猫" in seen[0]["text"] and "画布" in seen[0]["text"]
    assert seen[0]["max_tokens"] == 2500


def test_parse_execution_reply_action_point_bbox_and_missing_point():
    r = parse_execution_reply({"status": "action", "action": "click", "point_norm": [510, 420],
                               "bbox_norm": [480, 400, 60, 40], "confidence": 0.91, "reason": "找到按钮"},
                              hint={"action": "click", "target": "保存"})
    assert r["ok"] and r["status"] == "action" and r["point_norm"] == [510.0, 420.0]
    assert r["bbox_norm"] == [480.0, 400.0, 60.0, 40.0] and r["confidence"] == pytest.approx(0.91)
    # click requires a point; missing point -> failed (never blindly click)
    r2 = parse_execution_reply({"status": "action", "action": "click", "bbox_norm": [1, 2, 3, 4]}, hint={"action": "click"})
    assert not r2["ok"] and r2["status"] == "failed" and "缺少 point_norm" in r2["reason"]
    # not_found / ambiguous pass through
    r3 = parse_execution_reply({"status": "not_found", "reason": "没看到"}, hint={"action": "click"})
    assert not r3["ok"] and r3["status"] == "not_found"
    # key hint needs no point
    r4 = parse_execution_reply({"status": "action", "action": "key"}, hint={"action": "key", "keys": "cmd+s"})
    assert r4["ok"] and r4["action"] == "key" and r4["point_norm"] is None
    # clamping
    r5 = parse_execution_reply({"status": "action", "action": "click", "point_norm": [1200, -5]}, hint={"action": "click"})
    assert r5["point_norm"] == [1000.0, 0.0]


def test_parse_grid_choice_reply_walks_cells_without_raw_coordinates():
    from mcuaagent.decision.grid import grid_ids
    ids1 = grid_ids(8, 8, "g1")
    r = parse_grid_choice_reply({"status": "action", "action": "click", "grid_cell": "g1_23",
                                 "confidence": 0.9, "reason": "在第3行第8列"}, hint={"action": "click"}, valid_ids=ids1)
    assert r["ok"] and r["grid_cell"] == "g1_23" and r["confidence"] == pytest.approx(0.9)
    # missing cell / invalid cell must not become a blind click
    r2 = parse_grid_choice_reply({"status": "action", "action": "click"}, hint={"action": "click"}, valid_ids=ids1)
    assert not r2["ok"] and r2["status"] == "failed" and "缺少 grid_cell" in r2["reason"]
    r3 = parse_grid_choice_reply({"status": "action", "action": "click", "grid_cell": "g1_99"},
                                 hint={"action": "click"}, valid_ids=ids1)
    assert not r3["ok"] and r3["status"] == "failed" and "无效" in r3["reason"]
    # not_found/ambiguous pass through; point_norm is optional refinement only
    r4 = parse_grid_choice_reply({"status": "not_found", "reason": "没看到"}, valid_ids=ids1)
    assert not r4["ok"] and r4["status"] == "not_found"
    r5 = parse_grid_choice_reply({"status": "action", "grid_cell": "g1_00", "point_norm": [1200, -5]},
                                 valid_ids=ids1, allow_point=True)
    assert r5["ok"] and r5["point_norm"] == [1000.0, 0.0]


def test_execution_grid_two_level_matrix_returns_cell_center_or_refined_point():
    seen = []
    l2_point = {"value": None}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        content = body["messages"][-1]["content"]
        text = content[0]["text"] if isinstance(content, list) else content
        has_image = isinstance(content, list) and any(p.get("type") == "image_url" for p in content)
        seen.append({"system": system, "text": text, "image": has_image, "model": body["model"]})
        if "粗网格" in text and "局部放大图" not in text:
            out = {"status": "action", "action": "click", "grid_cell": "g1_23", "confidence": 0.9, "reason": "L1"}
        elif l2_point["value"] is None:
            out = {"status": "action", "action": "click", "grid_cell": "g2_005",
                   "point_norm": None, "confidence": 0.95, "reason": "L2"}
        else:
            out = {"status": "action", "action": "click", "grid_cell": "g2_065",
                   "point_norm": l2_point["value"], "confidence": 0.95, "reason": "L2"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(out, ensure_ascii=False)}}]})

    cfg = make_cfg(
        hint_pipeline__execution__base_url="https://execution.test/v1",
        hint_pipeline__execution__model="execution-model",
        hint_pipeline__grid__enabled=True,
        hint_pipeline__grid__l1_grid=8,
        hint_pipeline__grid__l2_grid=12,
        hint_pipeline__grid__l2_pad_ratio=0.25,
        hint_pipeline__grid__refine_point=True,
    )
    img = make_image(color=(250, 250, 250), size=(1000, 1000))
    client = ExecutionAPIClient(cfg, transport=httpx.MockTransport(handler))

    async def go():
        res_center = await client.execute({"action": "click", "target": "按钮"}, "data:image/png;base64,AAA",
                                          [], image_pil=img)
        l2_point["value"] = [480, 480]
        res_point = await client.execute({"action": "click", "target": "按钮"}, "data:image/png;base64,AAA",
                                         [], image_pil=img)
        await client.aclose()
        return res_center, res_point

    res_center, res_point = asyncio.run(go())
    assert len(seen) == 4  # L1 + L2 per execute, all with grid images
    assert all(s["image"] for s in seen) and all("矩阵" in s["system"] for s in seen)
    assert seen[0]["model"] == "execution-model" and "粗网格" in seen[0]["text"]
    assert "局部放大图" in seen[1]["text"] and "g1_23" in seen[1]["text"]
    # L1 g1_23 -> row 2, col 7 of 8x8; pad 25% gives crop px x[843.75..1000], y[218.75..406.25]
    # L2 g2_005 on 12x12 -> row 0, col 5 cell x=908.854..921.875, y=218.75..234.375
    assert res_center["ok"], res_center
    assert res_center["grid_used"] and res_center["grid_chain"] == "g1_23→g2_005"
    assert res_center["grid_refined"] is False
    assert res_center["point_norm"] == pytest.approx([915.4, 226.6], abs=0.2)
    assert res_center["bbox_norm"] == pytest.approx([908.9, 218.8, 13.0, 15.6], abs=0.2)
    # L2 cell + point_norm [480,480] in zoomed crop -> orig (918.75, 308.75), accepted inside/near cell g2_065
    assert res_point["ok"] and res_point["grid_chain"] == "g1_23→g2_065"
    assert res_point["grid_refined"] is True
    assert res_point["point_norm"] == pytest.approx([918.8, 308.8], abs=0.2)
    assert res_point["bbox_norm"] == pytest.approx([908.9, 296.9, 13.0, 15.6], abs=0.2)


class _BranchPredictor:
    """Deterministic predictor fake keyed by live / success-prefetch / failure-prefetch mode."""

    def __init__(self, live_replies, success_replies, failure_replies):
        self.live = list(live_replies)
        self.success = list(success_replies)
        self.failure = list(failure_replies)
        self.calls = []

    async def predict(self, **kw):
        self.calls.append(kw)
        if kw.get("speculative_failure"):
            q = self.failure
        elif kw.get("speculative"):
            q = self.success
        else:
            q = self.live
        return q.pop(0) if q else {"ok": False, "error": "no reply", "mode": "live"}

    async def aclose(self):
        pass


def test_direct_first_step_executes_plan_hint_without_live_predictor_wait(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((200, 200, 240, 240), fill=(0, 0, 0))
    img2 = img1.copy()
    ImageDraw.Draw(img2).rectangle((260, 260, 300, 300), fill=(0, 0, 0))
    n_after = {"n": 0}

    def fake_capture(cfg, phase):
        if phase == "initial":
            return _screen_obs(img0, phase=phase)
        n_after["n"] += 1
        return _screen_obs(img1 if n_after["n"] == 1 else img2, phase=phase)

    plan = Plan(goal="两步", steps=[
        PlanStep(1, "点击按钮一", action_hint="click"),
        PlanStep(2, "点击按钮二", action_hint="click"),
    ], done_rule={})
    hint2 = {"action": "click", "target": "按钮二", "confidence": 0.9}
    predictor = _FakePredictor([
        {"ok": True, "step_index": 1, "task_complete": False, "needs_replan": False, "prev_step_ok": True,
         "reason": "预取第二步", "hint": hint2},
        {"ok": True, "step_index": 2, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "假设完成", "hint": None},
        {"ok": True, "step_index": 2, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "真实确认完成", "hint": None},
    ])
    same = {"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
            "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}
    execution = _FakeExecution([dict(same), dict(same)])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__direct_first_step=True,
                   hint_pipeline__speculative_prefetch=True, hint_pipeline__speculative_prefetch_failure=False,
                   hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__recheck_delay_ms=0,
                   hint_pipeline__pixel_diff_threshold=0.004, logging__runs_dir=str(tmp_path))
    events = []
    runner = HintPipelineRunner(cfg, planner=_FakePlanner(plan=plan), executor=executor, safety=_FakeSafety(),
                                on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
                                predictor_client=predictor, execution_client=execution, capture_fn=fake_capture)
    result = runner.run("两步")
    assert result.status == "SUCCESS"
    assert runner.timings["direct_first_steps"] == 1
    # first hint came from plan step 1 (no live Predictor call before first action)
    assert execution.calls[0]["hint"]["target"] == "点击按钮一"
    assert predictor.calls[0].get("speculative") is True
    # only the final live completion call is non-speculative; second hint came from success prefetch
    assert len([c for c in predictor.calls if not c.get("speculative")]) == 1
    assert runner.timings["predictor_calls"] == 1
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "[direct] 按计划直接执行第一步" in notes


def test_failure_branch_prefetch_used_instead_of_live_predictor_wait(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((200, 200, 240, 240), fill=(0, 0, 0))
    n_cap = {"n": 0}

    def fake_capture(cfg, phase):
        n_cap["n"] += 1
        # initial + after failed hint1 -> unchanged img0; after successful hint2 -> changed img1
        return _screen_obs(img0 if n_cap["n"] <= 2 else img1, phase=phase)

    plan = Plan(goal="两步", steps=[PlanStep(1, "点击按钮一", action_hint="click")], done_rule={})
    hint1 = {"action": "click", "target": "按钮一", "confidence": 0.9}
    hint2 = {"action": "click", "target": "其他按钮", "confidence": 0.85}
    hint3 = {"action": "click", "target": "不会用到", "confidence": 0.5}
    predictor = _BranchPredictor(
        live_replies=[
            {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
             "reason": "点击", "hint": hint1},
            {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
             "reason": "完成", "hint": None},
        ],
        success_replies=[
            {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
             "reason": "成功分支假设完成", "hint": None},
            {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
             "reason": "成功分支完成", "hint": None},
        ],
        failure_replies=[
            {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": False,
             "reason": "换目标", "hint": hint2},
            {"ok": True, "step_index": 1, "task_complete": False, "needs_replan": False, "prev_step_ok": False,
             "reason": "失败分支备用", "hint": hint3},
        ],
    )
    same = {"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
            "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}
    execution = _FakeExecution([dict(same), dict(same)])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__direct_first_step=False,
                   hint_pipeline__speculative_prefetch=True, hint_pipeline__speculative_prefetch_failure=True,
                   hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__recheck_delay_ms=0,
                   hint_pipeline__pixel_diff_threshold=0.004, logging__runs_dir=str(tmp_path))
    events = []
    runner = HintPipelineRunner(cfg, planner=_FakePlanner(plan=plan), executor=executor, safety=_FakeSafety(),
                                on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
                                predictor_client=predictor, execution_client=execution, capture_fn=fake_capture)
    result = runner.run("两步")
    assert result.status == "SUCCESS"
    assert len(executor.clicks) == 2  # failed hint1 + prefetched failure-branch hint2
    assert execution.calls[1]["hint"]["target"] == "其他按钮"
    assert runner.timings["fail_prefetch_hits"] == 1
    assert runner.timings["predictor_calls"] == 2  # live hint1 + final completion; recovery used failure prefetch
    assert any(c.get("speculative_failure") for c in predictor.calls)
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "失败后使用超前预测 hint" in notes and "命中超前预测 hint（失败分支）" in notes


def test_hint_runner_draw_action_generates_strokes_and_verifies_canvas_pixels(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    # canvas_norm [100,200,900,900] maps to px x50..450, y100..450 in 500x500 image
    ImageDraw.Draw(img1).line([(100, 150), (250, 300), (400, 350)], fill=(0, 0, 0), width=6)
    planner = _FakePlanner(plan=Plan(goal="画小熊猫", steps=[
        PlanStep(1, "在备忘录画布上画一只简笔画小熊猫", action_hint="draw")], done_rule={}))
    hint = {"action": "draw", "target": "备忘录空白画布中央", "text": "一只简笔画小熊猫", "confidence": 0.9}
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "开始画", "hint": hint},
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "已画出笔迹", "hint": None},
    ])
    draw_plan = {"ok": True, "status": "action", "action": "draw", "canvas_norm": [100.0, 200.0, 900.0, 900.0],
                 "strokes": [{"closed": False, "smooth": True, "points": [[100, 100], [500, 500], [900, 800]]}],
                 "count": 1, "total_points": 3, "confidence": 0.85, "reason": "小熊猫轮廓"}
    execution = _FakeExecution([], draw_replies=[draw_plan])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__direct_first_step=False,
                   hint_pipeline__speculative_prefetch=False, hint_pipeline__max_attempts=1,
                   hint_pipeline__max_hints=5, hint_pipeline__settle_ms=0,
                   hint_pipeline__recheck_delay_ms=0, hint_pipeline__pixel_diff_threshold=0.004,
                   draw__pixel_diff_threshold=0.002, logging__runs_dir=str(tmp_path))
    events = []
    runner = HintPipelineRunner(cfg, planner=planner, executor=executor, safety=_FakeSafety(),
                                on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
                                predictor_client=predictor, execution_client=execution,
                                capture_fn=lambda cfg, phase: _screen_obs(img0 if phase == "initial" else img1, phase=phase))
    result = runner.run("画小熊猫")
    assert result.status == "SUCCESS"
    assert execution.calls == [] and len(execution.draw_calls) == 1  # draw uses plan_drawing, not point execute
    assert execution.draw_calls[0]["hint"]["action"] == "draw"
    assert len(executor.draw_calls) == 1 and executor.draw_calls[0]["canvas_norm"] == [100.0, 200.0, 900.0, 900.0]
    assert len(executor.draw_calls[0]["strokes"]) == 1
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "[执行 API]" in notes and "action=draw" in notes and "strokes=1" in notes
    # ROI is the canvas bbox (norm w/h), not a point
    assert "roi=[100.0, 200.0, 800.0, 700.0]" in notes


def test_no_action_input_answers_directly_without_gui_actions(tmp_path):
    img = make_image(color=(255, 255, 255), size=(500, 500))
    plan = Plan(goal="你好", steps=[], done_rule={}, direct_answer="你好！我是 MCUAAgent，有什么可以帮你？")
    predictor = _FakePredictor([])
    execution = _FakeExecution([])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5,
                   logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(cfg, planner=_FakePlanner(plan=plan), executor=executor, safety=_FakeSafety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=lambda cfg, phase: _screen_obs(img, phase=phase))
    result = runner.run("你好")
    assert result.status == "SUCCESS" and result.done_source == "direct_answer"
    assert "你好！我是 MCUAAgent" in result.reason
    assert predictor.calls == [] and execution.calls == [] and not getattr(executor, "clicks", [])
    assert runner.timings["hints"] == 0 and runner.timings["predictor_calls"] == 0


def test_planner_normalize_plan_accepts_direct_answer_response():
    from mcuaagent.decision.planner_llm import LLMPlanner
    planner = LLMPlanner(make_cfg())
    plan = planner.normalize_plan({"kind": "answer", "answer": "1+1=2"}, "1+1等于几？")
    assert plan.direct_answer == "1+1=2" and plan.steps == []
    plan2 = planner.normalize_plan({"answer": "直接回答"}, "随便聊聊")
    assert plan2.direct_answer == "直接回答" and plan2.steps == []
    assert "kind\":\"answer" in planner._system_plan() or "answer" in planner._system_plan()


def test_async_clients_predictor_and_execution_are_separate_requests_with_image_only():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = body["messages"][-1]["content"]
        text = content[0]["text"] if isinstance(content, list) else content
        has_image = isinstance(content, list) and any(p.get("type") == "image_url" for p in content)
        seen.append({"url": str(request.url), "model": body["model"], "text": text, "image": has_image,
                     "auth": request.headers.get("authorization")})
        if "Predictor" in body["messages"][0]["content"]:
            content_out = {"step_index": 1, "task_complete": False, "needs_replan": False, "prev_step_ok": True,
                           "reason": "下一步", "hint": {"action": "click", "target": "新建按钮", "confidence": 0.8}}
        else:
            content_out = {"status": "action", "action": "click", "point_norm": [200, 300],
                           "bbox_norm": [180, 280, 50, 40], "confidence": 0.9, "reason": "ok"}
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant",
                                                                  "content": json.dumps(content_out, ensure_ascii=False)}}]})

    cfg = make_cfg(
        hint_pipeline__enabled=True,
        hint_pipeline__predictor__base_url="https://predictor.test/v1",
        hint_pipeline__predictor__model="predictor-model",
        hint_pipeline__predictor__api_key="pk",
        hint_pipeline__execution__base_url="https://execution.test/v1",
        hint_pipeline__execution__model="execution-model",
        hint_pipeline__execution__api_key="ek",
    )
    transport = httpx.MockTransport(handler)

    async def go():
        pred_client = PredictorAPIClient(cfg, transport=transport)
        exe_client = ExecutionAPIClient(cfg, transport=transport)
        pr = await pred_client.predict(task="建表", plan_dict={"goal": "建表", "steps": [
            {"id": 1, "action_hint": "click", "instruction": "点击新建"},
            {"id": 2, "action_hint": "click", "instruction": "点击保存"}]}, cursor=0,
            executed=[{"step_id": 1, "hint": {"action": "click", "target": "新建"}, "verify": "CHANGED"}],
            image_data_url="data:image/png;base64,AAA", previous_failure=None)
        er = await exe_client.execute(pr["hint"], "data:image/png;base64,BBB",
                                      [{"attempt": 1, "status": "UNCHANGED", "action": "click"}])
        await pred_client.aclose(); await exe_client.aclose()
        return pr, er

    pr, er = asyncio.run(go())
    assert pr["ok"] and pr["hint"]["target"] == "新建按钮" and not pr["hint"].get("point_norm")
    assert er["ok"] and er["point_norm"] == [200.0, 300.0] and er["bbox_norm"] == [180.0, 280.0, 50.0, 40.0]
    assert len(seen) == 2 and seen[0]["url"].startswith("https://predictor.test/v1") and seen[0]["model"] == "predictor-model"
    assert seen[1]["url"].startswith("https://execution.test/v1") and seen[1]["model"] == "execution-model"
    assert seen[0]["auth"] == "Bearer pk" and seen[1]["auth"] == "Bearer ek"
    assert seen[0]["image"] and seen[1]["image"]
    # Predictor sees goal+plan+executed; 执行 API sees only hint + screenshot + brief attempts (no plan/goal)
    assert "已执行" in seen[0]["text"] and "点击保存" in seen[0]["text"] and "建表" in seen[0]["text"]
    assert "新建按钮" in seen[1]["text"] and "点击保存" not in seen[1]["text"] and "建表" not in seen[1]["text"]


class _FakePlanner:
    def __init__(self, plan=None, replan_plan=None):
        self.plan_obj = plan or Plan(goal="测试任务", steps=[PlanStep(1, "点击新建按钮", action_hint="click")], done_rule={})
        self.replan_plan = replan_plan
        self.replan_calls = []

    def plan(self, task, obs_summary):
        return self.plan_obj

    def replan(self, plan, task, obs_summary, history, failure_reason=""):
        self.replan_calls.append({"failure_reason": failure_reason, "history": history})
        return self.replan_plan

    def write_text(self, intent, task, context_summary=""):
        return intent


class _FakeExecutor:
    def __init__(self):
        self.clicks = []

    def click_candidate(self, candidate, obs, step=None, plan=None, action_type="click"):
        self.clicks.append({"id": candidate.id, "action_type": action_type, "point": candidate.point_norm,
                            "pid": candidate.pid, "step_hint": step.action_hint if step else None})
        return ActionResult(type=action_type, result="ok", method="cgEvent", latency_ms=1)

    def type_text(self, text, step=None, plan=None, obs=None):
        return ActionResult(type="type_text", text=text, result="ok", method="clipboard", latency_ms=1)

    def press_key(self, combo, step=None, plan=None, obs=None):
        return ActionResult(type="press_key", text=combo, result="ok", method="cgEvent", latency_ms=1)

    def open_app(self, target, step=None, plan=None, obs=None):
        return ActionResult(type="open_app", text=target, result="ok", method="open", latency_ms=1)

    def scroll(self, dy, obs, dx=0, **kw):
        return ActionResult(type="scroll", result="ok", method="cgEvent", text=f"dy={dy}", latency_ms=1)

    def draw_strokes(self, strokes, obs, canvas_norm=None, *, step=None, plan=None, duration_s=None, speed=None, **kw):
        self.draw_calls = getattr(self, "draw_calls", []) + [{"strokes": strokes, "canvas_norm": canvas_norm}]
        return ActionResult(type="draw", result="ok", method="cgEvent",
                            text=f"strokes={len(strokes or [])},canvas_norm={canvas_norm}", latency_ms=1)


class _FakeSafety:
    pass


class _FakePredictor:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def predict(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0) if self.replies else {"ok": False, "error": "no reply"}
        if isinstance(r, Exception):
            raise r
        return r

    async def aclose(self):
        pass


class _FakeExecution:
    def __init__(self, replies, draw_replies=None):
        self.replies = list(replies)
        self.draw_replies = list(draw_replies or [])
        self.calls = []
        self.image_pils = []
        self.draw_calls = []

    async def execute(self, hint, image_data_url, previous_attempts=None, *, image_pil=None):
        self.calls.append({"hint": hint, "image": image_data_url, "previous_attempts": previous_attempts})
        self.image_pils.append(image_pil)
        r = self.replies.pop(0) if self.replies else {"ok": False, "status": "failed", "reason": "no reply"}
        return r

    async def plan_drawing(self, hint, image_data_url, previous_attempts=None):
        self.draw_calls.append({"hint": hint, "image": image_data_url, "previous_attempts": previous_attempts})
        return self.draw_replies.pop(0) if self.draw_replies else {"ok": False, "status": "failed", "reason": "no draw reply"}

    async def aclose(self):
        pass


def _screen_obs(img, *, title="测试窗口", phase="before"):
    win = make_window(window_id=1, pid=100, title=title, owner="WPS Office", bounds=(0, 0, 1000, 1000))
    return make_obs(phase=phase, title=title, app="WPS Office", bundle="com.kingsoft.wpsoffice.mac", pid=100,
                    window_id=1, bounds=(0, 0, 1000, 1000), screenshot=img, mode="screen",
                    screen_bounds=Rect(0, 0, 1000, 1000), windows=[win])


def test_hint_runner_predictor_hint_execution_api_pixel_diff_success(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    d = ImageDraw.Draw(img1)
    d.rectangle((200, 150, 260, 210), fill=(0, 0, 0))  # change inside ROI around point [420,420] norm -> px 210,210
    captures = []

    def fake_capture(cfg, phase):
        captures.append(phase)
        return _screen_obs(img1 if len(captures) > 1 else img0, phase=phase)

    planner = _FakePlanner()
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "点新建", "hint": {"action": "click", "target": "新建按钮", "context": "顶部", "confidence": 0.9}},
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "屏幕出现新建表格，任务完成", "hint": None},
    ])
    execution = _FakeExecution([
        {"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
         "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.93, "reason": "定位到按钮"},
    ])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__max_attempts=2, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__recheck_delay_ms=0,
                   hint_pipeline__pixel_diff_threshold=0.004, hint_pipeline__roi_margin_norm=15,
                   logging__runs_dir=str(tmp_path))
    events = []
    runner = HintPipelineRunner(
        cfg, planner=planner, executor=executor, safety=_FakeSafety(), on_event=lambda k, d: events.append((k, d)),
        runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution, capture_fn=fake_capture,
    )
    result = runner.run("测试任务")
    assert result.status == "SUCCESS" and result.done_source == "predictor"
    assert len(predictor.calls) == 2 and len(execution.calls) == 1
    # Predictor inputs: goal + plan + executed + screenshot; no coordinates in hint it receives? executed after success has CHANGED
    assert predictor.calls[0]["task"] == "测试任务" and predictor.calls[0]["executed"] == []
    assert "data:image/png;base64," in predictor.calls[0]["image_data_url"]
    assert predictor.calls[1]["executed"][0]["verify"] == "CHANGED"
    # 执行 API sees only hint + one image (no task/plan fields in call)
    assert set(execution.calls[0].keys()) == {"hint", "image", "previous_attempts"}
    assert execution.calls[0]["hint"]["target"] == "新建按钮" and not execution.calls[0]["previous_attempts"]
    # pure coordinate click performed via CGEvent on the right target window pid
    assert executor.clicks == [{"id": "hint_1", "action_type": "click", "point": (420.0, 420.0), "pid": 100, "step_hint": "click"}]
    assert captures == ["initial", "after"]
    assert runner.timings["hints"] == 1 and runner.timings["changed"] == 1 and runner.timings["unchanged"] == 0
    assert runner.timings["execution_calls"] == 1 and runner.timings["attempts"] == 1
    # trace artifacts
    run_dir = tmp_path / result.trace_dir.split("/")[-1]
    assert (run_dir / "plan_v0.json").exists() and (run_dir / "step_001_hint.json").exists()
    assert (run_dir / "step_001_try1_execution.json").exists() and (run_dir / "step_001_try1_verify.json").exists()
    assert (run_dir / "timings.json").exists() and (run_dir / "final.json").exists()
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "[hint #1]" in notes and "[执行 API]" in notes and "single-step=CHANGED" in notes and "架构：Planner" in notes


def test_hint_runner_unchanged_retries_then_predictor_replan_failure(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    captures = []

    def fake_capture(cfg, phase):
        captures.append(phase)
        return _screen_obs(img0, phase=phase)  # screenshots identical -> UNCHANGED

    planner = _FakePlanner()
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False,
         "hint": {"action": "click", "target": "新建按钮", "confidence": 0.8}},
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": True,
         "reason": "点击后图片无变化", "hint": None},
    ])
    execution = _FakeExecution([
        {"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
         "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9},
    ])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__recheck_delay_ms=0,
                   hint_pipeline__pixel_diff_threshold=0.004, logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(
        cfg, planner=planner, executor=executor, safety=_FakeSafety(),
        runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution, capture_fn=fake_capture,
    )
    result = runner.run("测试任务")
    assert result.status == "FAILED" and result.attribution == "PLAN_WRONG" and "重规划失败" in result.detail
    assert len(predictor.calls) == 2 and len(execution.calls) == 1
    # second Predictor call sees the failed attempt with UNCHANGED verify and previous_failure
    assert predictor.calls[1]["executed"][0]["verify"] == "UNCHANGED"
    assert predictor.calls[1]["previous_failure"]["reason"].startswith("截图对比无变化")
    assert runner.timings["unchanged"] == 1 and runner.timings["changed"] == 0
    assert planner.replan_calls and "点击后图片无变化" in planner.replan_calls[0]["failure_reason"]


def test_popup_window_id_swap_alone_is_not_changed(tmp_path):
    img = make_image(color=(255, 255, 255), size=(500, 500))
    obs0 = _screen_obs(img)
    obs1 = make_obs(phase="after", title="测试窗口", app="WPS Office", bundle="com.kingsoft.wpsoffice.mac", pid=100,
                    window_id=2, bounds=(0, 0, 1000, 1000), screenshot=img, mode="screen",
                    screen_bounds=Rect(0, 0, 1000, 1000), windows=[])
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__pixel_diff_threshold=0.004,
                   hint_pipeline__roi_margin_norm=15)
    runner = HintPipelineRunner(cfg, planner=_FakePlanner(), executor=_FakeExecutor(), safety=_FakeSafety(),
                                runs_dir=str(tmp_path))
    v = runner._verify_change(obs0, obs1, point_norm=(420.0, 420.0), roi_norm=(360.0, 360.0, 120.0, 120.0),
                              action_type="click")
    assert v["status"] == "UNCHANGED" and v["ratio"] == 0.0
    # changing the page/content inside the ROI still counts as CHANGED
    img2 = img.copy()
    ImageDraw.Draw(img2).rectangle((200, 200, 240, 240), fill=(0, 0, 0))
    obs2 = make_obs(phase="after", title="测试窗口", app="WPS Office", bundle="com.kingsoft.wpsoffice.mac", pid=100,
                    window_id=2, bounds=(0, 0, 1000, 1000), screenshot=img2, mode="screen",
                    screen_bounds=Rect(0, 0, 1000, 1000), windows=[])
    v2 = runner._verify_change(obs0, obs2, point_norm=(420.0, 420.0), roi_norm=(360.0, 360.0, 120.0, 120.0),
                               action_type="click")
    assert v2["status"] == "CHANGED" and v2["ratio"] > 0.004


def test_failed_attempt_passes_fresh_screenshot_to_next_predictor(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).point((10, 10), fill=(0, 0, 0))  # negligible diff outside ROI -> UNCHANGED
    calls = {"n": 0}

    def fake_capture(cfg, phase):
        calls["n"] += 1
        return _screen_obs(img0 if calls["n"] == 1 else img1, phase=phase)

    planner = _FakePlanner()
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "点击", "hint": {"action": "click", "target": "按钮", "confidence": 0.8}},
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": False,
         "reason": "完成", "hint": None},
    ])
    execution = _FakeExecution([{"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
                                 "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}])
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__recheck_delay_ms=0,
                   hint_pipeline__pixel_diff_threshold=0.004, logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(cfg, planner=planner, executor=_FakeExecutor(), safety=_FakeSafety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=fake_capture)
    result = runner.run("测试")
    assert result.status == "SUCCESS"
    # 2nd Predictor call must carry the post-attempt screenshot, not the stale initial one
    assert predictor.calls[1]["image_data_url"] != predictor.calls[0]["image_data_url"]
    assert calls["n"] == 2  # initial + after failed attempt (recheck disabled)


def test_navigation_polls_until_slow_page_finishes_loading(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((190, 190, 260, 260), fill=(0, 0, 0))
    phases = []

    def fake_capture(cfg, phase):
        phases.append(phase)
        # initial -> blank; after return -> still loading (same as before); next recheck -> page loaded
        return _screen_obs(img0 if len(phases) <= 2 else img1, phase=phase)

    planner = _FakePlanner(plan=Plan(goal="打开 example.org", steps=[
        PlanStep(1, "在地址栏输入 example.org 并回车", action_hint="type_and_enter", need_text=True, text_intent="example.org")],
        done_rule={}))
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "输入网址", "hint": {"action": "type_and_enter", "target": "地址栏", "text": "example.org",
                                      "confidence": 0.9}},
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "页面已加载", "hint": None},
    ])
    execution = _FakeExecution([{"ok": True, "status": "action", "action": "type_and_enter", "point_norm": [420.0, 420.0],
                                 "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}])
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__navigation_settle_ms=0,
                   hint_pipeline__navigation_recheck_delay_ms=1, hint_pipeline__navigation_rechecks=3,
                   hint_pipeline__recheck_delay_ms=0, hint_pipeline__pixel_diff_threshold=0.004,
                   logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(cfg, planner=planner, executor=_FakeExecutor(), safety=_FakeSafety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=fake_capture)
    result = runner.run("打开 example.org")
    assert result.status == "SUCCESS"
    assert phases == ["initial", "after", "after_recheck"]  # polled until page change
    assert runner.timings["changed"] == 1 and runner.timings["unchanged"] == 0


class _FakeRuleEngine:
    def __init__(self, replies):
        self.replies = list(replies)

    def rule_done(self, plan, obs):
        return self.replies.pop(0)


def test_predictor_task_complete_is_rejected_when_done_rule_not_met(tmp_path):
    img = make_image(color=(255, 255, 255), size=(500, 500))
    planner = _FakePlanner(plan=Plan(goal="打开 example.org", steps=[PlanStep(1, "打开网站", action_hint="open_app")],
                                     done_rule={"type": "all", "checks": [{"type": "text_visible", "value": "example.org"}]}))
    predictor = _FakePredictor([
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "误判完成", "hint": None},
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "确认完成", "hint": None},
    ])
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__max_hints=5, logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(cfg, planner=planner, executor=_FakeExecutor(), safety=_FakeSafety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=_FakeExecution([]),
                                capture_fn=lambda cfg, phase: _screen_obs(img, phase=phase),
                                rule_engine=_FakeRuleEngine([False, True]))
    result = runner.run("打开 example.org")
    assert result.status == "SUCCESS" and result.done_source == "predictor"
    assert len(predictor.calls) == 2
    assert "done_rule" in predictor.calls[1]["previous_failure"]["reason"]
    assert runner.timings.get("completion_rejects") == 1


def test_execution_api_repeating_same_point_after_no_change_is_skipped(tmp_path):
    img = make_image(color=(255, 255, 255), size=(500, 500))
    planner = _FakePlanner()
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "点击", "hint": {"action": "click", "target": "按钮", "confidence": 0.8}},
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": True,
         "reason": "仍未变化", "hint": None},
    ])
    same = {"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
            "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}
    execution = _FakeExecution([same, dict(same)])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__max_attempts=2, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__recheck_delay_ms=0,
                   hint_pipeline__pixel_diff_threshold=0.004, logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(cfg, planner=planner, executor=executor, safety=_FakeSafety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=lambda cfg, phase: _screen_obs(img, phase=phase))
    result = runner.run("测试")
    assert result.status == "FAILED" and result.attribution == "PLAN_WRONG"
    assert len(execution.calls) == 2  # attempts still ask execution API with previous_attempts
    assert len(executor.clicks) == 1  # duplicate identical click was skipped
    assert runner.timings["attempts"] == 2 and runner.timings["unchanged"] == 2


def test_speculative_prefetch_runs_next_predictor_in_parallel_and_hides_wait(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((200, 200, 240, 240), fill=(0, 0, 0))
    img2 = img1.copy()
    ImageDraw.Draw(img2).rectangle((260, 260, 300, 300), fill=(0, 0, 0))
    after_count = {"n": 0}

    def fake_capture(cfg, phase):
        if phase == "initial":
            return _screen_obs(img0, phase=phase)
        after_count["n"] += 1
        return _screen_obs(img1 if after_count["n"] == 1 else img2, phase=phase)

    plan = Plan(goal="两步任务", steps=[
        PlanStep(1, "点击第一步", action_hint="click"),
        PlanStep(2, "点击第二步", action_hint="click"),
    ], done_rule={})
    planner = _FakePlanner(plan=plan)
    hint1 = {"action": "click", "target": "第一步按钮", "confidence": 0.9}
    hint2 = {"action": "click", "target": "第二步按钮", "confidence": 0.9}
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "第一步", "hint": hint1},
        # prefetch launched at hint1 -> next Predictor hint (usable, parallel)
        {"ok": True, "step_index": 1, "task_complete": False, "needs_replan": False, "prev_step_ok": True,
         "reason": "预取第二步", "hint": hint2},
        # prefetch launched at hint2 -> returns task_complete: not trusted, must be live-confirmed
        {"ok": True, "step_index": 2, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "假设完成", "hint": None},
        # live completion check with real screenshot
        {"ok": True, "step_index": 2, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "真实截图确认完成", "hint": None},
    ])
    same = {"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
            "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}
    execution = _FakeExecution([dict(same), dict(same)])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__speculative_prefetch=True,
                   hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__recheck_delay_ms=0,
                   hint_pipeline__pixel_diff_threshold=0.004, logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(cfg, planner=planner, executor=executor, safety=_FakeSafety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=fake_capture)
    result = runner.run("两步任务")
    assert result.status == "SUCCESS"
    calls = predictor.calls
    assert len(calls) == 4
    assert calls[1].get("speculative") is True and calls[1]["cursor"] == 0
    # synthetic record in prefetch assumes current hint succeeded
    assert calls[1]["executed"][-1]["hint"]["target"] == "第一步按钮"
    assert calls[1]["executed"][-1]["verify"] == "CHANGED"
    assert calls[2].get("speculative") is True
    # live calls are not speculative; final completion check saw real screenshot state (2 executed hints)
    assert not calls[0].get("speculative") and not calls[3].get("speculative")
    assert len(calls[3]["executed"]) == 2
    assert len(executor.clicks) == 2 and len(execution.calls) == 2
    assert runner.timings["prefetch_calls"] == 2 and runner.timings["prefetch_hits"] == 1
    assert runner.timings["predictor_calls"] == 2  # hint1 live + final live completion (hint2 came from prefetch)
    assert runner.timings["prefetch_hidden_ms"] >= 0


def test_speculative_prefetch_duplicating_just_succeeded_hint_is_discarded(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((200, 200, 240, 240), fill=(0, 0, 0))
    plan = Plan(goal="点击", steps=[PlanStep(1, "点击按钮", action_hint="click")], done_rule={})
    hint = {"action": "click", "target": "按钮", "confidence": 0.9}
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "点击", "hint": hint},
        # stale-screen prefetch repeats the exact same action -> must be discarded, not replayed blind
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": True,
         "reason": "重复", "hint": dict(hint)},
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "真实截图确认完成", "hint": None},
    ])
    execution = _FakeExecution([{"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
                                 "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__speculative_prefetch=True,
                   hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__recheck_delay_ms=0,
                   hint_pipeline__pixel_diff_threshold=0.004, logging__runs_dir=str(tmp_path))
    events = []
    runner = HintPipelineRunner(cfg, planner=_FakePlanner(plan=plan), executor=executor, safety=_FakeSafety(),
                                on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
                                predictor_client=predictor, execution_client=execution,
                                capture_fn=lambda cfg, phase: _screen_obs(img0 if phase == "initial" else img1, phase=phase))
    result = runner.run("点击")
    assert result.status == "SUCCESS"
    assert len(executor.clicks) == 1 and len(execution.calls) == 1  # duplicate hint was not re-executed
    assert runner.timings["prefetch_hits"] == 0 and runner.timings["prefetch_misses"] == 1
    assert runner.timings["predictor_calls"] == 2  # live hint + live completion after duplicate discard
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "重复了刚成功的动作" in notes


def test_speculative_completion_can_skip_final_predictor_wait_when_done_rule_passes(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((200, 200, 240, 240), fill=(0, 0, 0))
    plan = Plan(goal="点击按钮", steps=[PlanStep(1, "点击按钮", action_hint="click")],
                done_rule={"type": "all", "checks": [{"type": "text_visible", "value": "完成"}]})
    planner = _FakePlanner(plan=plan)
    hint = {"action": "click", "target": "按钮", "confidence": 0.9}
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "点击", "hint": hint},
        # prefetch assumes success and predicts completion (not trusted directly; guards with done_rule)
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "假设完成", "hint": None},
    ])
    execution = _FakeExecution([{"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
                                 "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}])
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__speculative_prefetch=True,
                   hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5,
                   hint_pipeline__settle_ms=0, hint_pipeline__recheck_delay_ms=0,
                   hint_pipeline__pixel_diff_threshold=0.004, logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(cfg, planner=planner, executor=_FakeExecutor(), safety=_FakeSafety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=lambda cfg, phase: _screen_obs(img0 if phase == "initial" else img1, phase=phase),
                                rule_engine=_FakeRuleEngine([True]))
    result = runner.run("点击按钮")
    assert result.status == "SUCCESS" and result.done_source == "done_rule_fast"
    assert len(predictor.calls) == 2  # hint live + prefetch; no extra live completion call
    assert runner.timings.get("fast_completion") == 1


class _SlowPrefetchPredictor:
    def __init__(self, live_replies):
        self.live_replies = list(live_replies)
        self.calls = []
        self.cancelled = 0

    async def predict(self, **kw):
        self.calls.append(kw)
        if kw.get("speculative"):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
            return {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False,
                    "prev_step_ok": True, "reason": "slow", "hint": {"action": "wait", "wait_ms": 500}}
        return self.live_replies.pop(0) if self.live_replies else {"ok": False, "error": "no reply"}

    async def aclose(self):
        pass


def test_slow_prefetch_is_cancelled_after_bounded_wait_not_blocking_task(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((200, 200, 240, 240), fill=(0, 0, 0))
    plan = Plan(goal="点击", steps=[PlanStep(1, "点击按钮", action_hint="click")], done_rule={})
    predictor = _SlowPrefetchPredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "点击", "hint": {"action": "click", "target": "按钮", "confidence": 0.9}},
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "完成", "hint": None},
    ])
    execution = _FakeExecution([{"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
                                 "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}])
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__speculative_prefetch=True,
                   hint_pipeline__prefetch_wait_ms=50, hint_pipeline__max_attempts=1,
                   hint_pipeline__max_hints=5, hint_pipeline__settle_ms=0,
                   hint_pipeline__recheck_delay_ms=0, hint_pipeline__pixel_diff_threshold=0.004,
                   logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(cfg, planner=_FakePlanner(plan=plan), executor=_FakeExecutor(), safety=_FakeSafety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=lambda cfg, phase: _screen_obs(img0 if phase == "initial" else img1, phase=phase))
    t0 = time.perf_counter()
    result = runner.run("点击")
    elapsed = time.perf_counter() - t0
    assert result.status == "SUCCESS"
    assert elapsed < 1.5  # did not wait the 10s slow prefetch
    assert predictor.cancelled == 1
    assert runner.timings["prefetch_hits"] == 0 and runner.timings["prefetch_misses"] == 1
    assert runner.timings["predictor_calls"] == 2  # live hint + live completion after prefetch cancelled


def test_initial_observation_waits_for_transition_animation_to_settle(tmp_path):
    img_a = make_image(color=(255, 255, 255), size=(500, 500))
    img_b = make_image(color=(30, 30, 30), size=(500, 500))
    phases = []

    def fake_capture(cfg, phase):
        phases.append(phase)
        img = img_a if len(phases) == 1 else img_b  # first frame mid-animation, then settled
        return _screen_obs(img, phase=phase)

    planner = _FakePlanner(plan=Plan(goal="已完成", steps=[PlanStep(1, "等待完成", action_hint="click")], done_rule={}))
    predictor = _FakePredictor([{"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False,
                                 "prev_step_ok": True, "reason": "已完成", "hint": None}])
    cfg = make_cfg(hint_pipeline__enabled=True, obs__initial_stabilize_ms=400, obs__initial_stable_diff=0.002,
                   hint_pipeline__max_hints=3, logging__runs_dir=str(tmp_path))
    events = []
    runner = HintPipelineRunner(cfg, planner=planner, executor=_FakeExecutor(), safety=_FakeSafety(),
                                on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
                                predictor_client=predictor, execution_client=_FakeExecution([]), capture_fn=fake_capture)
    result = runner.run("测试")
    assert result.status == "SUCCESS"
    # initial + one unstable stable-check + one stable check
    assert phases[:3] == ["initial", "initial_stable", "initial_stable"]
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "初始画面稳定等待" in notes


def test_predictor_prompt_marks_speculative_mode():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = body["messages"][-1]["content"]
        text = content[0]["text"] if isinstance(content, list) else content
        seen.append(text)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "step_index": 1, "task_complete": False, "needs_replan": False, "prev_step_ok": True,
            "reason": "预测下一步", "hint": {"action": "click", "target": "保存"},
        }, ensure_ascii=False)}}]})

    cfg = make_cfg(hint_pipeline__predictor__base_url="https://p.test/v1", hint_pipeline__predictor__model="m")
    client = PredictorAPIClient(cfg, transport=httpx.MockTransport(handler))
    res = asyncio.run(client.predict(task="保存文件", plan_dict={"goal": "保存", "steps": [
        {"action_hint": "type_and_enter", "instruction": "输入内容"},
        {"action_hint": "click", "instruction": "点击保存"}]}, cursor=0,
        executed=[{"step_id": 1, "hint": {"action": "type_and_enter", "text": "abc"}, "verify": "CHANGED"}],
        image_data_url="data:image/png;base64,AAA", speculative=True))
    asyncio.run(client.aclose())
    assert res["ok"] and res["hint"]["target"] == "保存"
    assert "超前预测模式" in seen[0] and "不要因为截图还没显示上一步变化" in seen[0]


def test_draw_verify_samples_stroke_path_for_thin_strokes_and_ignores_unrelated_changes(tmp_path):
    from mcuaagent.runtime.hint_runner import _stroke_polylines_global
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    # canvas [100,100,900,900] on a 1000x1000 screen -> px [50,50,450,450]; stroke y=300 -> px 170
    canvas = [100.0, 100.0, 900.0, 900.0]
    strokes = [{"points": [[100, 300], [200, 300]], "closed": False, "smooth": False}]
    before = _screen_obs(img0, phase="before")
    path = _stroke_polylines_global(canvas, strokes, before.frame_bounds())
    runner = HintPipelineRunner(make_cfg(hint_pipeline__enabled=True, logging__runs_dir=str(tmp_path)),
                                planner=_FakePlanner(), executor=_FakeExecutor(), safety=_FakeSafety(),
                                runs_dir=str(tmp_path))
    # 1) a thin 1px stroke changes well below the old ROI threshold, but path sampling must detect it
    img1 = img0.copy()
    ImageDraw.Draw(img1).line([(90, 170), (130, 170)], fill=(0, 0, 0), width=1)
    v1 = runner._verify_change(before, _screen_obs(img1, phase="after"), point_norm=None,
                               roi_norm=[100, 100, 800, 800], action_type="draw", draw_path=path)
    assert v1["status"] == "CHANGED" and v1["reason"] == "draw_stroke_pixels_changed"
    assert v1["roi_ratio"] < 0.002 and v1["draw_path_fraction"] >= 0.9
    # 2) no ink on the path, only an unrelated UI/toolbar change elsewhere -> must NOT count as drawn
    img2 = img0.copy()
    ImageDraw.Draw(img2).rectangle((5, 5, 30, 30), fill=(0, 0, 0))
    v2 = runner._verify_change(before, _screen_obs(img2, phase="after"), point_norm=None,
                               roi_norm=[100, 100, 800, 800], action_type="draw", draw_path=path)
    assert v2["status"] == "UNCHANGED" and v2["draw_path_fraction"] == 0.0


def test_draw_uses_fresh_live_predictor_instead_of_stale_prefetch(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    # exact map of canvas [100,200,900,900] + stroke points -> px (90,135),(250,275),(410,380)
    ImageDraw.Draw(img1).line([(90, 135), (250, 275), (410, 380)], fill=(0, 0, 0), width=4)
    plan = Plan(goal="画线", steps=[PlanStep(1, "画一条线", action_hint="draw")], done_rule={})
    hint = {"action": "draw", "target": "空白画布", "text": "一条线", "confidence": 0.9}
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "开始画", "hint": hint},
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "已画出线", "hint": None},
    ])
    draw_plan = {"ok": True, "status": "action", "action": "draw", "canvas_norm": [100.0, 200.0, 900.0, 900.0],
                 "strokes": [{"closed": False, "smooth": False, "points": [[100, 100], [500, 500], [900, 800]]}],
                 "count": 1, "total_points": 3, "confidence": 0.9, "reason": "画线"}
    execution = _FakeExecution([], draw_replies=[draw_plan])
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__direct_first_step=False,
                   hint_pipeline__speculative_prefetch=True, hint_pipeline__speculative_prefetch_failure=True,
                   hint_pipeline__max_attempts=1, hint_pipeline__max_hints=5, hint_pipeline__settle_ms=0,
                   hint_pipeline__recheck_delay_ms=0, hint_pipeline__pixel_diff_threshold=0.004,
                   draw__pixel_diff_threshold=0.002, logging__runs_dir=str(tmp_path))
    events = []
    runner = HintPipelineRunner(cfg, planner=_FakePlanner(plan=plan), executor=_FakeExecutor(),
                                safety=_FakeSafety(), on_event=lambda k, d: events.append((k, d)),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=lambda cfg, phase: _screen_obs(img0 if phase == "initial" else img1,
                                                                         phase=phase))
    result = runner.run("画一条线")
    assert result.status == "SUCCESS"
    # no speculative calls for draw: both predictor calls are live (draw hint + fresh post-draw completion)
    assert len(predictor.calls) == 2 and all(not c.get("speculative") for c in predictor.calls)
    assert runner.timings.get("prefetch_calls", 0) == 0
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "跳过超前预测" in notes


def test_max_hints_still_runs_final_completion_check_on_latest_screenshot(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((200, 150, 260, 210), fill=(0, 0, 0))
    plan = Plan(goal="点击", steps=[PlanStep(1, "点击按钮", action_hint="click")], done_rule={})
    hint = {"action": "click", "target": "按钮", "confidence": 0.9}

    def build(final_complete: bool):
        predictor = _FakePredictor([
            {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
             "reason": "点击", "hint": hint},
            {"ok": True, "step_index": 1, "task_complete": final_complete, "needs_replan": False, "prev_step_ok": True,
             "reason": "最终完成检查", "hint": None},
        ])
        execution = _FakeExecution([{"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
                                     "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}])
        cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__direct_first_step=False,
                       hint_pipeline__speculative_prefetch=False, hint_pipeline__max_attempts=1,
                       hint_pipeline__max_hints=1, hint_pipeline__settle_ms=0,
                       hint_pipeline__recheck_delay_ms=0, hint_pipeline__pixel_diff_threshold=0.004,
                       logging__runs_dir=str(tmp_path))
        events = []
        runner = HintPipelineRunner(cfg, planner=_FakePlanner(plan=plan), executor=_FakeExecutor(),
                                    safety=_FakeSafety(), on_event=lambda k, d: events.append((k, d)),
                                    runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                    capture_fn=lambda cfg, phase: _screen_obs(
                                        img0 if phase == "initial" else img1, phase=phase))
        return runner.run("点击"), predictor, events

    result, predictor, events = build(True)
    assert result.status == "SUCCESS" and result.done_source == "predictor"
    assert len(predictor.calls) == 2  # live hint + final completion check after max_hints reached
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "最后一次完成检查" in notes

    result2, predictor2, events2 = build(False)
    assert result2.status == "FAILED" and result2.attribution == "TIMEOUT"
    assert len(predictor2.calls) == 2


def test_predictor_corrective_hint_after_plan_exhausted_executes_instead_of_replan_fail(tmp_path):
    img0 = make_image(color=(255, 255, 255), size=(500, 500))
    img1 = img0.copy()
    ImageDraw.Draw(img1).rectangle((180, 180, 210, 210), fill=(0, 0, 0))
    img2 = img1.copy()
    ImageDraw.Draw(img2).rectangle((220, 220, 255, 255), fill=(0, 0, 0))
    frames = [img0, img1, img2]

    def fake_capture(cfg, phase):
        idx = 0 if phase == "initial" else min(len(frames) - 1, 1 + sum(1 for _ in range(0)))
        # deterministic sequence: initial -> img0, first after -> img1, second after -> img2
        if phase == "initial":
            return _screen_obs(img0, phase=phase)
        n = fake_capture.n = getattr(fake_capture, "n", 0) + 1
        return _screen_obs(frames[min(n, 2)], phase=phase)

    plan = Plan(goal="点击", steps=[PlanStep(1, "点击按钮", action_hint="click")], done_rule={})
    planner = _FakePlanner(plan=plan)
    predictor = _FakePredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "点击", "hint": {"action": "click", "target": "按钮", "confidence": 0.9}},
        {"ok": True, "step_index": 1, "task_complete": False, "needs_replan": False, "prev_step_ok": True,
         "reason": "结果不对，需要补救", "hint": {"action": "click", "target": "补救按钮", "confidence": 0.8}},
        {"ok": True, "step_index": 1, "task_complete": True, "needs_replan": False, "prev_step_ok": True,
         "reason": "完成", "hint": None},
    ])
    click_reply = {"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
                   "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9}
    execution = _FakeExecution([dict(click_reply), dict(click_reply)])
    executor = _FakeExecutor()
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__direct_first_step=False,
                   hint_pipeline__speculative_prefetch=False, hint_pipeline__max_attempts=1,
                   hint_pipeline__max_hints=5, hint_pipeline__settle_ms=0,
                   hint_pipeline__recheck_delay_ms=0, hint_pipeline__pixel_diff_threshold=0.004,
                   logging__runs_dir=str(tmp_path))
    runner = HintPipelineRunner(cfg, planner=planner, executor=executor, safety=_FakeSafety(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=fake_capture)
    result = runner.run("点击")
    assert result.status == "SUCCESS"
    assert planner.replan_calls == []  # corrective hint executed without replanning
    assert len(executor.clicks) == 2
    assert execution.calls[1]["hint"]["target"] == "补救按钮"
