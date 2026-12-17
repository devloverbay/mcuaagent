"""Tests for the async Hint Pipeline: Predictor hint (no coords) -> Executor async loop -> 执行 API (pure coords)."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from PIL import ImageDraw

from helpers import make_cfg, make_image, make_obs, make_window

from mcuaagent.decision.hint_clients import (
    ExecutionAPIClient, PredictorAPIClient, parse_execution_reply, parse_predictor_reply,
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
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def execute(self, hint, image_data_url, previous_attempts=None):
        self.calls.append({"hint": hint, "image": image_data_url, "previous_attempts": previous_attempts})
        r = self.replies.pop(0) if self.replies else {"ok": False, "status": "failed", "reason": "no reply"}
        return r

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
