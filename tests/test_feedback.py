"""Tests for planner clarification questions and concise failure explanations (hermetic, no network)."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

from helpers import make_cfg, make_image, make_obs, make_window

from mcuaagent.decision.planner_llm import LLMPlanner
from mcuaagent.gui import controller as controller_mod
from mcuaagent.gui.controller import AgentController
from mcuaagent.models import ActionResult, Plan, PlanStep, Rect, TaskResult
from mcuaagent.runtime.failure_explain import explain_failure, format_clarification
from mcuaagent.runtime.hint_runner import HintPipelineRunner


def _screen_obs(img, *, phase="before", title="测试窗口", app="WPS Office",
                bundle="com.kingsoft.wpsoffice.mac", pid=100, window_id=1, bounds=(0, 0, 1000, 1000)):
    win = make_window(window_id=window_id, pid=pid, title=title, owner=app, bounds=bounds)
    return make_obs(phase=phase, title=title, app=app, bundle=bundle, pid=pid, window_id=window_id,
                    bounds=bounds, screenshot=img, mode="screen", screen_bounds=Rect(0, 0, 1000, 1000),
                    window=win, windows=[win], nodes=[])


def test_planner_normalize_plan_accepts_clarification_question_and_survives_roundtrip():
    planner = LLMPlanner(make_cfg())
    plan = planner.normalize_plan(
        {"kind": "question", "question": "你想整理哪里的文件？", "options": ["桌面", "下载文件夹"]},
        "帮我整理一下",
    )
    assert plan.clarification_question == "你想整理哪里的文件？"
    assert plan.clarification_options == ["桌面", "下载文件夹"]
    assert plan.steps == [] and plan.direct_answer == ""
    plan2 = planner.normalize_plan({"question": "要发给哪位联系人？"}, "把那个发给张三")
    assert plan2.clarification_question == "要发给哪位联系人？" and plan2.steps == []
    back = Plan.from_dict(plan.to_dict())
    assert back.clarification_question == plan.clarification_question
    assert back.clarification_options == plan.clarification_options
    assert 'kind":"question' in planner._system_plan() or "clarification" in planner._system_plan()


def test_format_clarification_appends_options_once():
    assert format_clarification("你想整理哪里？", ["桌面", "下载"]) == "你想整理哪里？（可选：桌面；下载）"
    assert format_clarification("你想整理哪里（可选：桌面）？", ["桌面", "下载"]) == "你想整理哪里（可选：桌面）？"
    assert format_clarification("", None) == "请补充更具体的任务信息（例如目标应用、操作对象或期望结果）。"


class _QPlanner:
    def __init__(self, plan):
        self.plan_obj = plan
        self.calls = []

    def plan(self, task, obs_summary):
        self.calls.append(task)
        return self.plan_obj

    def replan(self, *a, **k):
        return None

    def write_text(self, intent, task, context_summary=""):
        return intent


class _NoPredictor:
    def __init__(self):
        self.calls = []

    async def predict(self, **kw):
        self.calls.append(kw)
        raise AssertionError("clarification question must not call Predictor")

    async def aclose(self):
        pass


class _NoExecution:
    def __init__(self):
        self.calls = []

    async def execute(self, *a, **k):
        self.calls.append((a, k))
        raise AssertionError("clarification question must not call Execution API")

    async def plan_drawing(self, *a, **k):
        raise AssertionError("clarification question must not call plan_drawing")

    async def aclose(self):
        pass


class _NoExecutor:
    def click_candidate(self, *a, **k):
        raise AssertionError("clarification question must not execute actions")

    type_text = press_key = open_app = scroll = draw_strokes = click_candidate


def test_hint_runner_returns_needs_input_question_without_any_gui_action(tmp_path):
    img = make_image(color=(255, 255, 255), size=(500, 500))
    plan = Plan(goal="帮我整理一下", steps=[], done_rule={},
                clarification_question="你想整理哪里的文件？", clarification_options=["桌面", "下载"])
    predictor = _NoPredictor()
    execution = _NoExecution()
    executor = _NoExecutor()
    events = []
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__max_hints=5,
                   logging__runs_dir=str(tmp_path), reflection__enabled=False)
    runner = HintPipelineRunner(cfg, planner=_QPlanner(plan), executor=executor, safety=object(),
                                on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
                                predictor_client=predictor, execution_client=execution,
                                capture_fn=lambda cfg, phase: _screen_obs(img, phase=phase))
    result = runner.run("帮我整理一下")
    assert result.status == "NEEDS_INPUT" and result.done_source == "clarification_question"
    assert result.clarification_question == "你想整理哪里的文件？"
    assert result.clarification_options == ["桌面", "下载"]
    assert "你想整理哪里的文件？" in result.reason and "桌面" in result.reason
    assert predictor.calls == [] and execution.calls == [] and runner.timings["hints"] == 0
    notes = "\n".join(str(d.get("text", "")) for k, d in events if k == "note")
    assert "[question] 需要向用户补充信息" in notes
    final = json.loads((tmp_path / result.trace_dir.split("/")[-1] / "final.json").read_text())
    assert final["status"] == "NEEDS_INPUT" and final["clarification_question"] == "你想整理哪里的文件？"


def test_explain_failure_maps_common_failure_categories_to_concise_chinese():
    timeout = explain_failure(
        status="FAILED", detail="超过最大 hint 数", reason="hints_used 25 >= max_hints=25",
        attribution="TIMEOUT", steps_used=25,
        context={"last_hint": {"action": "draw", "target": "备忘录画布"},
                 "last_verify": {"status": "UNCHANGED", "reason": "draw_stroke_pixels_changed"}},
    )
    assert "25" in timeout and "没有完成" in timeout and "绘制" in timeout and "建议" in timeout
    assert "hints_used" not in timeout and len(timeout) <= 260

    safety = explain_failure(status="FAILED", detail="动作被安全策略拦截",
                             reason="danger_keyword: 删除全部", attribution="SAFETY_BLOCKED")
    assert "安全策略" in safety and "删除" in safety and "没有执行" in safety

    send_block = explain_failure(status="FAILED", detail="动作被安全策略拦截",
                                 reason="send_not_allowed: 联系人不在发送白名单", attribution="SAFETY_BLOCKED")
    assert "白名单" in send_block and "联系人" in send_block

    balance = explain_failure(status="FAILED", detail="Predictor 调用失败",
                              reason='HTTP 402: {"error":{"message":"Insufficient Balance"}}', attribution="ENV")
    assert "余额不足" in balance or "额度" in balance

    net = explain_failure(status="FAILED", detail="Predictor 调用失败",
                          reason="httpx.ConnectError: connection timeout", attribution="ENV")
    assert "超时" in net or "无法连接" in net

    occlusion = explain_failure(status="FAILED", detail="执行失败", reason="no_window_at_point",
                                attribution="EXEC_FAIL", steps_used=2,
                                context={"last_hint": {"action": "click", "target": "保存按钮"}})
    assert "没有可用窗口" in occlusion or "遮挡" in occlusion

    verify = explain_failure(status="FAILED", detail="子目标失败：点击保存", reason="规则校验未通过",
                             attribution="VERIFY_WRONG", steps_used=3,
                             context={"last_hint": {"action": "click", "target": "保存"},
                                      "last_verify": {"status": "UNCHANGED"}})
    assert "没有明显变化" in verify and "保存" in verify

    aborted = explain_failure(status="ABORTED", detail="用户停止", reason="stopped by user", attribution="ABORTED")
    assert "停止" in aborted
    assert explain_failure(status="SUCCESS", reason="done") == ""
    assert explain_failure(status="NEEDS_INPUT", reason="q") == ""


class _FailPlanner:
    def plan(self, task, obs_summary):
        return Plan(goal="点击按钮", steps=[PlanStep(1, "点击按钮", action_hint="click")], done_rule={})

    def replan(self, *a, **k):
        return None

    def write_text(self, intent, task, context_summary=""):
        return intent


class _SeqPredictor:
    def __init__(self, replies):
        self.replies = list(replies)

    async def predict(self, **kw):
        return self.replies.pop(0)

    async def aclose(self):
        pass


class _SeqExecution:
    def __init__(self, replies):
        self.replies = list(replies)

    async def execute(self, *a, **k):
        return self.replies.pop(0)

    async def aclose(self):
        pass


class _ClickExecutor:
    def click_candidate(self, candidate, obs, step=None, plan=None, action_type="click"):
        return ActionResult(type=action_type, result="ok", method="cgEvent", latency_ms=1)


def test_hint_runner_failed_result_gets_user_facing_explanation_and_trace(tmp_path):
    img = make_image(color=(255, 255, 255), size=(500, 500))
    hint = {"action": "click", "target": "按钮", "confidence": 0.9}
    predictor = _SeqPredictor([
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": None,
         "reason": "点击", "hint": hint},
        {"ok": True, "step_index": 0, "task_complete": False, "needs_replan": False, "prev_step_ok": False,
         "reason": "仍未完成", "hint": None},
    ])
    execution = _SeqExecution([
        {"ok": True, "status": "action", "action": "click", "point_norm": [420.0, 420.0],
         "bbox_norm": [360.0, 360.0, 120.0, 120.0], "confidence": 0.9},
    ])
    cfg = make_cfg(hint_pipeline__enabled=True, hint_pipeline__direct_first_step=False,
                   hint_pipeline__speculative_prefetch=False, hint_pipeline__max_attempts=1,
                   hint_pipeline__max_hints=1, hint_pipeline__settle_ms=0,
                   hint_pipeline__recheck_delay_ms=0, hint_pipeline__pixel_diff_threshold=0.004,
                   logging__runs_dir=str(tmp_path), reflection__enabled=False)
    runner = HintPipelineRunner(cfg, planner=_FailPlanner(), executor=_ClickExecutor(), safety=object(),
                                runs_dir=str(tmp_path), predictor_client=predictor, execution_client=execution,
                                capture_fn=lambda cfg, phase: _screen_obs(img, phase=phase))
    result = runner.run("点击按钮")
    assert result.status == "FAILED" and result.attribution == "TIMEOUT"
    assert result.failure_explanation
    assert "没有完成" in result.failure_explanation and "建议" in result.failure_explanation
    assert len(result.failure_explanation) <= 260
    final = json.loads((tmp_path / result.trace_dir.split("/")[-1] / "final.json").read_text())
    assert final["failure_explanation"] == result.failure_explanation


def test_controller_keeps_clarification_context_and_merges_followup_answer(tmp_path, monkeypatch):
    states = []
    logs = []

    class _FakeOrch:
        def __init__(self, responses):
            self.responses = list(responses)
            self.tasks = []

        def run(self, task):
            self.tasks.append(task)
            return self.responses.pop(0)

    orch = _FakeOrch([
        TaskResult(task="帮我整理一下", status="NEEDS_INPUT", detail="需要用户补充信息",
                   reason="你想整理哪里的文件？（可选：桌面；下载）", done_source="clarification_question",
                   clarification_question="你想整理哪里的文件？", clarification_options=["桌面", "下载"]),
        TaskResult(task="merged", status="SUCCESS", reason="已完成整理", done_source="predictor"),
    ])
    monkeypatch.setattr(controller_mod, "build_agent", lambda *a, **k: SimpleNamespace(orchestrator=orch))
    monkeypatch.setattr(AgentController, "refresh_status", lambda self: None)
    monkeypatch.setattr(AgentController, "_load_cfg", lambda self: make_cfg())
    ctrl = AgentController(on_log=logs.append, on_state=lambda s, i: states.append((s, dict(i))),
                           on_preview=lambda *a: None, on_badge=lambda *a: None)
    assert ctrl.run_task("帮我整理一下")
    for _ in range(200):
        if not ctrl.busy:
            break
        time.sleep(0.01)
    assert states[-1][0] == "NEEDS_INPUT"
    pending = ctrl.pending_clarification()
    assert pending and pending["base_task"] == "帮我整理一下" and pending["question"] == "你想整理哪里的文件？"
    assert states[-1][1]["result"]["clarification_question"] == "你想整理哪里的文件？"

    assert ctrl.run_task("桌面上的文件")
    for _ in range(200):
        if not ctrl.busy:
            break
        time.sleep(0.01)
    assert states[-1][0] == "SUCCESS"
    assert ctrl.pending_clarification() is None
    # second run got original task + clarification answer merged for the Planner
    merged = orch.tasks[1]
    assert "帮我整理一下" in merged and "桌面上的文件" in merged and "用户补充说明" in merged
    assert any("clarify" in line and "桌面上的文件" in line for line in logs)
    # running info during the follow-up still shows the original task for HUD status
    running_infos = [info for state, info in states if state == "running"]
    assert running_infos[-1].get("task") == "帮我整理一下"


def test_gui_bubble_prefers_failure_explanation_and_shows_question():
    from mcuaagent.gui.app import MCUAAgentAppDelegate
    msg = MCUAAgentAppDelegate._result_bubble_message(
        "FAILED", {}, "● 失败",
        {"reason": "hints_used 25 >= max_hints=25", "failure_explanation": "任务在 25 步内没有完成：建议拆分任务后重试。"})
    assert msg == "任务在 25 步内没有完成：建议拆分任务后重试。"
    q = MCUAAgentAppDelegate._result_bubble_message(
        "NEEDS_INPUT", {"question": "你想整理哪里的文件？", "options": ["桌面", "下载"]}, "● 需要补充信息",
        {"reason": "你想整理哪里的文件？", "clarification_question": "你想整理哪里的文件？",
         "clarification_options": ["桌面", "下载"]})
    assert "你想整理哪里的文件？" in q and "桌面" in q and "下载" in q
