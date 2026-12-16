"""Tests for DeepSeek JSON-strokes drawing (CGEvent mouse drag path + planner + rules + runner)."""
from __future__ import annotations

import json

import httpx
import pytest
from PIL import ImageDraw

from helpers import make_cfg, make_image, make_obs

from mcuaagent.decision.deepseek_client import DeepSeekDecisionClient
from mcuaagent.decision.planner_llm import LLMPlanner
from mcuaagent.exec.executor import ActionExecutor
from mcuaagent.mac import input as mac_input
from mcuaagent.models import ActionResult, Decision, Plan, PlanStep, RuleResult, VerificationResult
from mcuaagent.runtime.speculative_runner import SpeculativeRunner
from mcuaagent.safety.guard import SafetyGuard
from mcuaagent.verify.rules import RuleEngine


class _FakeQ:
    kCGMouseButtonLeft = 0
    kCGEventMouseMoved = 5
    kCGEventLeftMouseDown = 1
    kCGEventLeftMouseDragged = 6
    kCGEventLeftMouseUp = 2

    @staticmethod
    def CGEventCreateMouseEvent(None_, etype, pt, btn):
        return {"type": etype, "x": pt[0], "y": pt[1]}


def test_draw_polyline_posts_down_drag_up_and_smooths(monkeypatch):
    events, sleeps = [], []
    monkeypatch.setattr(mac_input, "Quartz", _FakeQ)
    monkeypatch.setattr(mac_input, "_post", lambda ev: events.append(ev))
    monkeypatch.setattr(mac_input, "mouse_move", lambda x, y, settle=0.02: events.append({"type": "move", "x": x, "y": y}))
    monkeypatch.setattr(mac_input.time, "sleep", lambda s: sleeps.append(s))
    info = mac_input.draw_polyline([(100, 100), (200, 120), (220, 220), (100, 100)], closed=False, smooth=True,
                                   duration_s=0.25, frequency=40)
    types = [e["type"] for e in events]
    assert types[0] == "move" and types[1] == _FakeQ.kCGEventLeftMouseDown and types[-1] == _FakeQ.kCGEventLeftMouseUp
    dragged = [e for e in events if e["type"] == _FakeQ.kCGEventLeftMouseDragged]
    assert len(dragged) >= 8 and info["events"] == len(dragged) + 2 and info["duration_s"] == 0.25
    assert abs(events[-1]["x"] - 100) < 1 and abs(events[-1]["y"] - 100) < 1  # ends at final control point
    assert info["distance"] > 240
    # speed controls duration when duration_s=0
    events.clear(); sleeps.clear()
    info2 = mac_input.draw_polyline([(0, 0), (100, 0)], smooth=False, duration_s=0, speed=200, frequency=50)
    assert info2["duration_s"] == pytest.approx(0.5, abs=0.01)


def test_executor_draw_strokes_maps_canvas_and_executes_all_strokes(monkeypatch):
    calls = []
    monkeypatch.setattr("mcuaagent.exec.executor.mac_input.draw_polyline",
                        lambda pts, **kw: (calls.append({"pts": list(pts), **kw}) or {"events": 7, "duration_s": 0.2, "distance": 50.0}))
    cfg = make_cfg(draw__duration_s=0.3, draw__speed=0, draw__frequency=40, draw__smooth=True, draw__stroke_pause_s=0)
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    obs = make_obs(title="路演", bounds=(0, 0, 1000, 1000))
    strokes = [
        {"points": [[0, 0], [500, 500], [1000, 1000]], "closed": False, "smooth": True},
        {"points": [[100, 100], [900, 100], [900, 900]], "closed": True, "smooth": True},
        {"points": [[1, 1]], "closed": False},  # ignored (too few points)
    ]
    res = ex.draw_strokes(strokes, obs, [100, 100, 900, 900])
    assert res.result == "ok" and res.type == "draw" and len(calls) == 2
    assert calls[0]["pts"][0] == (100.0, 100.0) and calls[0]["pts"][-1] == (900.0, 900.0)
    assert calls[0]["closed"] is False and calls[0]["duration_s"] == 0.3
    assert calls[1]["closed"] is True and calls[1]["pts"][0] == (180.0, 180.0)
    canvas_steps = [s for s in res.steps if s.get("method") == "draw_canvas"]
    assert canvas_steps and canvas_steps[0]["canvas_norm"] == [100.0, 100.0, 800.0, 800.0]
    assert "strokes=2" in res.text and "events=14" in res.text
    # no valid strokes -> failed, no blind mouse actions
    res2 = ex.draw_strokes([{"points": [[1, 1]]}], obs, [100, 100, 900, 900])
    assert res2.result == "failed" and "没有可绘制" in res2.error


def test_deepseek_plan_drawing_parses_json_strokes():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["max_tokens"] >= 3000
        content = {
            "canvas_norm": [150, 350, 950, 900],
            "strokes": [
                {"closed": True, "smooth": True, "points": [[500, 200], [650, 260], [700, 400], [500, 500], [300, 400], [350, 260]]},
                {"closed": False, "smooth": False, "points": [[400, 300], [600, 300]]},
                {"closed": False, "smooth": True, "points": [[500, 500]]},  # invalid, filtered
            ],
            "reason": "小熊猫简笔画",
        }
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)}}]})

    cfg = make_cfg(decision__api="deepseek", llm__base_url="https://api.deepseek.test/v1", llm__model="deepseek-flash",
                   speculation__stream=False, draw__max_tokens=3200)
    client = DeepSeekDecisionClient(cfg, transport=httpx.MockTransport(handler))
    res = client.plan_drawing("data:image/png;base64,AAA", "画一只简笔画小熊猫", {"app": "com.apple.Notes", "window": "路演"},
                              context={"task": "画小熊猫"})
    assert res["ok"] and res["canvas_norm"] == [150.0, 350.0, 950.0, 900.0]
    assert res["count"] == 2 and res["total_points"] == 8 and res["strokes"][0]["closed"] is True
    client.close()


def test_rule_draw_pixel_change_and_planner_draw_hint():
    cfg = make_cfg(draw__enabled=True, draw__pixel_diff_threshold=0.002)
    img0 = make_image(size=(400, 400))
    img1 = img0.copy()
    d = ImageDraw.Draw(img1)
    d.line([(120, 200), (280, 220), (260, 300)], fill=(0, 0, 0), width=8)
    before = make_obs(phase="before", title="路演", screenshot=img0)
    after = make_obs(phase="after", title="路演", screenshot=img1)
    action = ActionResult(type="draw", result="ok", steps=[{"method": "draw_canvas", "canvas_norm": [100, 100, 800, 800]}])
    step = PlanStep(1, "画一只简笔画小熊猫", action_hint="draw", draw_duration_s=0.5, draw_speed=300)
    rule = RuleEngine(cfg)
    rr = rule.verify_action(step, Plan(goal="画小熊猫", steps=[step]), before, after, action, None)
    assert rr.status == "PASS" and rr.rule == "draw_pixel_change"
    # no pixel change -> UNKNOWN (then noul decides / retry)
    rr2 = rule.verify_action(step, Plan(goal="画小熊猫", steps=[step]), before, before, action, None)
    assert rr2.status == "UNKNOWN"
    # planner serializes draw fields and prompt exposes draw when enabled
    planner = LLMPlanner(cfg)
    assert "draw（" in planner._system_plan()
    plan = planner.normalize_plan({"goal": "画小熊猫", "steps": [
        {"instruction": "在备忘录里画一只简笔画小熊猫", "action_hint": "draw", "draw_duration_s": 0.8, "draw_speed": 250}],
        "done_rule": {"type": "all", "checks": [{"type": "app", "value": "com.apple.Notes"}]}}, "画小熊猫")
    assert plan.steps[0].action_hint == "draw" and plan.steps[0].draw_duration_s == 0.8 and plan.steps[0].draw_speed == 250
    d0 = plan.steps[0].to_dict()
    assert d0["draw_speed"] == 250 and PlanStep.from_dict(d0).draw_duration_s == 0.8


class _DrawFakeClient:
    def __init__(self):
        self.draw_calls = []

    def plan_drawing(self, image_data_url, instruction, state, *, context=None):
        self.draw_calls.append(instruction)
        return {"ok": True, "canvas_norm": [100, 200, 900, 900], "count": 1, "total_points": 4, "latency_ms": 12,
                "strokes": [{"points": [[0, 0], [500, 100], [800, 800], [0, 0]], "closed": False, "smooth": True}]}

    def noul(self, *a, **k):
        return 0.95, 1, ""


class _DrawFakeExecutor:
    def __init__(self):
        self.draw_calls = []

    def draw_strokes(self, strokes, obs, canvas_norm, *, step=None, plan=None, duration_s=None, speed=None):
        self.draw_calls.append({"strokes": strokes, "canvas": canvas_norm, "step": step.instruction})
        return ActionResult(type="draw", method="cgEvent", result="ok", text="strokes=1,events=20",
                            steps=[{"method": "draw_canvas", "canvas_norm": [100, 200, 800, 700]},
                                   {"method": "draw_stroke", "points": 4, "events": 20}])


class _FakeObserver:
    def __init__(self, obs):
        self.obs = obs

    def observe(self, phase="before", **kw):
        return self.obs

    def observe_after(self, phase="after", **kw):
        return self.obs


class _FakePlanner:
    def __init__(self, plan):
        self._plan = plan

    def plan(self, task, obs_summary):
        return self._plan

    def replan(self, *a, **k):
        return None


class _FakeVerifier:
    def verify(self, **kw):
        return VerificationResult(rule=RuleResult(status="PASS", rule="draw_pixel_change"), passed=True, reason="drew pixels")


class _FakeRuleEngine:
    def rule_done(self, plan, obs, **kw):
        return False


def test_speculative_runner_draw_step_uses_deepseek_json_strokes(tmp_path):
    steps = [PlanStep(1, "画一只简笔画小熊猫", action_hint="draw")]
    plan = Plan(goal="画小熊猫", steps=steps, done_rule={"type": "all", "checks": [{"type": "app", "value": "com.apple.Notes"}]})
    obs = make_obs(phase="before", title="路演", app="备忘录", bundle="com.apple.Notes", screenshot=make_image(size=(400, 300)))
    cfg = make_cfg(draw__enabled=True, speculation__enabled=True, runtime__max_steps=4, verify__fast_strong_pass=False)
    client, executor = _DrawFakeClient(), _DrawFakeExecutor()
    events = []
    runner = SpeculativeRunner(cfg, observer=_FakeObserver(obs), planner=_FakePlanner(plan), executor=executor,
                               verifier=_FakeVerifier(), rule_engine=_FakeRuleEngine(), safety=object(),
                               builder=object(), client=client, on_event=lambda k, d: events.append((k, d)),
                               runs_dir=str(tmp_path))
    result = runner.run("画小熊猫")
    assert result.status == "SUCCESS"
    assert executor.draw_calls and executor.draw_calls[0]["canvas"] == [100, 200, 900, 900]
    assert client.draw_calls == ["画一只简笔画小熊猫"]
    assert any(k == "note" and "[draw]" in str(d.get("text", "")) for k, d in events)
