"""Tests for smooth scroll/swipe with configurable duration and speed."""
from __future__ import annotations

from helpers import make_cfg, make_obs

from mcuaagent.decision.planner_llm import LLMPlanner
from mcuaagent.exec.executor import ActionExecutor
from mcuaagent.mac import input as mac_input
from mcuaagent.safety.guard import SafetyGuard


def _events(monkeypatch):
    events = []

    def fake_post(ev):
        events.append(ev)

    monkeypatch.setattr(mac_input, "_post", fake_post)
    monkeypatch.setattr(mac_input, "Quartz", _FakeQuartz())
    monkeypatch.setattr(mac_input.time, "sleep", lambda s: sleeps.append(s))
    sleeps = []
    return events, sleeps


class _FakeQuartz:
    kCGScrollEventUnitPixel = 1
    kCGScrollEventUnitLine = 0

    @staticmethod
    def CGEventCreateScrollWheelEvent(None_, unit, wheels, dy, dx):
        return {"unit": unit, "dy": dy, "dx": dx}


def test_mac_input_scroll_smooth_interpolation_and_speed(monkeypatch):
    events, sleeps = _events(monkeypatch)
    n = mac_input.scroll(-10, 0, unit="line", duration_s=0.35, speed=0, frequency=10)
    assert n == len(events) and n > 1
    assert sum(e["dy"] for e in events) == -10
    assert all(e["unit"] == _FakeQuartz.kCGScrollEventUnitLine for e in events)
    assert len(sleeps) == n - 1  # no trailing sleep after the final event

    # speed > 0: total distance = speed * duration (direction from dy/dx sign)
    events.clear()
    sleeps.clear()
    mac_input.scroll(-1, 0, unit="pixel", duration_s=0.5, speed=20, frequency=10)
    assert sum(e["dy"] for e in events) == -10
    assert all(e["unit"] == _FakeQuartz.kCGScrollEventUnitPixel for e in events)

    # duration 0 -> single legacy event
    events.clear()
    mac_input.scroll(-7, 3, unit="line", duration_s=0)
    assert len(events) == 1 and events[0]["dy"] == -7 and events[0]["dx"] == 3


def test_executor_scroll_uses_config_and_overrides(monkeypatch):
    calls = []
    monkeypatch.setattr("mcuaagent.exec.executor.mac_input.scroll",
                        lambda dy, dx=0, **kw: (calls.append({"dy": dy, "dx": dx, **kw}) or 5))
    monkeypatch.setattr("mcuaagent.exec.executor.mac_input.mouse_move", lambda *a, **k: None)
    cfg = make_cfg(scroll__unit="pixel", scroll__duration_s=0.5, scroll__speed=30.0, scroll__frequency=30)
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    obs = make_obs(title="文档")
    res = ex.scroll(-10, obs)
    assert res.result == "ok" and res.type == "scroll"
    assert calls[-1] == {"dy": -10.0, "dx": 0.0, "unit": "pixel", "duration_s": 0.5, "speed": 30.0, "frequency": 30}
    assert "duration=0.5s" in res.text and "speed=30/s" in res.text and "events=5" in res.text
    # explicit overrides + no window move
    res2 = ex.scroll(-2, obs, dx=1, duration_s=0.2, speed=5, unit="line", move_to_window=False)
    assert res2.result == "ok"
    assert calls[-1] == {"dy": -2.0, "dx": 1.0, "unit": "line", "duration_s": 0.2, "speed": 5.0, "frequency": 30}


def test_planner_normalizes_scroll_step_fields():
    planner = LLMPlanner(make_cfg())
    plan = planner.normalize_plan({
        "goal": "向下滚动页面",
        "steps": [
            {"instruction": "向下滚动一屏", "action_hint": "scroll", "scroll_dy": -600,
             "scroll_duration_s": 0.8, "scroll_speed": 750, "scroll_unit": "pixel"},
            {"instruction": "再往下滚一点", "action_hint": "scroll"},
        ],
        "done_rule": {"type": "all", "checks": [{"type": "app", "value": "com.apple.Safari"}]},
    }, "滚动页面")
    s1, s2 = plan.steps
    assert s1.action_hint == "scroll" and s1.scroll_dy == -600 and s1.scroll_duration_s == 0.8
    assert s1.scroll_speed == 750 and s1.scroll_unit == "pixel"
    assert s2.action_hint == "scroll" and s2.scroll_dy == -10.0  # default：向下 10 行
    # serialization round-trip keeps scroll fields
    d = s1.to_dict()
    assert d["scroll_dy"] == -600 and d["scroll_duration_s"] == 0.8
    from mcuaagent.models import PlanStep
    s1b = PlanStep.from_dict(d)
    assert s1b.scroll_unit == "pixel" and s1b.scroll_speed == 750
