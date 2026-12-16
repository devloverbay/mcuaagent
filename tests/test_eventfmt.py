from helpers import make_candidate

from mcuaagent.eventfmt import candidate_table, format_event
from mcuaagent.models import ActionResult, Decision, Plan, PlanStep, RouteResult, TaskResult


def test_candidate_table_is_compact_for_gui_log():
    cands = [
        make_candidate("ax_1", "搜索", point_norm=(108, 115)),
        make_candidate("ocr_2", "Dry-run（只决策，不执行动作）", source="ocr", point_norm=(500, 900), actions=()),
    ]
    table = candidate_table(cands)
    lines = table.splitlines()
    assert len(lines) == 3
    assert "ax_1" in lines[1] and "搜索" in lines[1] and "AXPress" in lines[1]
    assert "ocr_2" in lines[2]
    # long labels are truncated so rows do not wrap in the 510 px log pane
    max_w = max(sum(2 if ord(ch) > 0x2E80 else 1 for ch in ln) for ln in lines)
    assert max_w <= 76
    assert candidate_table([]) == "  （无候选）"


def test_format_event_returns_text_or_none():
    assert format_event("preview", {"caption": "x", "image": object()}) is None
    assert format_event("note", {"text": "  [warn] LLM 规划失败"}) == "  [warn] LLM 规划失败"
    assert format_event("note", {}) is None
    assert format_event("unknown_kind", {}) is None
    plan = Plan(goal="给张三发消息", steps=[PlanStep(1, "点击搜索", need_text=False), PlanStep(2, "输入并发送", need_text=True, action_hint="type_and_send")],
                done_rule={"type": "all", "checks": [{"type": "app", "value": "微信"}]})
    s = format_event("plan", {"plan": plan})
    assert "plan v0" in s and "点击搜索" in s and "type_and_send, need_text" in s and "done_rule" in s
    r = RouteResult(kind="choice", source="2b", choice="ax_1", decision=Decision(choice="ax_1", confidence=0.9, p_none=0.02, done=0.0, latency_ms=120))
    s = format_event("route", {"step": 2, "route": r, "candidates": []})
    assert "choice=ax_1" in s and "kind=choice" in s and "source=2b" in s
    s = format_event("action", {"step": 2, "retry": 0, "actions": [ActionResult(type="click", candidate_id="ax_1", result="blocked", safety_decision="block", safety_rule="danger_keyword:支付", error="命中")]})
    assert "result=blocked" in s and "safety=block(danger_keyword:支付)" in s
    res = TaskResult(task="t", status="SUCCESS", steps_used=2, fallback_used=0, elapsed_ms=1234, done_source="rule", trace_dir="/tmp/x")
    s = format_event("finish", {"status": "SUCCESS", "steps": 2, "fallback_used": 0, "elapsed_ms": 1234, "trace_dir": "/tmp/x"})
    assert "[finish] SUCCESS" in s and "trace：/tmp/x" in s
    assert format_event("frontmost_wait", {"target": "微信", "matched": True}) is None
    assert "等待前台应用=微信" in (format_event("frontmost_wait", {"target": "微信", "matched": True}, verbose=True) or "")
