import json

import httpx

from helpers import make_candidate, make_cfg

from mcuaagent.decision.planner_llm import LLMPlanner, PickResult, extract_literal
from mcuaagent.models import Plan, PlanStep


def _chat(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": content}}]})


PLAN_JSON = {
    "goal": "给张三发消息说我到了",
    "steps": [
        {"id": 1, "instruction": "打开微信", "need_text": False, "text_intent": None, "action_hint": "open_app", "app_target": "微信", "expect": None},
        {"id": 2, "instruction": "点击搜索框", "need_text": False, "text_intent": None, "action_hint": "click", "expect": None},
        {"id": 3, "instruction": "在输入框输入并发送消息", "need_text": True, "text_intent": "告诉张三我到了",
         "action_hint": "type_and_send", "expect": {"type": "text_visible", "value": "我到了"}},
    ],
    "done_rule": {"type": "all", "checks": [
        {"type": "app", "value": "微信"},
        {"type": "text_visible", "value": "我到了"},
        {"type": "bogus", "value": "x"},
        {"type": "window_title_contains"},
    ]},
}


def _planner(handler, **over):
    over.setdefault("llm__retry_backoff_s", 0.0)  # keep retry tests fast
    cfg = make_cfg(llm__base_url="http://llm.local/v1", llm__model="test-model", llm__api_key="k-llm", **over)
    return LLMPlanner(cfg, transport=httpx.MockTransport(handler))


def test_unavailable_planner_heuristics():
    p = LLMPlanner(make_cfg())
    assert p.available is False
    plan = p.plan("打开微信", {"app": "Finder"})
    assert plan.source == "heuristic_plan"
    assert len(plan.steps) == 1 and plan.steps[0].action_hint == "open_app" and plan.steps[0].app_target == "微信"
    assert plan.done_rule["checks"] == [{"type": "app", "value": "微信"}]
    plan2 = p.plan("点击搜索", {})
    assert plan2.source == "heuristic_plan" and plan2.steps[0].action_hint == "click" and plan2.done_rule == {}
    assert p.pick("t", plan2, plan2.steps[0], {}, [], [], "r") is None
    assert p.replan(plan2, "t", {}, [], "failed") is None


def test_unavailable_planner_write_text_literal():
    p = LLMPlanner(make_cfg())
    assert extract_literal("告诉张三「我到了」") == "我到了"
    assert extract_literal('发送 "晚上一起吃饭" 给他') == "晚上一起吃饭"
    assert p.write_text("告诉张三「我到了」", "task") == "我到了"
    assert p.write_text("“收到，马上到”", "task") == "收到，马上到"
    assert p.write_text("  我到了  ", "task") == "我到了"


def test_llm_plan_happy_path_and_prompt_contract():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return _chat("```json\n" + json.dumps(PLAN_JSON, ensure_ascii=False) + "\n```")

    p = _planner(handler)
    plan = p.plan("打开微信，给张三发消息说我到了", {"app": "Finder", "bundle": "com.apple.finder"})
    assert plan.source == "llm_plan" and plan.version == 0
    assert [s.action_hint for s in plan.steps] == ["open_app", "click", "type_and_send"]
    assert plan.steps[0].app_target == "微信"
    assert plan.steps[2].need_text is True and plan.steps[2].text_intent == "告诉张三我到了"
    assert plan.steps[2].expect == {"type": "text_visible", "value": "我到了"}
    # bogus / value-less checks are dropped
    assert plan.done_rule["checks"] == [{"type": "app", "value": "微信"}, {"type": "text_visible", "value": "我到了"}]
    assert seen["url"] == "http://llm.local/v1/chat/completions"
    assert seen["auth"] == "Bearer k-llm"
    body = seen["body"]
    assert body["model"] == "test-model" and body["response_format"] == {"type": "json_object"}
    assert "给张三发消息说我到了" in body["messages"][1]["content"]
    assert "微信" in body["messages"][0]["content"]  # app aliases are included in the system prompt


def test_normalize_plan_cleans_fields():
    p = LLMPlanner(make_cfg())
    plan = p.normalize_plan(
        {"steps": [
            {"instruction": "打开微信", "action_hint": "open_app"},
            {"instruction": "乱跳", "action_hint": "fly", "expect": {"type": "nonsense", "value": "x"}},
            {"instruction": "打字", "need_text": "yes", "text_intent": "  "},
            {"instruction": ""}, "not a dict", {"instruction": "按回车", "action_hint": "SEND"},
        ]},
        "任务", version=2, source="llm_replan",
    )
    assert plan.version == 2 and plan.source == "llm_replan" and plan.goal == "任务"
    assert [s.id for s in plan.steps] == [1, 2, 3, 4]
    assert plan.steps[0].action_hint == "open_app" and plan.steps[0].app_target == "微信"
    assert plan.steps[1].action_hint == "click" and plan.steps[1].expect is None
    assert plan.steps[2].need_text is True and plan.steps[2].text_intent is None
    assert plan.steps[3].action_hint == "send"


def test_plan_http_error_falls_back_to_heuristic():
    p = _planner(lambda request: httpx.Response(500, text="server error"))
    plan = p.plan("点击搜索", {})
    assert plan.source == "heuristic_plan_fallback"
    assert "500" in p.last_error


def test_plan_non_json_falls_back_to_heuristic():
    p = _planner(lambda request: _chat("sorry I cannot output JSON"))
    plan = p.plan("打开微信", {})
    assert plan.source == "heuristic_plan_fallback"
    assert "JSON" in p.last_error


def test_response_format_400_is_retried_without_it():
    calls = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        calls.append(body)
        if "response_format" in body:
            return httpx.Response(400, text='{"error":"response_format is not supported"}')
        return _chat(json.dumps(PLAN_JSON, ensure_ascii=False))

    p = _planner(handler)
    plan = p.plan("任务", {})
    assert plan.source == "llm_plan" and len(calls) == 2
    assert "response_format" in calls[0] and "response_format" not in calls[1]


def test_pick_cases():
    contents = [
        {"action": "pick", "choice": "ax_2", "reason": "搜索按钮最相关"},
        {"action": "pick", "choice": "ax_99", "reason": "幻觉"},
        {"action": "replan", "reason": "候选里没有目标"},
        {"action": "who-knows", "reason": "?"},
    ]

    def handler(request: httpx.Request):
        return _chat(json.dumps(contents.pop(0), ensure_ascii=False))

    p = _planner(handler)
    cands = [make_candidate("ax_1", "搜索"), make_candidate("ax_2", "发送", fingerprint="fp2")]
    plan = Plan(goal="g", steps=[PlanStep(1, "点击发送")])
    r1 = p.pick("g", plan, plan.steps[0], {"app": "a"}, cands, [], "2B 选择了 none")
    assert r1 == PickResult(action="pick", choice="ax_2", reason="搜索按钮最相关")
    r2 = p.pick("g", plan, plan.steps[0], {"app": "a"}, cands, [], "reason")
    assert r2.action == "replan" and r2.choice is None
    r3 = p.pick("g", plan, plan.steps[0], {"app": "a"}, cands, [], "reason")
    assert r3.action == "replan"
    r4 = p.pick("g", plan, plan.steps[0], {"app": "a"}, cands, [], "reason")
    assert r4.action == "abort"


def test_pick_http_failure_returns_none():
    p = _planner(lambda request: httpx.Response(503, text="down"))
    plan = Plan(goal="g", steps=[PlanStep(1, "点击发送")])
    assert p.pick("g", plan, plan.steps[0], {}, [make_candidate("ax_1", "发送")], [], "r") is None
    assert "503" in p.last_error


def test_write_text_llm_strips_wrapping():
    def handler(request: httpx.Request):
        body = json.loads(request.content)
        assert "response_format" not in body  # plain text mode
        return _chat("```\n“我到了”\n```")

    p = _planner(handler)
    assert p.write_text("告诉张三我到了", "task", "与张三的聊天窗口") == "我到了"


def test_write_text_llm_failure_falls_back_to_literal():
    p = _planner(lambda request: httpx.Response(500, text="err"))
    assert p.write_text("告诉张三「我到了」", "task") == "我到了"


def test_replan_sets_version_and_passes_history():
    seen = {}

    def handler(request: httpx.Request):
        seen["user"] = json.loads(request.content)["messages"][1]["content"]
        return _chat(json.dumps(PLAN_JSON, ensure_ascii=False))

    p = _planner(handler)
    old = Plan(goal="g", steps=[PlanStep(1, "点击搜索")], version=1, source="llm_plan")
    new = p.replan(old, "给张三发消息", {"app": "微信"}, [{"step": 1, "instruction": "点击搜索", "action": "click", "passed": False, "reason": "未找到搜索按钮"}], failure_reason="校验失败")
    assert new is not None and new.version == 2 and new.source == "llm_replan" and new.cursor == 0
    assert "校验失败" in seen["user"] and "未找到搜索按钮" in seen["user"] and "点击搜索" in seen["user"]


def test_replan_returns_none_on_error():
    p = _planner(lambda request: httpx.Response(500, text="err"))
    old = Plan(goal="g", steps=[PlanStep(1, "x")])
    assert p.replan(old, "t", {}, [], "failed") is None


def test_llm_payload_includes_reasoning_effort_when_configured():
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = json.loads(request.content)
        return _chat(json.dumps(PLAN_JSON, ensure_ascii=False))

    p = _planner(handler, llm__reasoning_effort="low", llm__max_tokens=2000)
    plan = p.plan("任务", {})
    assert plan.source == "llm_plan"
    assert seen["body"]["reasoning_effort"] == "low" and seen["body"]["max_tokens"] == 2000


def test_llm_payload_omits_empty_reasoning_effort():
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = json.loads(request.content)
        return _chat(json.dumps(PLAN_JSON, ensure_ascii=False))

    _planner(handler).plan("任务", {})
    assert "reasoning_effort" not in seen["body"]


def test_chat_retries_transient_http_errors_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request):
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(503, text="busy")
        return _chat(json.dumps(PLAN_JSON, ensure_ascii=False))

    p = _planner(handler, llm__max_retries=2, llm__retry_backoff_s=0.0)
    plan = p.plan("任务", {})
    assert plan.source == "llm_plan" and calls["n"] == 3 and p.last_error == ""


def test_chat_retries_timeout_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return _chat(json.dumps(PLAN_JSON, ensure_ascii=False))

    p = _planner(handler, llm__max_retries=2, llm__retry_backoff_s=0.0)
    plan = p.plan("任务", {})
    assert plan.source == "llm_plan" and calls["n"] == 2 and p.last_error == ""


def test_chat_gives_up_after_retries_and_plan_falls_back():
    calls = {"n": 0}

    def handler(request: httpx.Request):
        calls["n"] += 1
        return httpx.Response(503, text="down")

    p = _planner(handler, llm__max_retries=2, llm__retry_backoff_s=0.0)
    plan = p.plan("打开微信", {})
    assert plan.source == "heuristic_plan_fallback" and calls["n"] == 3
    assert "503" in p.last_error


def test_param_fix_retry_does_not_sleep_or_count_as_transient():
    calls = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        calls.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(400, text='{"error":"reasoning_effort is not supported"}')
        return _chat(json.dumps(PLAN_JSON, ensure_ascii=False))

    p = _planner(handler, llm__reasoning_effort="low", llm__max_retries=0, llm__retry_backoff_s=5.0)
    plan = p.plan("任务", {})
    assert plan.source == "llm_plan" and len(calls) == 2 and "reasoning_effort" not in calls[1]


def test_llm_payload_sends_reasoning_effort_none_to_disable_thinking():
    """reasoning_effort='none' is a real value (DeepSeek disables thinking) and must not be dropped as falsy."""
    seen = {}
    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"goal":"g","steps":[]}'}}]})
    p = _planner(handler, llm__reasoning_effort="none")
    p.plan("测试", {})
    assert seen["body"]["reasoning_effort"] == "none"
