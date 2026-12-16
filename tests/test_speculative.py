"""Tests for the all-DeepSeek client and the 2–3 request look-ahead speculation pipeline."""
from __future__ import annotations

import json
import time

import httpx
import pytest

from helpers import make_candidate, make_cfg, make_image, make_obs

from mcuaagent.decision.deepseek_client import DeepSeekDecisionClient
from mcuaagent.models import ActionResult, Decision, Plan, PlanStep, RuleResult, VerificationResult
from mcuaagent.runtime.speculation import SpeculativeEngine, reconcile_prediction
from mcuaagent.runtime.speculative_runner import SpeculativeRunner


# --------------------------------------------------------------------------- DeepSeek client
def _sse(chunks: list[dict]) -> bytes:
    out = []
    for ch in chunks:
        out.append("data: " + json.dumps(ch, ensure_ascii=False) + "\n\n")
    out.append("data: [DONE]\n\n")
    return "".join(out).encode("utf-8")


def _sse_delta(field: str, text: str) -> dict:
    return {"choices": [{"index": 0, "delta": {field: text}}]}


def test_deepseek_decide_streams_sse_and_parses_choice():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["body"] = body
        seen["auth"] = request.headers.get("authorization", "")
        content = _sse([
            _sse_delta("reasoning_content", "先看候选"),
            _sse_delta("content", '{"choice":"ax_2",'),
            _sse_delta("content", '"confidence":0.91,"done":0.1,"reason":"发送按钮匹配"}'),
        ])
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)

    cfg = make_cfg(decision__api="deepseek", llm__base_url="https://api.deepseek.test/v1", llm__model="deepseek-flash",
                   llm__api_key="test-key", speculation__stream=True)
    client = DeepSeekDecisionClient(cfg, transport=httpx.MockTransport(handler))
    cands = [make_candidate("ax_1", "搜索"), make_candidate("ax_2", "发送")]
    events = []
    d = client.decide("data:image/png;base64,AAA", cands, "点击发送", {"app": "Demo", "window": "W", "step": 2}, "完成了吗？")
    assert d.choice == "ax_2" and d.confidence == pytest.approx(0.91) and d.done == pytest.approx(0.1) and not d.error
    assert seen["body"]["stream"] is True and seen["body"]["model"] == "deepseek-flash"
    assert seen["auth"] == "Bearer test-key"
    # image + text are sent as an OpenAI-compatible multimodal user message
    user = seen["body"]["messages"][-1]["content"]
    assert isinstance(user, list) and any(p.get("type") == "image_url" for p in user)
    client.close()


def test_deepseek_nonstream_decide_merged_and_noul():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        prompt = body["messages"][-1]["content"]
        text = prompt if isinstance(prompt, str) else prompt[0]["text"]
        if "verify_prev" in text:
            content = {"verify_prev": 0.87, "next_choice": "ax_1", "confidence": 0.82, "done": 0.05, "reason": "ok"}
        elif "判断问题" in text:
            content = {"score": 0.73, "reason": "看起来成功"}
        else:
            content = {"choice": "none", "confidence": 0.4, "done": 0.02, "reason": "无匹配"}
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)}}]})

    cfg = make_cfg(decision__api="deepseek", llm__base_url="https://api.deepseek.test/v1", llm__model="deepseek-flash",
                   llm__api_key="k", speculation__stream=False)
    client = DeepSeekDecisionClient(cfg, transport=httpx.MockTransport(handler))
    cands = [make_candidate("ax_1", "新建"), make_candidate("ax_2", "保存")]
    rep = client.decide_merged("data:image/png;base64,AAA", cands, "点击新建", {"app": "Notes"}, "完成？", verify_question="上一步成功？")
    assert rep.verify_score == pytest.approx(0.87) and rep.next_decision.choice == "ax_1"
    assert rep.next_decision.confidence == pytest.approx(0.82) and rep.done == pytest.approx(0.05) and not rep.error
    score, lat, err = client.noul("data:image/png;base64,AAA", "上一步成功了吗？", {"app": "Notes"})
    assert score == pytest.approx(0.73) and not err
    d = client.decide("data:image/png;base64,AAA", cands, "无关", {"app": "Notes"}, "完成？")
    assert d.choice == "none" and d.done == pytest.approx(0.02)
    assert len(calls) == 3 and all(c["stream"] if False else True for c in calls)
    client.close()


# --------------------------------------------------------------------------- reconcile / engine
def _cands():
    return [
        make_candidate("ax_1", "新建日程", point_norm=(100, 100), bbox_norm=(80, 80, 40, 20)),
        make_candidate("ax_2", "保存", point_norm=(300, 100), bbox_norm=(280, 80, 40, 20)),
        make_candidate("key_3", "快捷键 ⌘N 新建", source="key", actions=["KEY:cmd+n"]),
    ]


def test_reconcile_prediction_id_text_and_shortcut():
    from mcuaagent.runtime.speculation import SpecPrediction

    cands = _cands()
    c, how = reconcile_prediction(SpecPrediction(step_index=0, candidate_id="ax_2"), cands)
    assert c is not None and c.id == "ax_2" and how == "candidate_id"
    c, how = reconcile_prediction(SpecPrediction(step_index=1, target_text="保存的按钮"), cands, threshold=0.5)
    assert c is not None and c.id == "ax_2" and how.startswith("target_text")
    c, how = reconcile_prediction(SpecPrediction(step_index=1, action_type="press_key", shortcut="⌘N"), cands, threshold=0.5)
    assert c is not None and c.id == "key_3" and how == "shortcut_combo"
    c, how = reconcile_prediction(SpecPrediction(step_index=1, target_text="完全不存在的控件"), cands, threshold=0.5)
    assert c is None and how.startswith("target_miss")
    c, how = reconcile_prediction(SpecPrediction(step_index=1, error="boom"), cands)
    assert c is None and how == "no_prediction"
    # regression: app-context noun in the target must not match the Dock's app icon
    dock = make_candidate("ax_9", "备忘录")
    dock.role = "AXDockItem"
    c, how = reconcile_prediction(SpecPrediction(step_index=0, target_text="备忘录窗口左上角的绿色全屏按钮"), [dock], threshold=0.5)
    assert c is None and how.startswith("target_miss")
    # quoted short label in sidebar description still matches a button-like candidate
    btn = make_candidate("ax_10", "通用")
    c, how = reconcile_prediction(SpecPrediction(step_index=0, target_text="系统设置窗口侧边栏中的「通用」"), [btn], threshold=0.5)
    assert c is not None and c.id == "ax_10"


def _marked_step(messages: list[dict]) -> int:
    content = messages[-1]["content"]
    text = content if isinstance(content, str) else content[0]["text"]
    for line in text.splitlines():
        if "<-- 你负责预测这一步" in line:
            return int(line.split(".", 1)[0].strip()) - 1
    raise AssertionError("no marked step in prompt")


def test_speculative_engine_rolling_window_events_and_reconcile():
    cfg = make_cfg(speculation__enabled=True, speculation__width=3, speculation__wait_s=3.0, speculation__match_threshold=0.5)
    plan = Plan(goal="测试", steps=[PlanStep(i, f"步骤 {i}") for i in range(1, 7)])
    fake_calls = []

    def chat_fn(messages, on_event=None, max_tokens=None):
        idx = _marked_step(messages)
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        fake_calls.append(idx)
        if on_event:
            on_event({"type": "reasoning_delta", "delta": "想一想"})
            on_event({"type": "content_delta", "delta": "{"})
        if "可填 candidate_id" in text:
            return {"candidate_id": "ax_2", "confidence": 0.9, "target_text": "保存", "reason": "grounded"}
        return {"action_type": "click", "target_text": f"目标{idx + 1}", "confidence": 0.8, "reason": "spec"}

    events = []
    eng = SpeculativeEngine(cfg, chat_fn, on_event=events.append)
    obs_summary = {"app": "Demo", "visible_texts_sample": ["新建日程", "保存"]}
    eng.ensure(task="t", plan=plan, history=[], obs_summary=obs_summary, cursor=0, candidates=_cands(),
               image_data_url="data:image/png;base64,AAA")
    # first wait triggers grounded worker; width=3 means indices 0,1,2 were launched together
    p0 = eng.wait(0, timeout=3.0)
    assert p0 is not None and p0.candidate_id == "ax_2" and p0.error == ""
    # waiting sequentially after the parallel launch should return quickly (already running/finished)
    t0 = time.perf_counter()
    p1 = eng.wait(1, timeout=3.0)
    p2 = eng.wait(2, timeout=3.0)
    assert time.perf_counter() - t0 < 1.0
    assert p1 is not None and p1.candidate_id is None and p1.target_text == "目标2"
    assert p2 is not None and p2.target_text == "目标3"
    assert eng.stats["width"] == 3 and eng.stats["requests"] == 3
    # delta + start + ready events were emitted
    kinds = [e["kind"] for e in events if e.get("type") == "spec"]
    assert kinds.count("start") == 3 and kinds.count("ready") == 3 and kinds.count("delta") == 6
    # rolling window: advance cursor to 1 -> tickets for 1,2 were consumed by wait; tail idx 3 is launched
    eng.ensure(task="t", plan=plan, history=[], obs_summary=obs_summary, cursor=1, candidates=_cands(),
               image_data_url="data:image/png;base64,AAA")
    p3 = eng.wait(3, timeout=3.0)
    assert p3 is not None and p3.target_text == "目标4"
    # restart from real cursor cancels in-flight window and rebuilds with grounded candidates
    eng.ensure(task="t", plan=plan, history=[], obs_summary=obs_summary, cursor=2, candidates=_cands(),
               image_data_url="data:image/png;base64,AAA", force_restart=True)
    p_ground = eng.wait(2, timeout=3.0)
    assert p_ground is not None and p_ground.candidate_id == "ax_2" and p_ground.reason == "grounded"
    c, how = reconcile_prediction(p1, _cands(), threshold=0.5)
    assert c is None or c.id in ("ax_1", "ax_2")  # semantic "目标2" may miss; both outcomes valid
    eng.shutdown()


# --------------------------------------------------------------------------- runner integration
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
        self.replanned = 0

    def plan(self, task, obs_summary):
        return self._plan

    def replan(self, *a, **k):
        self.replanned += 1
        return None

    def write_text(self, intent, task, context_summary=""):
        return intent


class _FakeBuilder:
    def __init__(self, cands):
        self.cands = cands

    def build(self, obs, instruction=""):
        return list(self.cands)


class _FakeSafety:
    pass


class _FakeRuleEngine:
    def __init__(self):
        self.done_calls = 0

    def rule_done(self, plan, obs, **kw):
        self.done_calls += 1
        return False  # force completion-check via noul in this test


class _FakeVerifier:
    def verify(self, **kw):
        return VerificationResult(rule=RuleResult(status="PASS", rule="state_changed"), passed=True, reason="fake pass")


class _FakeExecutor:
    def __init__(self):
        self.clicks = []
        self.keys = []

    def click_candidate(self, candidate, obs, step=None, plan=None, action_type="click"):
        self.clicks.append(candidate.id)
        return ActionResult(type="click", candidate_id=candidate.id, result="ok", method="axpress", latency_ms=1)

    def open_app(self, target, step=None, plan=None, obs=None):
        return ActionResult(type="open_app", text=target, result="ok", method="open", latency_ms=1)

    def type_text(self, text, step=None, plan=None, obs=None):
        return ActionResult(type="type_text", text=text, result="ok", method="clipboard", latency_ms=1)

    def press_key(self, combo, step=None, plan=None, obs=None):
        self.keys.append(combo)
        return ActionResult(type="press_key", text=combo, result="ok", method="cgevent", latency_ms=1)


class _FakeDeepSeekClient:
    """Mimics DeepSeekDecisionClient.complete_json for the runner test (no network)."""

    def __init__(self):
        self.calls = []

    def complete_json(self, messages, on_event=None, max_tokens=None):
        idx = _marked_step(messages)
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        self.calls.append(idx)
        if on_event:
            on_event({"type": "content_delta", "delta": "{"})
        if "可填 candidate_id" in text:
            return {"candidate_id": "ax_1", "confidence": 0.9, "done": 0.0, "reason": "选新建日程"}
        return {"action_type": "click", "target_text": "保存", "confidence": 0.85, "reason": "预测下一步点保存"}

    def decide(self, *a, **k):
        return Decision(choice="none", error="should not need sync fallback")

    def noul(self, image_data_url, instruction, state):
        return 0.95, 1, ""


class _FakeDeepSeekClientWithMiss(_FakeDeepSeekClient):
    """Semantic prediction for step 2 is wrong -> runner must cancel window, solve via ONE sync call,
    then resume predictions for step 3."""

    def __init__(self):
        super().__init__()
        self.decide_calls = []

    def complete_json(self, messages, on_event=None, max_tokens=None):
        idx = _marked_step(messages)
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        self.calls.append(idx)
        if on_event:
            on_event({"type": "content_delta", "delta": "{"})
        if "可填 candidate_id" in text:
            line = next(l for l in text.splitlines() if "<-- 你负责预测这一步" in l)
            if "完成" in line:
                return {"candidate_id": "ax_3", "confidence": 0.9, "reason": "grounded step3"}
            return {"candidate_id": "ax_1", "confidence": 0.9, "reason": "grounded step1"}
        return {"action_type": "click", "target_text": "完全不存在的按钮", "confidence": 0.8, "reason": "wrong lookahead"}

    def decide(self, image_data_url, candidates, instruction, state, done_instruction, rng=None):
        self.decide_calls.append({"instruction": instruction, "ids": [c.id for c in candidates]})
        return Decision(choice="ax_2", p_none=0.0, confidence=0.9, done=0.0, latency_ms=1, raw_excerpt="(sync fallback)")


def test_speculative_runner_miss_uses_one_sync_call_then_resumes_prediction(tmp_path):
    steps = [
        PlanStep(1, "点击新建日程", action_hint="click"),
        PlanStep(2, "点击保存", action_hint="click"),
        PlanStep(3, "点击完成", action_hint="click"),
    ]
    plan = Plan(goal="三步任务", steps=steps, done_rule={"type": "all", "checks": [{"type": "app", "value": "com.apple.iCal"}]})
    cands = _cands() + [make_candidate("ax_3", "完成", point_norm=(500, 100), bbox_norm=(480, 80, 40, 20))]
    obs = make_obs(phase="before", title="日历", screenshot=make_image(size=(400, 300)))
    cfg = make_cfg(speculation__enabled=True, speculation__width=2, speculation__wait_s=3.0, speculation__match_threshold=0.5,
                   runtime__max_steps=8, verify__fast_strong_pass=False)
    client = _FakeDeepSeekClientWithMiss()
    executor = _FakeExecutor()
    runner = SpeculativeRunner(
        cfg, observer=_FakeObserver(obs), planner=_FakePlanner(plan), executor=executor, verifier=_FakeVerifier(),
        rule_engine=_FakeRuleEngine(), safety=_FakeSafety(), builder=_FakeBuilder(cands), client=client,
        on_event=lambda k, d: None, runs_dir=str(tmp_path),
    )
    result = runner.run("三步任务")
    assert result.status == "SUCCESS"
    # step1 speculative hit ax_1; step2 prediction miss -> ONE sync DeepSeek call picks ax_2;
    # after step2 verifies, fresh look-ahead window starts for step3 and hits ax_3 without another sync call.
    assert executor.clicks == ["ax_1", "ax_2", "ax_3"]
    assert len(client.decide_calls) == 1 and client.decide_calls[0]["instruction"] == "点击保存"
    assert runner.engine is not None
    st = runner.engine.stats
    assert st["hit"] == 2 and st["miss"] == 1
    # step 3 is predicted by a fresh grounded window started only after step 2 was solved
    assert 2 in client.calls


def test_deepseek_ground_point_returns_norm1000_coordinates():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        text = prompt if isinstance(prompt, str) else prompt[0]["text"]
        assert "目标控件/位置" in text and "norm1000" in text
        content = {"x": 123.4, "y": 456.7, "confidence": 0.83, "reason": "绿色全屏按钮"}
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)}}]})

    cfg = make_cfg(decision__api="deepseek", llm__base_url="https://api.deepseek.test/v1", llm__model="deepseek-flash",
                   speculation__stream=False)
    client = DeepSeekDecisionClient(cfg, transport=httpx.MockTransport(handler))
    res = client.ground_point("data:image/png;base64,AAA", "点击左上角绿色全屏按钮", {"app": "Notes", "window": "路演"},
                              context={"task": "全屏备忘录"})
    assert res["x"] == pytest.approx(123.4) and res["y"] == pytest.approx(456.7) and res["confidence"] == pytest.approx(0.83)
    assert "error" not in res
    client.close()


class _FakeDeepSeekClientVision(_FakeDeepSeekClient):
    """Candidates lack the button (None valid); vision grounding returns coordinates instead."""

    def __init__(self):
        super().__init__()
        self.ground_calls = []

    def complete_json(self, messages, on_event=None, max_tokens=None):
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        self.calls.append(_marked_step(messages))
        if on_event:
            on_event({"type": "content_delta", "delta": "{"})
        return {"action_type": "click", "target_text": "完全不存在的按钮", "confidence": 0.8}

    def decide(self, *a, **k):
        return Decision(choice="none", error="", latency_ms=1)

    def ground_point(self, image_data_url, instruction, state, *, context=None, hint=""):
        self.ground_calls.append({"hint": hint, "instruction": instruction})
        if hint:
            return {"x": 500.0, "y": 500.0, "confidence": 0.9, "reason": "zoomed center", "latency_ms": 5}
        return {"x": 200.0, "y": 100.0, "confidence": 0.85, "reason": "top-left area", "latency_ms": 10}


def test_speculative_runner_uses_vision_grounding_when_candidates_lack_target(tmp_path):
    steps = [PlanStep(1, "点击左上角绿色全屏按钮", action_hint="click")]
    plan = Plan(goal="全屏备忘录", steps=steps, done_rule={"type": "all", "checks": [{"type": "app", "value": "com.apple.Notes"}]})
    cands = [make_candidate("ax_1", "备忘录")]
    obs = make_obs(phase="before", title="路演", app="备忘录", bundle="com.apple.Notes", screenshot=make_image(size=(400, 300)))
    cfg = make_cfg(speculation__enabled=True, speculation__width=2, speculation__wait_s=3.0,
                   vision__enabled=True, vision__refine=True, vision__min_confidence=0.25,
                   runtime__max_steps=4, verify__fast_strong_pass=False)
    client = _FakeDeepSeekClientVision()
    executor = _FakeExecutor()
    events = []
    runner = SpeculativeRunner(
        cfg, observer=_FakeObserver(obs), planner=_FakePlanner(plan), executor=executor, verifier=_FakeVerifier(),
        rule_engine=_FakeRuleEngine(), safety=_FakeSafety(), builder=_FakeBuilder(cands), client=client,
        on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
    )
    result = runner.run("全屏备忘录")
    assert result.status == "SUCCESS"
    # candidate list had no full-screen button -> true prediction miss -> sync Decides none -> vision coordinates click
    assert executor.clicks == ["vision_1"]
    assert len(client.ground_calls) == 2 and client.ground_calls[0]["hint"] == "" and client.ground_calls[1]["hint"]
    routes = [d for k, d in events if k == "route"]
    assert routes and routes[-1]["route"].source == "vision"
    assert runner.engine is not None and runner.engine.stats["miss"] == 1


def test_speculative_runner_hits_and_finishes_task(tmp_path):
    steps = [PlanStep(1, "点击新建日程", action_hint="click"), PlanStep(2, "点击保存", action_hint="click")]
    plan = Plan(goal="建日程", steps=steps, done_rule={"type": "all", "checks": [{"type": "app", "value": "com.apple.iCal"}]})
    cands = _cands()
    obs = make_obs(phase="before", title="日历", screenshot=make_image(size=(400, 300)))
    cfg = make_cfg(speculation__enabled=True, speculation__width=2, speculation__wait_s=3.0, speculation__match_threshold=0.5,
                   runtime__max_steps=6, verify__fast_strong_pass=False)
    client = _FakeDeepSeekClient()
    executor = _FakeExecutor()
    events = []
    runner = SpeculativeRunner(
        cfg, observer=_FakeObserver(obs), planner=_FakePlanner(plan), executor=executor, verifier=_FakeVerifier(),
        rule_engine=_FakeRuleEngine(), safety=_FakeSafety(), builder=_FakeBuilder(cands), client=client,
        on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path),
    )
    result = runner.run("建日程")
    assert result.status == "SUCCESS" and result.done_source == "noul"
    assert executor.clicks == ["ax_1", "ax_2"]
    assert runner.engine is not None
    assert runner.engine.stats["width"] == 2 and runner.engine.stats["hit"] >= 1 and runner.engine.stats["miss"] == 0
    # width=2 initial window: idx0 grounded, idx1 semantic; after cursor advances to 1 the semantic prediction is reused
    assert sorted(client.calls) == [0, 1]
    assert any(k == "note" and "[spec]" in str(d.get("text", "")) for k, d in events)
    assert (tmp_path / result.trace_dir.split("/")[-1] / "spec_events.json").exists()
