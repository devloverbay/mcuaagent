import json
from types import SimpleNamespace

from helpers import make_cfg, make_obs

import mcuaagent.runtime.orchestrator as orch_mod
from mcuaagent.models import ActionResult, ObservationError, Plan, PlanStep, RouteResult, RuleResult, VerificationResult
from mcuaagent.runtime.orchestrator import Orchestrator
from mcuaagent.safety.guard import SafetyGuard

AFTER = make_obs(title="结果页", phase="after")
BEFORE = make_obs(title="首页", phase="before")


class FakeObserver:
    def __init__(self, before=BEFORE, after=AFTER, fail_initial=None):
        self.before = before
        self.after = after
        self.fail_initial = fail_initial
        self.observe_calls = []
        self.after_calls = 0

    def observe(self, phase="before", **kw):
        self.observe_calls.append(phase)
        if phase == "initial" and self.fail_initial:
            raise self.fail_initial
        return self.before

    def observe_after(self, phase="after", **kw):
        self.after_calls += 1
        if self.after is None:
            raise ObservationError("执行后没有可观测的前台窗口")
        return self.after


class FakeRouter:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def decide(self, **kw):
        self.calls.append({
            "task": kw["task"], "step_no": kw["step_no"], "fallback_used": kw["fallback_used"], "rule_done": kw["rule_done"],
            "high_risk": kw["high_risk"], "candidate_ids": [c.id for c in kw["candidates"]],
            "candidate_texts": [c.text for c in kw["candidates"]], "plan_version": kw["plan"].version, "history_len": len(kw["history"]),
            "instruction": kw["plan"].current().instruction if kw["plan"].current() else "",
        })
        assert len(self.responses) > 0, "FakeRouter ran out of responses"
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if callable(r):
            r = r(kw)
        if r.kind == "choice" and r.source == "auto":
            cid = kw["candidates"][0].id if kw["candidates"] else "none"
            return RouteResult(kind="choice", source="2b", choice=cid, decision=r.decision)
        return r


class FakePlanner:
    def __init__(self, plan, *, available=False, replan_plans=None, text="我到了"):
        self.available = available
        self.last_error = ""
        self.plan_result = plan
        self.replan_plans = list(replan_plans or [])
        self.text = text
        self.plan_calls = []
        self.replan_calls = []
        self.write_calls = []

    def plan(self, task, obs_summary):
        self.plan_calls.append(task)
        return self.plan_result

    def replan(self, plan, task, obs_summary, history, failure_reason=""):
        self.replan_calls.append({"failure_reason": failure_reason, "history_len": len(history), "task": task})
        return self.replan_plans.pop(0) if self.replan_plans else None

    def write_text(self, intent, task, context_summary=""):
        self.write_calls.append({"intent": intent, "task": task})
        return self.text


class FakeExecutor:
    def __init__(self, results=None, open_app_results=None):
        self.results = list(results or [])
        self.open_app_results = list(open_app_results or [])
        self.calls = []

    def _next(self, q, default):
        return q.pop(0) if q else default

    def click_candidate(self, candidate, obs, step=None, plan=None, action_type="click"):
        self.calls.append({"type": "click", "candidate": candidate.id, "candidate_text": candidate.text, "ax_ref": candidate.ax_ref})
        return self._next(self.results, ActionResult(type="click", result="ok", method="axpress"))

    def type_text(self, text, step, plan, obs):
        self.calls.append({"type": "type_text", "text": text})
        return self._next(self.results, ActionResult(type="type_text", result="ok", method="clipboard", text=text))

    def press_key(self, combo, step, plan, obs):
        self.calls.append({"type": "press_key", "combo": combo})
        return self._next(self.results, ActionResult(type="press_key", result="ok", method="cgEvent", text=combo))

    def open_app(self, target, step, plan, obs):
        self.calls.append({"type": "open_app", "target": target})
        return self._next(self.open_app_results, ActionResult(type="open_app", result="ok", method="open -a", text=target))


class FakeVerifier:
    def __init__(self, results=None):
        self.results = list(results or [])
        self.calls = []

    def verify(self, *, step, plan, before, after, action, candidate=None, typed_text="", sent=False):
        self.calls.append({
            "step": step.instruction, "action_type": action.type, "candidate": candidate.id if candidate else None,
            "typed_text": typed_text, "sent": sent,
            "before_title": before.window.title if before and before.window else None,
            "after_title": after.window.title if after and after.window else None,
        })
        if self.results:
            v = self.results.pop(0)
            return v(self.calls[-1]) if callable(v) else v
        return VerificationResult(rule=RuleResult(status="PASS", rule="fake"), passed=True, reason="ok")


class FakeRuleEngine:
    def __init__(self, done=False):
        self.value = done

    def rule_done(self, plan, obs):
        return bool(self.value)


def ok_v():
    return VerificationResult(rule=RuleResult(status="PASS", rule="fake"), passed=True, reason="ok")


def fail_v(status="FAIL", noul=0.2, reason="failed"):
    return VerificationResult(rule=RuleResult(status=status, rule="fake"), passed=False, noul_score=noul, reason=reason)


def _build(tmp_path, *, plan, router=None, planner=None, executor=None, verifier=None, observer=None, rule_done=False, on_event=None, should_stop=None, **cfg_over):
    cfg = make_cfg(**cfg_over)
    observer = observer or FakeObserver()
    router = router or FakeRouter([RouteResult(kind="choice", source="auto"), RouteResult(kind="success", source="rule", reason="done_rule")])
    planner = planner or FakePlanner(plan, available=False)
    executor = executor or FakeExecutor()
    verifier = verifier or FakeVerifier()
    orch = Orchestrator(
        cfg, observer=observer, router=router, planner=planner, executor=executor, verifier=verifier,
        rule_engine=FakeRuleEngine(rule_done), safety=SafetyGuard(cfg), on_event=on_event, runs_dir=str(tmp_path),
        should_stop=should_stop,
    )
    return SimpleNamespace(orch=orch, observer=observer, router=router, planner=planner, executor=executor, verifier=verifier, cfg=cfg)


ONE_STEP = Plan(goal="g", steps=[PlanStep(1, "点击搜索")], done_rule={"type": "all", "checks": [{"type": "window_title_contains", "value": "结果"}]})


def test_success_two_steps_and_trace_layout(tmp_path):
    events = []
    plan = Plan(goal="g", steps=[PlanStep(1, "点击搜索"), PlanStep(2, "点击结果")], done_rule={"type": "all", "checks": [{"type": "window_title_contains", "value": "结果"}]})
    env = _build(tmp_path, plan=plan, on_event=lambda k, d: events.append((k, d)))
    res = env.orch.run("点击搜索并打开结果")
    assert res.status == "SUCCESS" and res.steps_used == 2 and res.fallback_used == 0 and res.done_source == "rule"
    assert len(env.executor.calls) == 1 and env.executor.calls[0]["type"] == "click"
    assert env.executor.calls[0]["candidate_text"] == "搜索"
    assert len(env.router.calls) == 2
    assert env.router.calls[0]["plan_version"] == 0 and env.router.calls[0]["step_no"] == 1 and env.router.calls[0]["instruction"] == "点击搜索"
    assert env.router.calls[1]["step_no"] == 2 and env.router.calls[1]["instruction"] == "点击结果"
    assert env.verifier.calls[0]["candidate"] == "ax_1"
    kinds = [k for k, _ in events]
    assert kinds[0] == "obs" and "plan" in kinds and "route" in kinds and "action" in kinds and "verify" in kinds and "progress" in kinds
    assert kinds[-1] == "finish"
    d = env.orch.trace.dir
    for name in ["task.json", "final.json", "events.jsonl", "plan_v0.json", "initial_obs.json", "initial.png",
                 "step_001_try0_before_obs.json", "step_001_try0_before.png", "step_001_try0_candidates.json",
                 "step_001_try0_marks.png", "step_001_try0_route.json", "step_001_try0_action.json",
                 "step_001_try0_after_obs.json", "step_001_try0_after.png", "step_001_try0_verification.json",
                 "step_002_try0_route.json"]:
        assert (d / name).exists(), name
    final = json.loads((d / "final.json").read_text(encoding="utf-8"))
    assert final["status"] == "SUCCESS" and final["done_source"] == "rule" and final["steps_used"] == 2
    assert not (d / "step_002_try0_action.json").exists()  # second iteration ended at rule_done


def test_retry_twice_then_pass(tmp_path):
    env = _build(tmp_path, plan=ONE_STEP, verifier=FakeVerifier([fail_v(), fail_v(reason="still bad"), ok_v()]))
    res = env.orch.run("t")
    assert res.status == "SUCCESS" and res.steps_used == 2 and res.fallback_used == 0
    assert len(env.executor.calls) == 3
    assert len(env.verifier.calls) == 3
    assert env.observer.observe_calls.count("before_retry") == 2
    assert env.planner.replan_calls == []
    d = env.orch.trace.dir
    for r in (0, 1, 2):
        assert (d / f"step_001_try{r}_verification.json").exists()
        assert (d / f"step_001_try{r}_action.json").exists()
    assert env.router.calls[1]["step_no"] == 2


def test_retry_exhausted_without_planner_fails(tmp_path):
    planner = FakePlanner(ONE_STEP, available=False)
    env = _build(tmp_path, plan=ONE_STEP, planner=planner, verifier=FakeVerifier([fail_v(), fail_v(), fail_v(reason="third fail")]))
    res = env.orch.run("t")
    assert res.status == "FAILED" and res.attribution == "EXEC_FAIL" and res.steps_used == 1 and res.fallback_used == 0
    assert "third fail" in res.reason
    assert len(env.executor.calls) == 3 and planner.replan_calls == []
    assert not (env.orch.trace.dir / "plan_v1.json").exists()
    final = json.loads((env.orch.trace.dir / "final.json").read_text(encoding="utf-8"))
    assert final["attribution"] == "EXEC_FAIL"


def test_retry_exhausted_replans_then_succeeds(tmp_path):
    new_plan = Plan(goal="g", steps=[PlanStep(1, "先点左上角放大镜")], version=1, source="llm_replan")
    planner = FakePlanner(ONE_STEP, available=True, replan_plans=[new_plan])
    env = _build(tmp_path, plan=ONE_STEP, planner=planner, verifier=FakeVerifier([fail_v(), fail_v(), fail_v(reason="第三次失败")]))
    res = env.orch.run("t")
    assert res.status == "SUCCESS" and res.steps_used == 2 and res.fallback_used == 1
    assert len(planner.replan_calls) == 1 and "第三次失败" in planner.replan_calls[0]["failure_reason"]
    assert len(env.executor.calls) == 3  # no execution after replan because router answered rule_done
    assert env.router.calls[1]["plan_version"] == 1 and env.router.calls[1]["step_no"] == 2
    assert (env.orch.trace.dir / "plan_v1.json").exists()
    assert env.router.calls[1]["history_len"] >= 1


def test_route_replan_consumes_fallback_budget(tmp_path):
    new_plan = Plan(goal="g", steps=[PlanStep(1, "新计划")], version=1, source="llm_replan")
    router = FakeRouter([
        RouteResult(kind="replan", source="llm_replan", plan=new_plan, consumed_fallback=True, reason="改为先点图标"),
        RouteResult(kind="success", source="rule", reason="done_rule"),
    ])
    env = _build(tmp_path, plan=ONE_STEP, router=router)
    res = env.orch.run("t")
    assert res.status == "SUCCESS" and res.steps_used == 2 and res.fallback_used == 1
    assert env.executor.calls == [] and len(env.router.calls) == 2
    assert env.router.calls[1]["plan_version"] == 1 and env.router.calls[0]["fallback_used"] == 0
    assert (env.orch.trace.dir / "plan_v1.json").exists()


def test_route_failed_and_paused_statuses(tmp_path):
    env = _build(tmp_path, plan=ONE_STEP, router=FakeRouter([RouteResult(kind="failed", source="fallback_exhausted", reason="2B 连续弃权；兜底预算耗尽")]))
    res = env.orch.run("t")
    assert res.status == "FAILED" and res.attribution == "DECISION_WRONG" and res.steps_used == 1 and "兜底预算耗尽" in res.reason

    env2 = _build(tmp_path, plan=ONE_STEP, router=FakeRouter([RouteResult(kind="paused", source="2b_error", reason="2B 调用失败: 超时")]))
    res2 = env2.orch.run("t")
    assert res2.status == "PAUSED" and res2.attribution == "ENV" and "超时" in res2.reason


def test_blocked_action_fails_immediately_without_after_obs(tmp_path):
    blocked = ActionResult(type="click", result="blocked", safety_decision="block", safety_rule="danger_keyword:支付", error="danger_keyword:支付: 命中危险动作")
    env = _build(tmp_path, plan=ONE_STEP, executor=FakeExecutor(results=[blocked]))
    res = env.orch.run("t")
    assert res.status == "FAILED" and res.attribution == "SAFETY_BLOCKED" and "danger_keyword" in res.reason
    assert res.steps_used == 1 and res.fallback_used == 0
    assert len(env.executor.calls) == 1 and env.verifier.calls == [] and env.observer.after_calls == 0
    action = json.loads((env.orch.trace.dir / "step_001_try0_action.json").read_text(encoding="utf-8"))
    assert action["primary"]["result"] == "blocked" and action["primary"]["safety_rule"] == "danger_keyword:支付"


def test_direct_open_app_step_skips_2b_then_rule_done_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(orch_mod.mac_apps, "wait_until_frontmost", lambda *a, **k: True)
    plan = Plan(goal="打开微信", steps=[PlanStep(1, "打开微信", action_hint="open_app", app_target="微信", expect={"type": "app", "value": "微信"})],
                done_rule={"type": "all", "checks": [{"type": "app", "value": "微信"}]})
    after = make_obs(title="微信", phase="after", bundle="com.tencent.xinWeChat", app="WeChat", pid=200)
    observer = FakeObserver(after=after)
    env = _build(tmp_path, plan=plan, observer=observer, router=FakeRouter([RouteResult(kind="success", source="rule", reason="done_rule")]),
                   executor=FakeExecutor(open_app_results=[ActionResult(type="open_app", result="ok", method="open -a", text="微信")]))
    res = env.orch.run("打开微信")
    assert res.status == "SUCCESS" and res.steps_used == 2 and res.done_source == "rule"
    assert env.executor.calls == [{"type": "open_app", "target": "微信"}]
    assert len(env.router.calls) == 1 and env.router.calls[0]["step_no"] == 2  # direct step did not call 2B
    assert env.planner.write_calls == []
    assert env.verifier.calls[0]["action_type"] == "open_app" and env.verifier.calls[0]["after_title"] == "微信"
    d = env.orch.trace.dir
    route = json.loads((d / "step_001_try0_route.json").read_text(encoding="utf-8"))
    assert route["source"] == "plan_direct" and route["kind"] == "choice"
    assert not (d / "step_001_try0_marks.png").exists()
    assert (d / "step_002_try0_route.json").exists()


def test_text_and_send_flow(tmp_path):
    step = PlanStep(1, "在输入框输入并发送消息", need_text=True, text_intent="告诉张三我到了", action_hint="type_and_send")
    plan = Plan(goal="给张三发消息说我到了", steps=[step], done_rule={})
    planner = FakePlanner(plan, available=False, text="我到了")
    executor = FakeExecutor(results=[
        ActionResult(type="click", result="ok", method="axpress"),
        ActionResult(type="type_text", result="ok", method="clipboard", text="我到了"),
        ActionResult(type="press_key", result="ok", method="cgEvent", text="return"),
    ])
    env = _build(tmp_path, plan=plan, planner=planner, executor=executor)
    res = env.orch.run("给张三发消息说我到了")
    assert res.status == "SUCCESS" and res.steps_used == 2
    assert [c["type"] for c in executor.calls] == ["click", "type_text", "press_key"]
    assert executor.calls[1]["text"] == "我到了" and executor.calls[2]["combo"] == "return"
    assert planner.write_calls == [{"intent": "告诉张三我到了", "task": "给张三发消息说我到了"}]
    assert env.verifier.calls[0]["typed_text"] == "我到了" and env.verifier.calls[0]["sent"] is True
    action = json.loads((env.orch.trace.dir / "step_001_try0_action.json").read_text(encoding="utf-8"))
    assert [a["type"] for a in action["actions"]] == ["click", "type_text", "press_key"] and action["primary"]["type"] == "press_key"


def test_blocked_send_step_fails(tmp_path):
    step = PlanStep(1, "输入并发送消息", need_text=True, text_intent="告诉张三我到了", action_hint="type_and_send")
    plan = Plan(goal="给张三发消息说我到了", steps=[step])
    planner = FakePlanner(plan, text="我到了")
    blocked = ActionResult(type="press_key", result="blocked", safety_decision="block", safety_rule="send_recipient_not_whitelisted", error="当前聊天窗口标题不包含白名单联系人")
    executor = FakeExecutor(results=[
        ActionResult(type="click", result="ok", method="axpress"),
        ActionResult(type="type_text", result="ok", method="clipboard", text="我到了"),
        blocked,
    ])
    env = _build(tmp_path, plan=plan, planner=planner, executor=executor)
    res = env.orch.run("给张三发消息说我到了")
    assert res.status == "FAILED" and res.attribution == "SAFETY_BLOCKED" and res.steps_used == 1
    assert "send_recipient_not_whitelisted" in res.reason
    assert len(executor.calls) == 3 and env.verifier.calls == [] and env.observer.after_calls == 0


def test_empty_generated_text_blocks_before_typing(tmp_path):
    step = PlanStep(1, "输入并发送消息", need_text=True, text_intent="告诉张三我到了", action_hint="type_and_send")
    plan = Plan(goal="g", steps=[step])
    planner = FakePlanner(plan, text="")
    executor = FakeExecutor(results=[ActionResult(type="click", result="ok", method="axpress")])
    env = _build(tmp_path, plan=plan, planner=planner, executor=executor)
    res = env.orch.run("g")
    assert res.status == "FAILED" and res.attribution == "SAFETY_BLOCKED" and "LLM 未生成" in res.reason
    assert [c["type"] for c in executor.calls] == ["click"] and env.verifier.calls == []


def test_max_steps_exhausted_is_timeout(tmp_path):
    env = _build(tmp_path, plan=ONE_STEP, router=FakeRouter([RouteResult(kind="choice", source="auto")]), runtime__max_steps=2)
    res = env.orch.run("t")
    assert res.status == "FAILED" and res.attribution == "TIMEOUT" and res.steps_used == 2
    assert len(env.executor.calls) == 2
    final = json.loads((env.orch.trace.dir / "final.json").read_text(encoding="utf-8"))
    assert final["attribution"] == "TIMEOUT" and final["steps_used"] == 2


def test_initial_observation_permission_failure(tmp_path):
    observer = FakeObserver(fail_initial=ObservationError("无辅助功能（Accessibility）权限"))
    env = _build(tmp_path, plan=ONE_STEP, observer=observer)
    res = env.orch.run("t")
    assert res.status == "FAILED" and res.attribution == "OBS_PERMISSION" and res.steps_used == 0
    assert "权限" in res.reason and env.router.calls == [] and env.planner.plan_calls == []
    assert (env.orch.trace.dir / "final.json").exists()


def test_after_observation_failure_is_handled(tmp_path):
    # observe_after raises -> verifier gets after=None; the fake verifier still passes, pipeline must not crash
    observer = FakeObserver(after=None)
    env = _build(tmp_path, plan=ONE_STEP, observer=observer)
    res = env.orch.run("t")
    assert res.status == "SUCCESS"
    assert env.verifier.calls[0]["after_title"] is None
    events = [json.loads(l) for l in (env.orch.trace.dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["type"] == "observe_after_failed" for e in events)


class RetryObserver:
    """Returns `first` for initial/before observations and `retry` for before_retry observations."""

    def __init__(self, first, retry, after):
        self.first = first
        self.retry = retry
        self.after = after
        self.observe_calls = []
        self.after_calls = 0

    def observe(self, phase="before", **kw):
        self.observe_calls.append(phase)
        return self.retry if phase == "before_retry" else self.first

    def observe_after(self, phase="after", **kw):
        self.after_calls += 1
        return self.after


def test_retry_relocates_candidate_in_fresh_observation(tmp_path):
    from helpers import node_ax

    first = make_obs(
        title="首页", phase="before",
        nodes=[node_ax(0, "AXApplication", bbox=None), node_ax(1, "AXButton", "搜索", (100, 100, 80, 30), ["AXPress"], ref="ref-old")],
    )
    retry = make_obs(
        title="首页", phase="before_retry",
        nodes=[node_ax(0, "AXApplication", bbox=None), node_ax(1, "AXButton", "搜索", (300, 200, 80, 30), ["AXPress"], ref="ref-new")],
    )
    after = make_obs(title="结果页", phase="after")
    observer = RetryObserver(first, retry, after)
    env = _build(tmp_path, plan=ONE_STEP, observer=observer, verifier=FakeVerifier([fail_v(), ok_v()]))
    res = env.orch.run("t")
    assert res.status == "SUCCESS" and res.steps_used == 2
    # first attempt used the original AX ref; the retry used the relocated element from the fresh tree
    assert [c["ax_ref"] for c in env.executor.calls] == ["ref-old", "ref-new"]
    events = [json.loads(line) for line in (env.orch.trace.dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    rel = [e for e in events if e["type"] == "relocate"]
    assert len(rel) == 1 and rel[0]["old_fp"] != rel[0]["new_fp"] and rel[0]["retry"] == 1
    assert (env.orch.trace.dir / "step_001_try1_candidates_retry.json").exists()
    assert (env.orch.trace.dir / "step_001_try1_before_obs.json").exists()
    assert env.verifier.calls[1]["candidate"] == "ax_1"


# ---------------------------------------------------------------------------
# cancellation (menu bar GUI "停止") and preview events
# ---------------------------------------------------------------------------
def test_stop_before_start_aborts_without_observing_or_acting(tmp_path):
    env = _build(tmp_path, plan=ONE_STEP, should_stop=lambda: True)
    res = env.orch.run("t")
    assert res.status == "ABORTED" and res.attribution == "ABORTED" and res.steps_used == 0
    assert env.router.calls == [] and env.executor.calls == [] and env.verifier.calls == []
    # initial obs + plan still happened, and the trace records the aborted result
    assert env.planner.plan_calls == ["t"]
    final = json.loads((env.orch.trace.dir / "final.json").read_text(encoding="utf-8"))
    assert final["status"] == "ABORTED"


def test_stop_after_decision_prevents_action(tmp_path):
    flag = {"stop": False}

    def route(kw):
        flag["stop"] = True  # user clicks Stop while the decision is being made
        return RouteResult(kind="choice", source="auto")

    env = _build(tmp_path, plan=ONE_STEP, router=FakeRouter([route]), should_stop=lambda: flag["stop"])
    res = env.orch.run("t")
    assert res.status == "ABORTED" and res.attribution == "ABORTED" and res.steps_used == 0
    assert len(env.router.calls) == 1
    assert env.executor.calls == [] and env.verifier.calls == [] and env.observer.after_calls == 0
    assert not (env.orch.trace.dir / "step_001_try0_action.json").exists()


def test_stop_during_verification_prevents_retry(tmp_path):
    flag = {"stop": False}

    def first_verify(call):
        flag["stop"] = True  # stop arrives after a failed verification
        return fail_v()

    env = _build(tmp_path, plan=ONE_STEP, verifier=FakeVerifier([first_verify]), should_stop=lambda: flag["stop"])
    res = env.orch.run("t")
    assert res.status == "ABORTED" and res.attribution == "ABORTED"
    assert len(env.executor.calls) == 1  # no second attempt executed
    assert env.observer.observe_calls.count("before_retry") == 0
    assert (env.orch.trace.dir / "step_001_try0_verification.json").exists()
    assert not (env.orch.trace.dir / "step_001_try1_action.json").exists()


def test_preview_events_emitted_for_marks_and_after_obs(tmp_path):
    events = []
    env = _build(tmp_path, plan=ONE_STEP, on_event=lambda k, d: events.append((k, d)))
    res = env.orch.run("t")
    assert res.status == "SUCCESS"
    previews = [d for k, d in events if k == "preview"]
    assert len(previews) >= 3  # initial obs, marks before decision, after obs
    assert all(d.get("image") is not None and d.get("caption") for d in previews)
    captions = [d["caption"] for d in previews]
    assert any(c.startswith("初始观测") for c in captions)
    assert any("候选" in c and "点击搜索" in c for c in captions)
    assert any("执行后（通过）" in c for c in captions)
    # ordering: initial preview -> [obs, plan, preview(marks), route, action, verify, preview(after)]
    kinds = [k for k, _ in events[:8]]
    assert kinds[0] == "obs" and kinds[1] == "preview"
    assert kinds.index("preview", 2) < kinds.index("route")


# ---------------------------------------------------------------------------
# robustness: early completion after action, direct open_app without before-observation, observe retries
# ---------------------------------------------------------------------------
def test_early_success_when_done_rule_satisfied_after_action(tmp_path):
    seen = []
    env = _build(tmp_path, plan=ONE_STEP, rule_done=True, router=FakeRouter([RouteResult(kind="choice", source="auto")]),
                 on_event=lambda k, d: seen.append((k, d)))
    res = env.orch.run("t")
    assert res.status == "SUCCESS" and res.steps_used == 1 and res.done_source == "rule"
    assert len(env.router.calls) == 1 and len(env.executor.calls) == 1 and len(env.verifier.calls) == 1
    assert "动作后规则校验满足 done_rule" in res.detail
    assert any(k == "progress" and "任务完成" in str(d.get("next_subgoal")) for k, d in seen)
    final = json.loads((env.orch.trace.dir / "final.json").read_text(encoding="utf-8"))
    assert final["done_source"] == "rule" and final["steps_used"] == 1


class NoBeforeObserver(FakeObserver):
    """initial/after observations work, but 'before' observations fail (frontmost app has no window)."""

    def observe(self, phase="before", **kw):
        self.observe_calls.append(phase)
        if phase in ("before", "before_retry"):
            raise ObservationError("应用「终端」没有可观测的普通窗口（可能最小化或未打开窗口）")
        return self.before


def test_direct_open_app_tolerates_failed_before_observation(tmp_path, monkeypatch):
    monkeypatch.setattr(orch_mod.mac_apps, "wait_until_frontmost", lambda *a, **k: True)
    plan = Plan(goal="打开备忘录", steps=[PlanStep(1, "打开备忘录", action_hint="open_app", app_target="备忘录", expect={"type": "app", "value": "备忘录"})],
                done_rule={"type": "all", "checks": [{"type": "app", "value": "备忘录"}]})
    observer = NoBeforeObserver(after=make_obs(title="备忘录", phase="after", bundle="com.apple.Notes", app="备忘录", pid=200))
    env = _build(tmp_path, plan=plan, observer=observer, rule_done=True,
                 router=FakeRouter([RouteResult(kind="failed", source="should_not_be_called", reason="router must not be used")]),
                 executor=FakeExecutor(open_app_results=[ActionResult(type="open_app", result="ok", method="open -a", text="备忘录")]))
    res = env.orch.run("打开备忘录")
    assert res.status == "SUCCESS" and res.steps_used == 1 and res.done_source == "rule"
    assert env.executor.calls == [{"type": "open_app", "target": "备忘录"}]
    assert env.router.calls == []
    assert env.verifier.calls[0]["after_title"] == "备忘录"
    d = env.orch.trace.dir
    events = [json.loads(line) for line in (d / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["type"] == "observe_before_skipped" for e in events)
    assert not (d / "step_001_try0_before_obs.json").exists()
    assert (d / "step_001_try0_after_obs.json").exists() and (d / "step_001_try0_verification.json").exists()


def test_non_direct_step_retries_before_observation_then_fails(tmp_path):
    env = _build(tmp_path, plan=ONE_STEP, observer=NoBeforeObserver(), router=FakeRouter([RouteResult(kind="choice", source="auto")]))
    res = env.orch.run("t")
    assert res.status == "FAILED" and res.attribution == "OBS_ERROR" and res.steps_used == 0
    assert env.observer.observe_calls.count("before") == 3  # initial attempt + 2 retries
    assert env.router.calls == [] and env.executor.calls == []


def test_plan_fallback_emits_warning_note_and_trace_event(tmp_path):
    plan = Plan(goal="回到桌面", steps=[PlanStep(1, "回到桌面")], source="heuristic_plan_fallback")
    planner = FakePlanner(plan, available=True)
    planner.last_error = "LLM 请求超时（90.0s）"
    seen = []
    env = _build(tmp_path, plan=plan, planner=planner, on_event=lambda k, d: seen.append((k, d)),
                 router=FakeRouter([RouteResult(kind="success", source="rule", reason="done")]))
    res = env.orch.run("回到桌面")
    assert res.status == "SUCCESS"
    notes = [d.get("text", "") for k, d in seen if k == "note"]
    assert any("LLM 规划失败" in n and "超时" in n for n in notes)
    events = [json.loads(line) for line in (env.orch.trace.dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(e["type"] == "plan_fallback" and "超时" in e.get("error", "") for e in events)
