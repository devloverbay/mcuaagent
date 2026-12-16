"""Async speculative LLM prefetch (pick / replan / write_text) overlapped with VLX + screen execution."""
import copy
import json
import threading
import time

import pytest

from helpers import make_candidate, make_cfg, make_image, make_obs, make_window, node_ax

from mcuaagent.candidates.marks import render_marks
from mcuaagent.decision.planner_llm import PickResult
from mcuaagent.decision.prefetch import PlanPrefetcher, StepPrefetch, format_prefetch_event, plan_signature
from mcuaagent.decision.router import DecisionRouter
from mcuaagent.models import (
    ActionResult, Candidate, Decision, Plan, PlanStep, RouteResult, RuleResult, VerificationResult,
)
from mcuaagent.runtime.orchestrator import Orchestrator
from mcuaagent.safety.guard import SafetyGuard


# --------------------------------------------------------------------------- helpers / fakes
class SlowPrefetchPlanner:
    """Fake planner whose pick/replan/write_text run on prefetch worker threads; tracks call thread + args."""
    supports_prefetch = True
    available = True
    last_error = ""

    def __init__(self, *, pick_result=None, replan_plan=None, text="预取的文本", delays=None, gates=None):
        self.pick_result = pick_result if pick_result is not None else PickResult(action="pick", choice="ax_1", reason="prefetch pick")
        self.replan_plan = replan_plan if replan_plan is not None else Plan(
            goal="替代目标", steps=[PlanStep(1, "点击另一个按钮")], done_rule={"type": "all", "checks": []}, version=0)
        self.text = text
        self.delays = dict(delays or {})
        self.gates = dict(gates or {})
        self.calls = []
        self._lock = threading.Lock()

    def _enter(self, kind, payload):
        with self._lock:
            self.calls.append({"kind": kind, "thread": threading.current_thread().name, **payload})
        gate = self.gates.get(kind)
        if gate is not None:
            gate.wait(timeout=6.0)
        d = float(self.delays.get(kind, 0.0))
        if d > 0:
            time.sleep(d)

    def pick(self, task, plan, step, summary, candidates, history, reason=""):
        self._enter("pick", {"candidate_ids": [c.id for c in candidates], "reason": reason,
                             "step": step.instruction, "plan_version": plan.version})
        return self.pick_result

    def replan(self, plan, task, summary, history, failure_reason=""):
        self._enter("replan", {"failure_reason": failure_reason, "plan_version": plan.version})
        if callable(self.replan_plan):
            return self.replan_plan()
        return self.replan_plan

    def write_text(self, intent, task, context_summary=""):
        self._enter("write_text", {"intent": intent, "task": task, "context": context_summary})
        return self.text

    def plan(self, task, obs_summary):
        if getattr(self, "_plan", None) is not None:
            return self._plan
        return Plan(goal="g", steps=[PlanStep(1, "点击搜索")], done_rule={"type": "all", "checks": []})


class SyncPlanner:
    """Planner used by the router directly; tests assert whether it was called (synchronous fallback) or not."""
    available = True
    last_error = ""

    def __init__(self, *, pick=None, replan=None):
        self._pick = pick if pick is not None else PickResult(action="pick", choice="ax_2", reason="sync pick")
        self._replan = replan if replan is not None else Plan(
            goal="同步重规划", steps=[PlanStep(1, "同步步骤")], done_rule={"type": "all", "checks": []}, version=1)
        self.pick_calls = []
        self.replan_calls = []

    def pick(self, task, plan, step, summary, candidates, history, reason=""):
        self.pick_calls.append({"reason": reason, "candidate_ids": [c.id for c in candidates]})
        return self._pick(candidates) if callable(self._pick) else self._pick

    def replan(self, plan, task, summary, history, failure_reason=""):
        self.replan_calls.append({"failure_reason": failure_reason, "plan_version": plan.version})
        return self._replan


def make_plan(steps=("点击搜索",), *, version=0, need_text=False, text_intent=None):
    return Plan(goal="完成搜索", steps=[PlanStep(1, s, need_text=need_text, text_intent=text_intent) for s in steps],
                done_rule={"type": "all", "checks": [{"type": "window_title_contains", "value": "结果"}]}, version=version)


def two_cands():
    return [
        make_candidate("ax_1", "搜索", fingerprint="fp1", point_norm=(108, 115), bbox_norm=(80, 100, 40, 30)),
        make_candidate("ax_2", "发送", fingerprint="fp2", point_norm=(540, 500), bbox_norm=(500, 450, 80, 100)),
    ]


# --------------------------------------------------------------------------- prefetcher core
def test_prefetcher_available_rules():
    cfg = make_cfg()
    p = SlowPrefetchPlanner()
    pf = PlanPrefetcher(cfg, p)
    assert pf.available() is True
    # fakes without opt-in stay synchronous (legacy behaviour)
    class Plain:
        available = True
    assert PlanPrefetcher(cfg, Plain()).available() is False
    # explicit planner_factory enables prefetch even for a plain planner object
    assert PlanPrefetcher(cfg, Plain(), planner_factory=lambda: SlowPrefetchPlanner()).available() is True
    # disabled by config / planner unavailable
    cfg_off = make_cfg(llm__async_prefetch__enabled=False)
    assert PlanPrefetcher(cfg_off, p).available() is False
    p2 = SlowPrefetchPlanner(); p2.available = False
    assert PlanPrefetcher(cfg, p2).available() is False
    # closed prefetcher no longer available
    pf.close()
    assert pf.available() is False


def test_begin_step_starts_all_three_tickets_and_consumes_them():
    cfg = make_cfg()
    p = SlowPrefetchPlanner(delays={"pick": 0.02, "replan": 0.02, "write_text": 0.02}, text="今天天气")
    pf = PlanPrefetcher(cfg, p)
    plan = make_plan(("在搜索框输入关键词",), need_text=True, text_intent="查询 今天天气")
    t0 = time.perf_counter()
    sp = pf.begin_step(task="查天气", plan=plan, step=plan.current(), summary={"app": "Finder"}, candidates=two_cands(),
                       history=[{"step": 0}], step_no=1, retry=0)
    assert isinstance(sp, StepPrefetch) and sp.kinds == ["pick", "replan", "write_text"]
    assert (time.perf_counter() - t0) < 0.2  # begin_step returns immediately; work happens in background
    start_ev = sp.pop_events()
    assert len(start_ev) == 1 and start_ev[0]["kind"] == "start" and "pick" in start_ev[0]["note"]
    assert "后台 LLM 预取" in format_prefetch_event(start_ev[0])

    pr = sp.consume_pick()
    assert pr == PickResult(action="pick", choice="ax_1", reason="prefetch pick")
    txt = sp.consume_write_text()
    assert txt == "今天天气"
    newplan = sp.consume_replan(plan)
    assert newplan is not None and newplan.steps[0].instruction == "点击另一个按钮"
    assert newplan.version == 1 and newplan.cursor == 0  # normalized to current plan version + 1

    evs = sp.pop_events()
    hits = {e["kind"]: e for e in evs}
    assert set(hits) == {"pick", "replan", "write_text"} and all(e["hit"] for e in evs)
    assert "LLM.pick=pick ax_1" in hits["pick"]["note"] and hits["pick"]["elapsed_ms"] >= 0
    assert "v1" in hits["replan"]["note"] and "4 字" in hits["write_text"]["note"]
    assert "✓ 预取" in format_prefetch_event(hits["pick"])
    # all three ran on prefetch worker threads (not the main thread), with the right arguments
    assert all(c["thread"] != "MainThread" and c["thread"].startswith("mcuaagent-prefetch") for c in p.calls)
    pick_call = next(c for c in p.calls if c["kind"] == "pick")
    assert pick_call["candidate_ids"] == ["ax_1", "ax_2"] and pick_call["step"] == "在搜索框输入关键词"
    replan_call = next(c for c in p.calls if c["kind"] == "replan")
    assert "可能校验失败" in replan_call["failure_reason"] and replan_call["plan_version"] == 0
    wt_call = next(c for c in p.calls if c["kind"] == "write_text")
    assert wt_call["intent"] == "查询 今天天气" and wt_call["task"] == "查天气"
    # double consume is a miss, never a silent second hit
    assert sp.consume_pick() is None
    ev2 = sp.pop_events()
    assert ev2[-1]["kind"] == "pick" and ev2[-1]["hit"] is False
    pf.close()


def test_replan_validation_same_plan_stale_version_and_none():
    cfg = make_cfg()
    plan = make_plan(("点击搜索",), version=0)
    # same plan as current -> rejected
    same = make_plan(("点击搜索",), version=0)
    p_same = SlowPrefetchPlanner(replan_plan=same)
    sp = PlanPrefetcher(cfg, p_same).begin_step(task="t", plan=plan, step=plan.current(), summary={}, candidates=two_cands(), history=[])
    assert sp.consume_replan(plan) is None
    ev = [e for e in sp.pop_events() if e["kind"] == "replan"][-1]
    assert ev["hit"] is False and "相同" in ev["note"]
    assert format_prefetch_event(ev).count("同步 LLM 调用") == 1

    # stale base version (plan moved from v0 to v1 before consuming) -> rejected without waiting for result
    gate = threading.Event()
    p_stale = SlowPrefetchPlanner(gates={"replan": gate})
    sp2 = PlanPrefetcher(cfg, p_stale).begin_step(task="t", plan=plan, step=plan.current(), summary={}, candidates=two_cands(), history=[])
    plan_v1 = make_plan(("点击搜索",), version=1)
    t0 = time.perf_counter()
    assert sp2.consume_replan(plan_v1) is None
    assert time.perf_counter() - t0 < 0.2  # did not block on the gated worker
    ev2 = [e for e in sp2.pop_events() if e["kind"] == "replan"][-1]
    assert ev2["hit"] is False and "计划版本已变化" in ev2["note"]
    gate.set()
    sp2.discard()

    # planner returns None -> miss
    p_none = SlowPrefetchPlanner(); p_none.replan_plan = None
    # (FakePrefetchPlanner turns None into a default plan; force a real None via callable)
    p_none.replan_plan = lambda: None
    sp3 = PlanPrefetcher(cfg, p_none).begin_step(task="t", plan=plan, step=plan.current(), summary={}, candidates=two_cands(), history=[])
    assert sp3.consume_replan(plan) is None
    ev3 = [e for e in sp3.pop_events() if e["kind"] == "replan"][-1]
    assert ev3["hit"] is False and "返回空" in ev3["note"]


def test_pick_validation_timeout_and_worker_exception():
    cfg = make_cfg()
    plan = make_plan()
    # pick choice not in prefetched candidate snapshot -> miss
    p = SlowPrefetchPlanner(pick_result=PickResult(action="pick", choice="ax_99", reason="bad"))
    sp = PlanPrefetcher(cfg, p).begin_step(task="t", plan=plan, step=plan.current(), summary={}, candidates=two_cands(), history=[])
    assert sp.consume_pick() is None
    ev = [e for e in sp.pop_events() if e["kind"] == "pick"][-1]
    assert ev["hit"] is False and "不在当前候选" in ev["note"]

    # timeout: wait_s small, worker gated
    gate = threading.Event()
    p_slow = SlowPrefetchPlanner(gates={"pick": gate})
    sp2 = PlanPrefetcher(make_cfg(llm__async_prefetch__wait_s=0.06), p_slow).begin_step(
        task="t", plan=plan, step=plan.current(), summary={}, candidates=two_cands(), history=[])
    t0 = time.perf_counter()
    assert sp2.consume_pick() is None
    assert 0.03 <= time.perf_counter() - t0 < 0.6
    ev2 = [e for e in sp2.pop_events() if e["kind"] == "pick"][-1]
    assert ev2["hit"] is False and "等待超时" in ev2["note"]
    gate.set()

    # worker exception -> miss with error note, no propagation
    class Boom(SlowPrefetchPlanner):
        def replan(self, *a, **k):
            raise RuntimeError("boom-replan")
    sp3 = PlanPrefetcher(cfg, Boom()).begin_step(task="t", plan=plan, step=plan.current(), summary={}, candidates=two_cands(), history=[])
    assert sp3.consume_replan(plan) is None
    ev3 = [e for e in sp3.pop_events() if e["kind"] == "replan"][-1]
    assert ev3["hit"] is False and "boom-replan" in ev3["note"]


def test_no_tickets_for_open_app_or_non_need_text_steps_and_discard_cancels():
    cfg = make_cfg()
    p = SlowPrefetchPlanner()
    pf = PlanPrefetcher(cfg, p)
    plan = make_plan()
    # no need_text step -> only pick + replan
    sp = pf.begin_step(task="t", plan=plan, step=plan.current(), summary={}, candidates=two_cands(), history=[])
    assert sp.kinds == ["pick", "replan"]
    # empty candidates -> no pick ticket
    gate = threading.Event()
    p_g = SlowPrefetchPlanner(gates={"replan": gate})
    sp2 = PlanPrefetcher(cfg, p_g).begin_step(task="t", plan=plan, step=plan.current(), summary={}, candidates=[], history=[])
    assert sp2.kinds == ["replan"]
    sp2.discard()
    assert sp2.consume_replan(plan) is None and sp2.consume_pick() is None
    gate.set()
    # disabled sub-ticket flags
    cfg2 = make_cfg(llm__async_prefetch__pick=False, llm__async_prefetch__write_text=False)
    plan_wt = make_plan(need_text=True, text_intent="x")
    sp3 = PlanPrefetcher(cfg2, SlowPrefetchPlanner()).begin_step(task="t", plan=plan_wt, step=plan_wt.current(), summary={}, candidates=two_cands(), history=[])
    assert sp3.kinds == ["replan"]
    pf.close()


# --------------------------------------------------------------------------- router integration
class LowConfVLX:
    def __init__(self, decision=None):
        self.decision = decision or Decision(choice="none", p_none=0.9, confidence=0.05, done=0.0)
        self.calls = []

    def decide(self, image_data_url, candidates, instruction, state, done_instruction, rng=None):
        self.calls.append({"ids": [c.id for c in candidates]})
        return self.decision

    def noul(self, *a, **k):
        return 0.9, 1, ""


def _router(cfg, planner):
    client = LowConfVLX()
    router = DecisionRouter(cfg, client, planner)
    obs = make_obs(phase="before", title="首页")
    cands = two_cands()
    plan = make_plan()
    return router, client, obs, cands, plan, render_marks(obs.screenshot, cands)


def test_router_consumes_prefetched_pick_instead_of_sync_llm():
    cfg = make_cfg()
    prefetch_planner = SlowPrefetchPlanner(pick_result=PickResult(action="pick", choice="ax_1", reason="预取 LLM 选择"))
    sync_planner = SyncPlanner(pick=PickResult(action="pick", choice="ax_2", reason="同步 LLM 选择"))
    router, client, obs, cands, plan, marks = _router(cfg, sync_planner)
    pf = PlanPrefetcher(cfg, prefetch_planner)
    sp = pf.begin_step(task="完成任务", plan=plan, step=plan.current(), summary={"app": "Finder"}, candidates=cands,
                       history=[], step_no=1)
    r = router.decide(task="完成任务", obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=1,
                      fallback_used=0, history=[], rule_done=False, high_risk=False, prefetch=sp)
    assert r.kind == "choice" and r.source == "llm_pick" and r.choice == "ax_1" and r.consumed_fallback
    assert sync_planner.pick_calls == []  # no synchronous DeepSeek wait
    evs = [e for e in sp.pop_events() if e["kind"] == "pick"]
    assert evs and evs[0]["hit"] is True
    assert prefetch_planner.calls[0]["kind"] == "pick" and prefetch_planner.calls[0]["thread"] != "MainThread"
    assert len(client.calls) == 1
    pf.close()


def test_router_prefetched_pick_miss_falls_back_to_sync():
    cfg = make_cfg(llm__async_prefetch__wait_s=0.05)
    gate = threading.Event()
    prefetch_planner = SlowPrefetchPlanner(gates={"pick": gate})
    sync_planner = SyncPlanner(pick=PickResult(action="pick", choice="ax_2", reason="同步兜底"))
    router, client, obs, cands, plan, marks = _router(cfg, sync_planner)
    pf = PlanPrefetcher(cfg, prefetch_planner)
    sp = pf.begin_step(task="t", plan=plan, step=plan.current(), summary={}, candidates=cands, history=[], step_no=1)
    r = router.decide(task="t", obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=1,
                      fallback_used=0, history=[], rule_done=False, high_risk=False, prefetch=sp)
    assert r.kind == "choice" and r.source == "llm_pick" and r.choice == "ax_2"
    assert len(sync_planner.pick_calls) == 1 and "网格视觉定位" not in sync_planner.pick_calls[0]["reason"]
    ev = [e for e in sp.pop_events() if e["kind"] == "pick"][-1]
    assert ev["hit"] is False and "等待超时" in ev["note"]
    gate.set()
    pf.close()


def test_router_prefetched_replan_used_and_invalid_replan_falls_back_sync():
    cfg = make_cfg()
    # 1) prefetched pick says replan + prefetched replan is a valid different plan -> used immediately
    prefetch_planner = SlowPrefetchPlanner(
        pick_result=PickResult(action="replan", reason="候选不对"),
        replan_plan=Plan(goal="替代", steps=[PlanStep(1, "点击结果")], done_rule={"type": "all", "checks": []}, version=0))
    sync_planner = SyncPlanner(replan=Plan(goal="同步", steps=[PlanStep(1, "同步步骤")], done_rule={"type": "all", "checks": []}, version=1))
    router, client, obs, cands, plan, marks = _router(cfg, sync_planner)
    sp = PlanPrefetcher(cfg, prefetch_planner).begin_step(task="t", plan=plan, step=plan.current(), summary={}, candidates=cands, history=[])
    r = router.decide(task="t", obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=1,
                      fallback_used=0, history=[], rule_done=False, high_risk=False, prefetch=sp)
    assert r.kind == "replan" and r.source == "llm_replan" and r.plan.steps[0].instruction == "点击结果"
    assert r.plan.version == 1 and sync_planner.replan_calls == []
    evs = {e["kind"]: e for e in sp.pop_events() if e["kind"] != "start"}
    assert evs["pick"]["hit"] and evs["replan"]["hit"]

    # 2) prefetched replan identical to current -> rejected -> synchronous planner.replan with real reason
    same = make_plan()
    prefetch_planner2 = SlowPrefetchPlanner(pick_result=PickResult(action="replan", reason="候选不对"), replan_plan=same)
    sync_planner2 = SyncPlanner(replan=Plan(goal="同步", steps=[PlanStep(1, "同步步骤")], done_rule={"type": "all", "checks": []}, version=1))
    router2, client2, obs2, cands2, plan2, marks2 = _router(cfg, sync_planner2)
    sp2 = PlanPrefetcher(cfg, prefetch_planner2).begin_step(task="t", plan=plan2, step=plan2.current(), summary={}, candidates=cands2, history=[])
    r2 = router2.decide(task="t", obs=obs2, plan=plan2, candidates=cands2, marks_image=marks2, step_no=1,
                        fallback_used=0, history=[], rule_done=False, high_risk=False, prefetch=sp2)
    assert r2.kind == "replan" and r2.plan.steps[0].instruction == "同步步骤"
    assert len(sync_planner2.replan_calls) == 1 and "2B 选择了 none" in sync_planner2.replan_calls[0]["failure_reason"]
    evs2 = {e["kind"]: e for e in sp2.pop_events() if e["kind"] != "start"}
    assert evs2["replan"]["hit"] is False and "相同" in evs2["replan"]["note"]


def test_router_without_prefetch_uses_sync_planner():
    cfg = make_cfg()
    sync_planner = SyncPlanner(pick=PickResult(action="pick", choice="ax_2", reason="同步"))
    router, client, obs, cands, plan, marks = _router(cfg, sync_planner)
    r = router.decide(task="t", obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=1,
                      fallback_used=0, history=[], rule_done=False, high_risk=False)
    assert r.kind == "choice" and r.choice == "ax_2" and len(sync_planner.pick_calls) == 1


# --------------------------------------------------------------------------- orchestrator integration
class _Obs:
    def __init__(self, before, after=None):
        self.before = before
        self.after = after or before
        self.calls = []

    def observe(self, phase="before", **kw):
        self.calls.append(phase)
        return self.before

    def observe_after(self, phase="after", **kw):
        return self.after


class _Builder:
    def __init__(self, cands):
        self.cands = cands

    def build(self, obs, instruction):
        return [copy.copy(c) for c in self.cands]


class _Executor:
    def __init__(self, click_result=None, text_result=None):
        self.calls = []
        self.click_result = click_result
        self.text_result = text_result

    def click_candidate(self, candidate, obs, step=None, plan=None, action_type="click"):
        self.calls.append({"type": "click", "id": candidate.id, "text": candidate.text})
        if self.click_result is not None:
            return self.click_result
        return ActionResult(type="click", candidate_id=candidate.id, fingerprint=candidate.fingerprint, result="ok", method="cgEvent")

    def type_text(self, text, step, plan, obs):
        self.calls.append({"type": "type_text", "text": text})
        if self.text_result is not None:
            return self.text_result
        return ActionResult(type="type_text", result="ok", method="clipboard", text=text)

    def press_key(self, combo, step, plan, obs):
        self.calls.append({"type": "press_key", "combo": combo})
        return ActionResult(type="press_key", result="ok", method="cgEvent", text=combo)

    def open_app(self, target, step, plan, obs):
        self.calls.append({"type": "open_app", "target": target})
        return ActionResult(type="open_app", result="ok", method="open -a", text=target)


class _Verifier:
    def __init__(self, passed=True):
        self.passed = passed
        self.calls = []

    def verify(self, *, step, plan, before, after, action, candidate=None, typed_text="", sent=False):
        self.calls.append({"candidate": candidate.id if candidate else None, "typed_text": typed_text})
        if self.passed:
            return VerificationResult(rule=RuleResult(status="PASS", rule="fake"), passed=True, reason="ok")
        return VerificationResult(rule=RuleResult(status="FAIL", rule="fake"), passed=False, reason="仍失败")


class _Rules:
    def __init__(self, done_after=True):
        self.done_after = done_after
        self.n = 0

    def rule_done(self, plan, obs):
        self.n += 1
        return bool(self.done_after and self.n >= 2)


class _Planner(_Builder):
    """Planner passed to Orchestrator.plan() at start."""
    available = False
    last_error = ""

    def plan(self, task, obs_summary):
        return self._plan


def _obs_with_search():
    obs = make_obs(phase="before", title="首页")
    obs.ax.nodes = [
        node_ax(0, "AXApplication", "Finder", None),
        node_ax(1, "AXWindow", "首页", None),
        node_ax(2, "AXButton", "搜索", (100, 100, 80, 30), ["AXPress"]),
        node_ax(3, "AXTextField", "", (300, 100, 200, 30), []),
        node_ax(4, "AXButton", "发送", (500, 100, 80, 30), ["AXPress"]),
    ]
    return obs


def build_orch(tmp_path, *, planner, cfg=None, obs=None, executor=None, verifier=None, rules=None, builder=None, events=None,
               decision=None):
    cfg = cfg or make_cfg()
    obs = obs or _obs_with_search()
    cands = builder or two_cands()
    client = LowConfVLX(decision or Decision(choice="ax_1", confidence=0.95, p_none=0.01, done=0.0))
    router = DecisionRouter(cfg, client, SyncPlanner())
    executor = executor or _Executor()
    verifier = verifier or _Verifier(passed=True)
    rules = rules or _Rules(done_after=True)
    orch = Orchestrator(
        cfg, observer=_Obs(obs), router=router, planner=planner, executor=executor, verifier=verifier,
        rule_engine=rules, safety=SafetyGuard(cfg), builder=_Builder(cands),
        on_event=(lambda k, d: events.append((k, d)) if events is not None else None),
        runs_dir=str(tmp_path),
    )
    return orch, executor, verifier, rules


def _trace_dir(tmp_path):
    dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(dirs) == 1, dirs
    return dirs[0]


def test_orchestrator_prefetches_pick_and_uses_it_without_main_thread_wait(tmp_path):
    """VLX low-confidence -> the prefetched LLM.pick (running on a background thread since step start) is consumed;
    the synchronous planner.pick is never called on the main thread."""
    events = []
    plan = make_plan()
    planner = SlowPrefetchPlanner(pick_result=PickResult(action="pick", choice="ax_1", reason="后台预取选择"))
    planner._plan = plan
    planner.delays = {"pick": 0.15, "replan": 0.15}
    orch, executor, verifier, rules = build_orch(
        tmp_path, planner=planner, events=events, cfg=make_cfg(runtime__max_steps=1),
        decision=Decision(choice="none", p_none=0.9, confidence=0.05, done=0.0),  # VLX abstains -> prefetched LLM.pick is used
    )
    res = orch.run("完成搜索")
    assert res.status == "SUCCESS" and executor.calls[0]["id"] == "ax_1"
    picks = [c for c in planner.calls if c["kind"] == "pick"]
    assert len(picks) == 1 and picks[0]["thread"].startswith("mcuaagent-prefetch")  # only background prefetch, no sync pick
    assert executor.calls[0]["type"] == "click"
    trace = _trace_dir(tmp_path)
    notes = [d.get("text", "") for k, d in events if k == "note"]
    assert any("[prefetch]" in n and "已启动后台 LLM 预取" in n for n in notes)
    assert any("✓ 预取 pick" in n and "LLM.pick=pick ax_1" in n for n in notes)
    # semantic trace events persisted
    evs = [json.loads(line) for line in (trace / "events.jsonl").read_text().splitlines() if line.strip()]
    pf_events = [e for e in evs if e.get("kind") == "prefetch" or e.get("type") == "prefetch"]
    assert any(e.get("kind") == "pick" and e.get("hit") is True for e in pf_events)
    rj = json.loads((trace / "step_001_try0_route.json").read_text())
    assert rj["source"] == "llm_pick" and rj["choice"] == "ax_1"


def test_orchestrator_prefetches_write_text_for_need_text_step(tmp_path):
    plan = Plan(goal="搜索天气", steps=[PlanStep(1, "在搜索框输入天气", need_text=True, text_intent="搜索 今天天气")],
                done_rule={"type": "all", "checks": []})
    planner = SlowPrefetchPlanner(text="预取的天气文字", delays={"write_text": 0.05})
    planner._plan = plan
    events = []
    orch, executor, verifier, rules = build_orch(tmp_path, planner=planner, events=events)
    res = orch.run("搜索天气")
    assert res.status == "SUCCESS"
    types = [c for c in executor.calls if c["type"] == "type_text"]
    assert types and types[0]["text"] == "预取的天气文字"
    wt = [c for c in planner.calls if c["kind"] == "write_text"]
    assert len(wt) == 1 and wt[0]["thread"].startswith("mcuaagent-prefetch")  # prefetched, not sync on main thread
    assert wt[0]["intent"] == "搜索 今天天气"
    notes = [d.get("text", "") for k, d in events if k == "note"]
    assert any("✓ 预取 待输入文本（write_text） 命中" in n for n in notes)
    assert verifier.calls[0]["typed_text"] == "预取的天气文字"


def test_orchestrator_failure_uses_prefetched_replan_instead_of_blocking(tmp_path):
    plan = make_plan()
    prefetched = Plan(goal="替代目标", steps=[PlanStep(1, "点击另一个按钮")], done_rule={"type": "all", "checks": []}, version=0)
    planner = SlowPrefetchPlanner(pick_result=PickResult(action="pick", choice="ax_1", reason="x"), replan_plan=prefetched,
                                  delays={"replan": 0.05})
    planner._plan = plan
    events = []
    cfg = make_cfg(runtime__max_steps=1, runtime__max_retry=0, runtime__max_fallback=3)
    orch, executor, verifier, rules = build_orch(tmp_path, planner=planner, cfg=cfg, verifier=_Verifier(passed=False), events=events)
    res = orch.run("完成搜索")
    # step 1 verified as failed -> prefetched replan becomes plan v1, step_no moves to 2 > max_steps=1 -> TIMEOUT finish
    assert res.status == "FAILED" and res.attribution == "TIMEOUT" and res.fallback_used == 1
    replans = [c for c in planner.calls if c["kind"] == "replan"]
    assert len(replans) == 1 and replans[0]["thread"].startswith("mcuaagent-prefetch")  # no synchronous replan on main thread
    assert "可能校验失败" in replans[0]["failure_reason"]
    trace = _trace_dir(tmp_path)
    pv1 = json.loads((trace / "plan_v1.json").read_text())
    assert pv1["version"] == 1 and pv1["steps"][0]["instruction"] == "点击另一个按钮"
    notes = [d.get("text", "") for k, d in events if k == "note"]
    assert any("✓ 预取 失败替代方案（replan） 命中" in n and "v1" in n for n in notes)
    evs = [json.loads(line) for line in (trace / "events.jsonl").read_text().splitlines() if line.strip()]
    assert any(e.get("kind") == "replan" and e.get("hit") is True for e in evs)


def test_orchestrator_falls_back_to_sync_replan_when_prefetched_plan_is_same(tmp_path):
    plan = make_plan()
    sync_plan = Plan(goal="同步重规划", steps=[PlanStep(1, "同步步骤")], done_rule={"type": "all", "checks": []}, version=1)
    calls = {"n": 0}
    lock = threading.Lock()

    def replan_callable():
        with lock:
            calls["n"] += 1
            n = calls["n"]
        return make_plan() if n == 1 else sync_plan  # 1st call = prefetch (same plan), 2nd = sync fallback

    planner = SlowPrefetchPlanner(replan_plan=replan_callable)
    planner._plan = plan
    events = []
    cfg = make_cfg(runtime__max_steps=1, runtime__max_retry=0, runtime__max_fallback=3)
    orch, executor, verifier, rules = build_orch(tmp_path, planner=planner, cfg=cfg, verifier=_Verifier(passed=False), events=events)
    res = orch.run("完成搜索")
    assert res.status == "FAILED" and res.fallback_used == 1
    replans = [c for c in planner.calls if c["kind"] == "replan"]
    assert len(replans) == 2
    assert replans[0]["thread"].startswith("mcuaagent-prefetch") and replans[1]["thread"] == "MainThread"
    assert "可能校验失败" in replans[0]["failure_reason"]
    assert "子目标「点击搜索」校验失败" in replans[1]["failure_reason"]  # sync fallback gets the real failure reason
    trace = _trace_dir(tmp_path)
    pv1 = json.loads((trace / "plan_v1.json").read_text())
    assert pv1["steps"][0]["instruction"] == "同步步骤"
    notes = [d.get("text", "") for k, d in events if k == "note"]
    assert any("预取 失败替代方案（replan） 未命中" in n and "改为同步 LLM 调用" in n for n in notes)


def test_orchestrator_no_prefetch_when_planner_unavailable_or_disabled(tmp_path):
    plan = make_plan()
    # planner.available = False -> prefetcher not available, no background LLM calls
    class NoLLM:
        available = False
        last_error = ""

        def plan(self, task, summary):
            return plan

    events = []
    orch, executor, v, r = build_orch(tmp_path, planner=NoLLM(), events=events,
                                      cfg=make_cfg(runtime__max_steps=1))
    res = orch.run("完成搜索")
    assert res.status == "SUCCESS"
    assert not any(k == "note" and "[prefetch]" in d.get("text", "") for k, d in events)

    # enabled=False via config -> prefetcher disabled even with a prefetch-capable planner
    events2 = []
    planner = SlowPrefetchPlanner()
    planner._plan = plan
    orch2, *_ = build_orch(tmp_path / "second", planner=planner, events=events2,
                           cfg=make_cfg(runtime__max_steps=1, llm__async_prefetch__enabled=False))
    (tmp_path / "second").mkdir()
    res2 = orch2.run("完成搜索")
    assert res2.status == "SUCCESS"
    assert planner.calls == []  # no background pick/replan/write_text
    assert not any(k == "note" and "[prefetch]" in d.get("text", "") for k, d in events2)


def test_format_prefetch_events():
    s = format_prefetch_event({"kind": "start", "step": 2, "note": "pick / replan"})
    assert "[prefetch] step=2" in s and "pick / replan" in s and "与 VLX 决策/执行并行" in s
    h = format_prefetch_event({"kind": "replan", "step": 1, "hit": True, "elapsed_ms": 1500, "waited_ms": 0, "note": "v1 steps=2"})
    assert "✓ 预取 失败替代方案（replan） 命中" in h and "后台已运行 1500ms，等待 0ms" in h
    m = format_prefetch_event({"kind": "write_text", "step": 3, "hit": False, "waited_ms": 15000, "note": "等待超时（15.0s）"})
    assert "未命中" in m and "等待 15000ms" in m and "改为同步 LLM 调用" in m
