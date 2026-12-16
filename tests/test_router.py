import random

from helpers import make_candidate, make_cfg, make_image, make_obs

from mcuaagent.candidates.marks import render_marks
from mcuaagent.decision.planner_llm import PickResult
from mcuaagent.decision.router import DecisionRouter
from mcuaagent.models import Decision, Plan, PlanStep


class FakeClient:
    def __init__(self, decisions=None):
        self.decisions = list(decisions or [])
        self.calls = []

    def decide(self, image_data_url, candidates, instruction, state, done_instruction, rng=None):
        self.calls.append({
            "ids": [c.id for c in candidates], "fps": [c.fingerprint for c in candidates], "texts": [c.text for c in candidates],
            "instruction": instruction, "state": dict(state or {}), "done_question": done_instruction, "image": image_data_url,
        })
        d = self.decisions.pop(0) if self.decisions else Decision(choice="none", p_none=1.0, confidence=0.0)
        if callable(d):
            d = d(candidates)
        return d

    def noul(self, *a, **k):
        return 0.9, 1, ""


class FakePlanner:
    def __init__(self, *, available=True, pick=None, replan=None):
        self.available = available
        self.last_error = ""
        self._pick = pick if pick is not None else PickResult(action="pick", choice="ax_1", reason="fallback pick")
        self._replan = replan
        self.pick_calls = []
        self.replan_calls = []

    def pick(self, task, plan, step, obs_summary, candidates, history, reason=""):
        self.pick_calls.append({"task": task, "step": step.instruction, "cand_ids": [c.id for c in candidates], "reason": reason, "history": history})
        return self._pick(candidates) if callable(self._pick) else self._pick

    def replan(self, plan, task, obs_summary, history, failure_reason=""):
        self.replan_calls.append({"task": task, "failure_reason": failure_reason, "history": history})
        if callable(self._replan):
            return self._replan(plan)
        return self._replan


def _setup(client_decisions=None, planner=None, cfg=None, **kw):
    cfg = cfg or make_cfg()
    client = FakeClient(client_decisions)
    planner = planner or FakePlanner()
    router = DecisionRouter(cfg, client, planner)
    obs = make_obs(phase="before", title="首页")
    cands = [
        make_candidate("ax_1", "搜索", fingerprint="fp1", point_norm=(108, 115), bbox_norm=(80, 100, 40, 30)),
        make_candidate("ax_2", "发送", fingerprint="fp2", point_norm=(540, 500), bbox_norm=(500, 450, 80, 100)),
    ]
    plan = Plan(goal="给张三发消息", steps=[PlanStep(1, "点击搜索")],
                done_rule={"type": "all", "checks": [{"type": "window_title_contains", "value": "结果"}]})
    marks = render_marks(obs.screenshot, cands)
    params = dict(task="给张三发消息", obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=2,
                  fallback_used=0, history=[], rule_done=False, high_risk=False, rng=random.Random(0))
    params.update(kw)
    return router, client, planner, params


def test_rule_done_short_circuits_without_calling_2b():
    router, client, planner, params = _setup(rule_done=True)
    r = router.decide(**params)
    assert r.kind == "success" and r.source == "rule"
    assert client.calls == [] and planner.pick_calls == []


def test_done_over_threshold_returns_success_noul():
    # completion-check phase: all planned subgoals executed (cursor == len(steps))
    router, client, planner, params = _setup([Decision(choice="ax_1", p_none=0.02, confidence=0.9, done=0.8)])
    params["plan"].cursor = len(params["plan"].steps)
    r = router.decide(**params)
    assert r.kind == "success" and r.source == "noul" and r.decision.done == 0.8


def test_early_noul_done_mid_plan_is_ignored_and_choice_executes():
    # regression: local 2B returned done=0.975 at step 4/8 and was wrongly accepted as SUCCESS
    plan = Plan(goal="订日程", steps=[PlanStep(1, "点击新建"), PlanStep(2, "输入标题"), PlanStep(3, "保存")],
                done_rule={"type": "all", "checks": [{"type": "app", "value": "com.apple.iCal"},
                                                      {"type": "text_visible", "value": "回学校"}]})
    plan.cursor = 1
    router, client, planner, params = _setup(
        [Decision(choice="ax_2", p_none=0.21, confidence=0.85, done=0.975)], plan=plan)
    r = router.decide(**params)
    assert r.kind == "choice" and r.source == "2b" and r.choice == "ax_2"
    assert "忽略" in r.reason and "done=0.97" in r.reason and "1/3" in r.reason


def test_normal_choice_passes_request_fields():
    router, client, planner, params = _setup([Decision(choice="ax_2", p_none=0.05, confidence=0.9, done=0.1)])
    r = router.decide(**params)
    assert r.kind == "choice" and r.source == "2b" and r.choice == "ax_2" and not r.consumed_fallback
    call = client.calls[0]
    assert call["instruction"] == "点击搜索"
    assert call["done_question"] == "当前界面是否已满足：窗口标题包含「结果」？"
    assert call["state"] == {"app": "com.apple.finder", "window": "首页", "step": 2}
    assert call["image"].startswith("data:image/png;base64,")
    assert planner.pick_calls == []


def test_done_question_defaults_to_goal_when_no_rule():
    router, client, planner, params = _setup([Decision(choice="ax_1", confidence=0.9, p_none=0.0, done=0.0)])
    params["plan"] = Plan(goal="给张三发消息", steps=[PlanStep(1, "点击搜索")], done_rule={})
    r = router.decide(**params)
    assert r.kind == "choice"
    assert "给张三发消息" in client.calls[0]["done_question"]


def test_none_or_high_p_none_or_low_conf_goes_to_llm_pick():
    for d in (
        Decision(choice="none", p_none=0.99, confidence=0.01),
        Decision(choice="ax_1", p_none=0.6, confidence=0.9),
        Decision(choice="ax_1", p_none=0.05, confidence=0.3),
    ):
        planner = FakePlanner(pick=PickResult(action="pick", choice="ax_2", reason="LLM 兜底"))
        router, client, planner, params = _setup([d], planner=planner)
        r = router.decide(**params)
        assert r.kind == "choice" and r.source == "llm_pick" and r.choice == "ax_2"
        assert r.consumed_fallback is True
        assert len(planner.pick_calls) == 1
        pk = planner.pick_calls[0]
        assert pk["task"] == "给张三发消息" and pk["step"] == "点击搜索" and "ax_1" in pk["cand_ids"]
        assert pk["reason"]  # human readable 2B abstain reason
        assert len(client.calls) == 1  # no dual question for clear abstain


def test_invalid_choice_from_service_is_treated_as_abstain():
    planner = FakePlanner(pick=PickResult(action="pick", choice="ax_2", reason="ok"))
    router, client, planner, params = _setup([Decision(choice="ax_99", p_none=0.0, confidence=0.99)], planner=planner)
    r = router.decide(**params)
    assert r.source == "llm_pick" and "无效候选" in planner.pick_calls[0]["reason"]


def test_fallback_without_planner_or_budget_fails():
    router, client, planner, params = _setup([Decision(choice="none", p_none=0.99)], planner=FakePlanner(available=False))
    r = router.decide(**params)
    assert r.kind == "failed" and r.source == "no_planner" and "LLM 未配置" in r.reason

    planner2 = FakePlanner()
    router, client, planner2, params = _setup([Decision(choice="none", p_none=0.99)], planner=planner2, fallback_used=3)
    r2 = router.decide(**params)
    assert r2.kind == "failed" and r2.source == "fallback_exhausted" and "3/3" in r2.reason
    assert planner2.pick_calls == []


def test_gray_zone_dual_question_agreement():
    def second(cands):
        # answer with the *new* id that maps to fingerprint fp1
        cid = next(c.id for c in cands if c.fingerprint == "fp1")
        return Decision(choice=cid, p_none=0.02, confidence=0.9, done=0.0)

    router, client, planner, params = _setup([
        Decision(choice="ax_1", p_none=0.02, confidence=0.60, done=0.0), second,
    ])
    r = router.decide(**params)
    assert r.kind == "choice" and r.source == "2b_dual" and r.choice == "ax_1"
    assert len(client.calls) == 2
    assert client.calls[0]["fps"] != client.calls[1]["fps"]  # candidates were reordered / renumbered
    assert set(client.calls[0]["fps"]) == set(client.calls[1]["fps"]) == {"fp1", "fp2"}
    assert planner.pick_calls == []


def test_high_risk_step_triggers_dual_even_with_high_confidence():
    def second(cands):
        return Decision(choice=next(c.id for c in cands if c.fingerprint == "fp1"), confidence=0.99, p_none=0.0, done=0.0)

    router, client, planner, params = _setup([Decision(choice="ax_1", p_none=0.0, confidence=0.99, done=0.0), second], high_risk=True)
    r = router.decide(**params)
    assert r.kind == "choice" and r.source == "2b_dual" and len(client.calls) == 2


def test_dual_disagreement_falls_back():
    def second(cands):
        return Decision(choice=next(c.id for c in cands if c.fingerprint == "fp2"), confidence=0.9, p_none=0.0, done=0.0)

    planner = FakePlanner(pick=PickResult(action="pick", choice="ax_2", reason="LLM 决定"))
    router, client, planner, params = _setup([Decision(choice="ax_1", p_none=0.02, confidence=0.6), second], planner=planner)
    r = router.decide(**params)
    assert r.kind == "choice" and r.source == "llm_pick" and r.choice == "ax_2" and r.consumed_fallback
    assert "双问不一致" in planner.pick_calls[0]["reason"]


def test_dual_second_call_error_falls_back_and_counts_failure():
    router, client, planner, params = _setup([
        Decision(choice="ax_1", p_none=0.02, confidence=0.6), Decision(error="boom"),
    ], planner=FakePlanner(pick=PickResult(action="pick", choice="ax_1", reason="ok")))
    r = router.decide(**params)
    assert r.kind == "choice" and r.source == "llm_pick"
    assert len(router._failures) == 1 and not router.circuit_open()


def test_service_errors_open_circuit():
    router, client, planner, params = _setup([Decision(error="down")] * 5)
    r1 = router.decide(**params)
    r2 = router.decide(**params)
    assert r1.kind == "paused" and r1.source == "2b_error" and r1.decision.error == "down"
    assert r2.kind == "paused" and len(client.calls) == 2 and router.circuit_open() is False
    r3 = router.decide(**params)
    assert r3.kind == "paused" and r3.source == "2b_error" and len(client.calls) == 3
    assert router.circuit_open() is True
    r4 = router.decide(**params)
    assert r4.kind == "paused" and r4.source == "circuit_open"
    assert len(client.calls) == 3  # circuit open: no further 2B request


def test_success_without_any_2b_call_when_circuit_open_and_rule_done():
    router, client, planner, params = _setup([Decision(error="down")] * 3)
    router.decide(**params)
    router.decide(**params)
    router.decide(**params)
    assert router.circuit_open()
    params["rule_done"] = True
    r = router.decide(**params)
    assert r.kind == "success" and r.source == "rule"


def test_abstain_replan_fallback():
    new_plan = Plan(goal="给张三发消息", steps=[PlanStep(1, "先点击左下角搜索图标")], version=1, source="llm_replan")
    planner = FakePlanner(pick=PickResult(action="replan", reason="候选缺失"), replan=new_plan)
    router, client, planner, params = _setup([Decision(choice="none", p_none=0.99)], planner=planner)
    r = router.decide(**params)
    assert r.kind == "replan" and r.plan is new_plan and r.plan.version == 1 and r.consumed_fallback
    assert len(planner.replan_calls) == 1 and "none" in planner.replan_calls[0]["failure_reason"] or "2B" in planner.replan_calls[0]["failure_reason"]


def test_abstain_abort_and_replan_failure():
    planner = FakePlanner(pick=PickResult(action="abort", reason="需要人工"))
    router, client, planner, params = _setup([Decision(choice="none", p_none=0.99)], planner=planner)
    r = router.decide(**params)
    assert r.kind == "failed" and r.source == "llm_abort" and "需要人工" in r.reason

    planner2 = FakePlanner(pick=PickResult(action="replan", reason="重规划"), replan=None)
    router, client, planner2, params = _setup([Decision(choice="none", p_none=0.99)], planner=planner2)
    r2 = router.decide(**params)
    assert r2.kind == "failed" and r2.source == "llm_replan_failed"


def test_llm_pick_none_returns_failed():
    planner = FakePlanner(pick=lambda cands: None)
    router, client, planner, params = _setup([Decision(choice="none", p_none=0.99)], planner=planner)
    r = router.decide(**params)
    assert r.kind == "failed" and r.source == "llm_error"


def test_successful_call_resets_consecutive_failure_streak():
    router, client, planner, params = _setup([
        Decision(error="e1"), Decision(choice="ax_1", p_none=0.02, confidence=0.9, done=0.0),
        Decision(error="e2"), Decision(error="e3"),
    ])
    assert router.decide(**params).kind == "paused"
    r_ok = router.decide(**params)
    assert r_ok.kind == "choice" and len(router._failures) == 0  # success resets the streak
    assert router.decide(**params).kind == "paused"
    assert router.decide(**params).kind == "paused"
    assert router.circuit_open() is False and len(router._failures) == 2
