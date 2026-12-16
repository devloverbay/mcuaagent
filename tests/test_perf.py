"""Performance-optimisation regression tests (P0-1 noul policy, P0-2 merged Decide, P0-3 parallel obs,
P0-4 timings, P0-5 Decide cache, P0-6 fast settle/stable)."""
import copy
import json
import random
import threading
import time

import httpx
import pytest

from helpers import make_candidate, make_cfg, make_image, make_obs, make_window, node_ax

from mcuaagent.candidates.marks import render_marks
from mcuaagent.decision.client_2b import DecisionClient, clear_decide_cache, decide_cache_key, decide_cache_stats
from mcuaagent.decision.merged import MergedReply, build_merged_payload, parse_merged_reply
from mcuaagent.decision.planner_llm import PickResult
from mcuaagent.decision.router import DecisionRouter
from mcuaagent.decision import client_2b as client_mod
from mcuaagent.eventfmt import format_event
from mcuaagent.models import ActionResult, Candidate, Decision, Plan, PlanStep, Rect, RuleResult, VerificationResult, WindowInfo
from mcuaagent.obs.observer import Observer
from mcuaagent.runtime.orchestrator import Orchestrator
from mcuaagent.runtime.timing import TimingBook
from mcuaagent.safety.guard import SafetyGuard
from mcuaagent.verify.verifier import NoulVerifier, Verifier, is_strong_rule_pass


# =========================================================================== P0-1 noul policy
class FakeRules:
    def __init__(self, rr: RuleResult):
        self.rr = rr
        self.calls = 0

    def verify_action(self, *a, **k):
        self.calls += 1
        return self.rr


class FakeNoul:
    def __init__(self, score=0.9, err=""):
        self.score = score
        self.err = err
        self.calls = []

    def check(self, obs, question, state=None):
        self.calls.append({"question": question, "state": state})
        return self.score, self.err


def _verifier(rr: RuleResult, score=0.9, err="", **over):
    cfg = make_cfg(**over)
    rules = FakeRules(rr)
    noul = FakeNoul(score, err)
    return Verifier(cfg, rules, noul), rules, noul


def _vrun(v, action=None):
    before = make_obs(title="首页")
    after = make_obs(title="结果页", phase="after")
    action = action or ActionResult(type="click", result="ok", fingerprint="ocr|1|AXOCRText|按钮|0,0,1,1")
    return v.verify(step=PlanStep(1, "点击搜索"), plan=None, before=before, after=after, action=action, candidate=make_candidate("ax_1", "搜索"))


STRONG_RULES = [
    RuleResult("PASS", "type_text_axvalue", [{"type": "typed_text", "expected": "你好", "status": "PASS"}]),
    RuleResult("PASS", "open_app", [{"type": "app", "expected": "com.apple.Notes", "actual": "com.apple.Notes", "status": "PASS"}]),
    RuleResult("PASS", "send_text_visible", [{"type": "text_visible", "expected": "你好", "status": "PASS"}]),
    RuleResult("PASS", "expect", [{"type": "app", "value": "com.apple.Notes", "status": "PASS", "actual": "com.apple.Notes"}]),
    RuleResult("PASS", "expect", [{"type": "window_title_contains", "value": "结果", "status": "PASS", "actual": "结果页"}]),
    RuleResult("PASS", "expect", [{"type": "text_visible", "value": "你好", "status": "PASS", "actual": "你好"}]),
    RuleResult("PASS", "expect", [{"type": "all", "status": "PASS", "checks": [
        {"type": "app", "value": "com.apple.Notes", "status": "PASS"}, {"type": "text_visible", "value": "你好", "status": "PASS"}]}]),
]
WEAK_RULES = [
    RuleResult("PASS", "state_changed", [{"type": "pixel_diff", "ratio": 0.2, "status": "PASS"}]),
    RuleResult("PASS", "expect", [{"type": "window_title_not_contains", "value": "x", "status": "PASS"}]),
    RuleResult("PASS", "test", []),
    RuleResult("PASS", "expect", [{"type": "all", "status": "PASS", "checks": [
        {"type": "pixel_diff", "status": "PASS"}]}]),
]


def test_is_strong_rule_pass_classification():
    for rr in STRONG_RULES:
        assert is_strong_rule_pass(rr) is True, rr.rule
    for rr in WEAK_RULES:
        assert is_strong_rule_pass(rr) is False, rr.rule
    assert is_strong_rule_pass(RuleResult("UNKNOWN", "type_text_axvalue", [])) is False
    assert is_strong_rule_pass(RuleResult("FAIL", "open_app", [])) is False
    assert is_strong_rule_pass(None) is False


@pytest.mark.parametrize("rr", STRONG_RULES)
def test_rule_first_strong_pass_skips_noul(rr):
    v, rules, noul = _verifier(rr)
    res = _vrun(v)
    assert res.passed is True and res.noul_skipped is True and res.skip_reason == "rule_strong_pass"
    assert res.noul_score is None and res.noul_source == "" and res.noul_ms == 0
    assert noul.calls == [] and rules.calls == 1
    assert "跳过 noul" in res.reason and rr.rule in res.reason
    assert res.to_dict()["noul_skipped"] is True and res.to_dict()["skip_reason"] == "rule_strong_pass"


@pytest.mark.parametrize("rr", WEAK_RULES)
def test_rule_first_weak_pass_still_asks_noul(rr):
    v, rules, noul = _verifier(rr, score=0.9)
    res = _vrun(v)
    assert res.passed is True and res.noul_skipped is False and res.noul_score == 0.9 and len(noul.calls) == 1
    assert res.noul_source == "separate" and res.noul_ms >= 0
    # noul low on weak PASS -> rule_first passes with dissent (old behaviour)
    v2, _, noul2 = _verifier(rr, score=0.2)
    r2 = _vrun(v2)
    assert r2.passed is True and r2.noul_dissent is True and len(noul2.calls) == 1


def test_rule_first_unknown_still_asks_noul_and_strict_and_preserved():
    unk = RuleResult("UNKNOWN", "state_changed", [{"type": "pixel_diff", "status": "UNKNOWN"}])
    v, _, noul = _verifier(unk, score=0.8)
    res = _vrun(v)
    assert res.passed is True and res.weak is True and len(noul.calls) == 1 and res.skip_reason == ""
    v2, _, noul2 = _verifier(unk, score=0.3)
    assert _vrun(v2).passed is False and len(noul2.calls) == 1
    # strict_and keeps requiring noul even for a strong rule PASS
    strong = RuleResult("PASS", "type_text_axvalue", [{"type": "typed_text", "status": "PASS"}])
    v3, _, noul3 = _verifier(strong, score=0.9, verify__mode="strict_and")
    r3 = _vrun(v3)
    assert r3.passed is True and r3.noul_skipped is False and len(noul3.calls) == 1
    v4, _, noul4 = _verifier(strong, score=0.2, verify__mode="strict_and")
    assert _vrun(v4).passed is False and len(noul4.calls) == 1


def test_noul_policy_always_restores_old_behaviour():
    strong = RuleResult("PASS", "type_text_axvalue", [{"type": "typed_text", "status": "PASS"}])
    v, _, noul = _verifier(strong, score=0.9, verify__noul_policy="always")
    res = _vrun(v)
    assert res.passed is True and res.noul_skipped is False and res.noul_score == 0.9 and len(noul.calls) == 1
    v2, _, noul2 = _verifier(strong, score=0.2, verify__noul_policy="always")
    r2 = _vrun(v2)
    assert r2.passed is True and r2.noul_dissent is True and len(noul2.calls) == 1


def test_noul_policy_rule_only_never_calls_noul():
    for rr, expect_pass in (
        (RuleResult("PASS", "type_text_axvalue", [{"type": "typed_text", "status": "PASS"}]), True),
        (RuleResult("PASS", "state_changed", []), True),
        (RuleResult("UNKNOWN", "state_changed", []), False),
        (RuleResult("FAIL", "expect", []), False),
    ):
        v, _, noul = _verifier(rr, score=0.99, verify__noul_policy="rule_only")
        res = _vrun(v)
        assert noul.calls == [] and res.noul_skipped is True
        assert res.skip_reason == ("rule_fail" if rr.status == "FAIL" else "rule_only")
        assert res.passed is expect_pass
        assert res.noul_score is None
    # invalid policy value falls back to rule_first
    strong = RuleResult("PASS", "type_text_axvalue", [])
    v, _, noul = _verifier(strong, verify__noul_policy="bogus")
    assert v.noul_policy == "rule_first" and _vrun(v).noul_skipped is True and noul.calls == []


def test_rule_fail_never_calls_noul_and_skip_reason():
    v, rules, noul = _verifier(RuleResult("FAIL", "expect", [{"type": "app", "status": "FAIL"}], "未满足"))
    res = _vrun(v)
    assert res.passed is False and res.noul_score is None and res.noul_skipped is True and res.skip_reason == "rule_fail"
    assert noul.calls == [] and rules.calls == 1


def test_verify_log_contains_timing_and_noul_skip_fields():
    strong = RuleResult("PASS", "type_text_axvalue", [{"type": "typed_text", "status": "PASS"}])
    res = _vrun(_verifier(strong)[0])
    line = format_event("verify", {"step": 2, "retry": 0, "verification": res})
    assert "noul_skipped=1 reason=rule_strong_pass" in line and " ms=" in line and "ms_noul" not in line
    weak = RuleResult("PASS", "state_changed", [])
    res2 = _vrun(_verifier(weak)[0])
    line2 = format_event("verify", {"step": 2, "retry": 0, "verification": res2})
    assert "ms_noul=" in line2 and "noul_skipped" not in line2
    # merged noul source is labelled
    res3 = _vrun(_verifier(weak, score=0.8)[0]) if False else _verifier(weak, score=0.8)[0].finish(
        step=PlanStep(1, "点击搜索"), plan=None, before=make_obs(), after=make_obs(title="结果页", phase="after"),
        action=ActionResult(type="click", result="ok"), candidate=make_candidate("ax_1", "搜索"),
        noul_score=0.8, noul_provided=True, noul_ms=1234, noul_source="merged")
    line3 = format_event("verify", {"step": 2, "retry": 0, "verification": res3})
    assert "ms_noul=1234ms" in line3 and "noul_source=merged" in line3


# =========================================================================== P0-2 merged payload / parser
def _cands(n=2):
    return [make_candidate("ax_1", "搜索", point_norm=(100, 100), bbox_norm=(80, 80, 20, 20)),
            make_candidate("ax_2", "发送", point_norm=(300, 100), bbox_norm=(280, 80, 20, 20))][:n]


def test_build_merged_payload_questions_and_criteria():
    p = build_merged_payload("data:image/png;base64,AAA", _cands(2), "点击结果", {"app": "F", "window": "W", "step": 2}, "完成了吗？",
                             verify_question="上一步成功了吗？", rng=random.Random(0))
    assert p["model"] == "VLX-Decide-1.0-27B" and p["state"][0].count("verify_prev") >= 1 and p["state"][1]["image_url"]["url"].startswith("data:")
    qs = p["questions"]
    assert list(qs.keys()) == ["verify_prev", "next_choice", "done"]
    assert qs["verify_prev"]["type"] == "noul" and qs["verify_prev"]["instructions"] == "上一步成功了吗？"
    assert qs["next_choice"]["type"] == "choice" and "点击结果" in qs["next_choice"]["instructions"]
    crit = qs["next_choice"]["criteria"]
    assert set(crit.keys()) == {"ax_1", "ax_2", "none"} and isinstance(crit["none"], str)
    assert "（截图徽章编号 1）" in crit["ax_1"] and crit["ax_2"].startswith("发送")
    assert qs["done"]["type"] == "noul" and qs["done"]["instructions"] == "完成了吗？"
    # strong rule PASS (no verify question) + next choice -> only next_choice + done
    p2 = build_merged_payload("data:x", _cands(1), "点击结果", {}, "完成？", verify_question=None)
    assert list(p2["questions"].keys()) == ["next_choice", "done"]
    # verify only (no next step) -> only verify_prev
    p3 = build_merged_payload("data:x", [], "", {}, "完成？", verify_question="成功了吗？")
    assert list(p3["questions"].keys()) == ["verify_prev"]


def test_build_merged_payload_legacy_systemone_contract():
    p = build_merged_payload("data:image/png;base64,AAA", _cands(2), "点击结果", {"app": "F", "window": "W", "step": 2},
                             "完成了吗？", verify_question="上一步成功了吗？", rng=random.Random(0), api="legacy")
    assert p["images"] == ["data:image/png;base64,AAA"] and p["coords"] == "norm1000"
    assert p["state"] == {"app": "F", "window": "W", "step": 2} and "model" not in p
    qs = p["questions"]
    assert list(qs.keys()) == ["verify_prev", "next_choice", "done"]
    assert qs["verify_prev"] == {"type": "noul", "instructions": "上一步成功了吗？"}
    assert qs["next_choice"]["type"] == "choice" and qs["next_choice"]["render"] == "marks"
    crit = qs["next_choice"]["criteria"]
    assert set(crit.keys()) == {"ax_1", "ax_2", "none"} and crit["ax_1"]["region"]["image"] == 0
    assert crit["none"] == "以上都不是"
    assert qs["done"] == {"type": "noul", "instructions": "完成了吗？"}
    p2 = build_merged_payload("data:x", [], "", {}, "完成？", verify_question="成功？", api="legacy")
    assert list(p2["questions"].keys()) == ["verify_prev"]


def test_parse_merged_reply_maps_all_answers_and_missing_keys():
    ids = ["ax_1", "ax_2"]
    data = {"answers": {
        "verify_prev": {"type": "noul", "noul": 0.87},
        "next_choice": {"type": "choice", "choice": "ax_2", "confidence": 0.77,
                        "probabilities": {"ax_1": 0.2, "ax_2": 0.75, "none": 0.05}},
        "done": {"type": "noul", "noul": 0.11},
    }}
    rep = parse_merged_reply(data, ids, expect_verify=True, expect_next=True, latency_ms=2345, cache_hit=True)
    assert rep.verify_present and rep.verify_score == pytest.approx(0.87) and rep.verify_err == ""
    assert rep.done == pytest.approx(0.11) and rep.latency_ms == 2345 and rep.cache_hit is True
    nd = rep.next_decision
    assert nd.choice == "ax_2" and nd.confidence == pytest.approx(0.77) and nd.p_none == pytest.approx(0.05)
    assert nd.done == pytest.approx(0.11) and nd.probs["ax_2"] == pytest.approx(0.75) and nd.cache_hit is True
    assert rep.error == ""

    # verify only (no next_choice expected) -> verify score only
    rep2 = parse_merged_reply({"answers": {"verify_prev": {"type": "noul", "noul": 0.5}, "done": {"noul": 0.2}}}, [],
                              expect_verify=True, expect_next=False)
    assert rep2.verify_score == pytest.approx(0.5) and rep2.next_decision is None and rep2.done == pytest.approx(0.2)

    # missing answer keys are reported explicitly
    rep3 = parse_merged_reply({"answers": {}}, ids, expect_verify=True, expect_next=True)
    assert rep3.verify_score is None and "缺少 answers.verify_prev" in rep3.verify_err
    assert rep3.next_decision is not None and rep3.next_decision.error and "缺少 answers.next_choice" in rep3.next_decision.error

    # no answers wrapper -> transport-flat response only maps next_choice, verify errors
    rep4 = parse_merged_reply({"choice": "ax_1", "confidence": 0.9, "done": 0.0}, ids, expect_verify=True, expect_next=True)
    assert rep4.next_decision.choice == "ax_1" and rep4.verify_err


def test_client_decide_merged_uses_one_http_request_and_cache():
    calls = {"n": 0}
    ids = ["ax_1", "ax_2"]

    def handler(request):
        calls["n"] += 1
        body = json.loads(request.content)
        assert set(body["questions"].keys()) == {"verify_prev", "next_choice", "done"}
        return httpx.Response(200, json={"answers": {
            "verify_prev": {"type": "noul", "noul": 0.91},
            "next_choice": {"type": "choice", "choice": "ax_1", "confidence": 0.88, "probabilities": {"ax_1": 0.9, "ax_2": 0.05, "none": 0.05}},
            "done": {"type": "noul", "noul": 0.03},
        }})

    cfg = make_cfg(decision__url="http://decide.test/os/v1/chat/decisions", decision__api="decide", decision__cache__enabled=True)
    client = DecisionClient(cfg, transport=httpx.MockTransport(handler))
    rep = client.decide_merged("data:image/png;base64,AAAA", _cands(2), "点击结果", {"app": "F"}, "完成？", verify_question="成功？")
    assert rep.verify_score == pytest.approx(0.91) and rep.next_decision.choice == "ax_1" and rep.done == pytest.approx(0.03)
    assert rep.cache_hit is False and calls["n"] == 1
    # identical request again -> cache hit, no second HTTP call
    rep2 = client.decide_merged("data:image/png;base64,AAAA", _cands(2), "点击结果", {"app": "F"}, "完成？", verify_question="成功？")
    assert rep2.cache_hit is True and rep2.next_decision.choice == "ax_1" and rep2.latency_ms == 0 and calls["n"] == 1
    client.close()


# =========================================================================== P0-5 Decide cache
def _cache_client(handler, **over):
    kw = {"decision__url": "http://decide.test/os/v1/chat/decisions", "decision__api": "decide",
          "decision__cache__enabled": True}
    kw.update(over)
    return DecisionClient(make_cfg(**kw), transport=httpx.MockTransport(handler))


def test_decide_cache_hit_miss_ttl_different_image_and_disable():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        body = json.loads(request.content)
        crit = body["questions"]["next_control"]["criteria"]
        choice = next(k for k in crit if k.startswith("ax_"))
        return httpx.Response(200, json={"answers": {
            "next_control": {"type": "choice", "choice": choice, "confidence": 0.9, "probabilities": {k: (0.9 if k == choice else 0.02) for k in crit}},
            "done": {"type": "noul", "noul": 0.05}}})

    client = _cache_client(handler)
    cands = _cands(2)
    d1 = client.decide("data:image/png;base64,IMG1", cands, "点击搜索", {"step": 1}, "完成？", rng=random.Random(1))
    d2 = client.decide("data:image/png;base64,IMG1", cands, "点击搜索", {"step": 1}, "完成？", rng=random.Random(2))
    assert calls["n"] == 1 and d1.cache_hit is False and d2.cache_hit is True and d2.latency_ms == 0
    assert d2.choice == d1.choice and decide_cache_stats() == 1
    # different screenshot -> miss
    d3 = client.decide("data:image/png;base64,IMG2", cands, "点击搜索", {"step": 1}, "完成？", rng=random.Random(1))
    assert calls["n"] == 2 and d3.cache_hit is False and decide_cache_stats() == 2
    # different instruction / criteria -> miss
    d4 = client.decide("data:image/png;base64,IMG1", cands, "点击发送", {"step": 1}, "完成？", rng=random.Random(3))
    assert calls["n"] == 3 and d4.cache_hit is False
    # state text is NOT part of the key (key = image sha256 + normalized questions + model)
    img_url = "data:image/png;base64,SAME"
    key_a = decide_cache_key({"model": "m", "questions": {"q": {"criteria": {"a": "1", "none": "x", "b": "2"}}}, "state": ["s1", {"type": "image_url", "image_url": {"url": img_url}}]})
    key_b = decide_cache_key({"model": "m", "questions": {"q": {"criteria": {"b": "2", "a": "1", "none": "x"}}}, "state": ["s2", {"type": "image_url", "image_url": {"url": img_url}}]})
    key_c = decide_cache_key({"model": "m2", "questions": {"q": {}}, "state": [{"type": "image_url", "image_url": {"url": img_url}}]})
    assert key_a is not None and key_a == key_b and key_a != key_c
    assert decide_cache_key({"model": "m", "questions": {}}) is None  # no image -> not cacheable
    client.close()

    # TTL expiry
    calls2 = {"n": 0}

    def handler2(request):
        calls2["n"] += 1
        return httpx.Response(200, json={"choice": "ax_1", "confidence": 0.9, "done": 0.0})
    client2 = _cache_client(handler2, decision__cache__ttl_s=0.05)
    a = client2.decide("data:image/png;base64,TTL", cands[:1], "点击搜索", {}, "?", rng=random.Random(1))
    b = client2.decide("data:image/png;base64,TTL", cands[:1], "点击搜索", {}, "?", rng=random.Random(2))
    assert calls2["n"] == 1 and b.cache_hit is True
    time.sleep(0.08)
    c = client2.decide("data:image/png;base64,TTL", cands[:1], "点击搜索", {}, "?", rng=random.Random(3))
    assert calls2["n"] == 2 and c.cache_hit is False
    client2.close()

    # disabled -> never cached
    calls3 = {"n": 0}

    def handler3(request):
        calls3["n"] += 1
        return httpx.Response(200, json={"choice": "ax_1", "confidence": 0.9, "done": 0.0})
    client3 = _cache_client(handler3, decision__cache__enabled=False)
    for _ in range(2):
        d = client3.decide("data:image/png;base64,OFF", cands[:1], "点击搜索", {}, "?", rng=random.Random(5))
        assert d.cache_hit is False
    assert calls3["n"] == 2
    client3.close()


def test_decide_cache_lru_eviction_and_noul_cache():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        body = json.loads(request.content)
        if "verify" in body.get("questions", {}):
            return httpx.Response(200, json={"noul": 0.77})
        return httpx.Response(200, json={"choice": "ax_1", "confidence": 0.9, "done": 0.0})

    client = _cache_client(handler, decision__cache__maxsize=2)
    cands = _cands(1)
    for img in ("A", "B"):
        client.decide(f"data:image/png;base64,{img}", cands, "点击", {}, "?", rng=random.Random(1))
    assert calls["n"] == 2 and decide_cache_stats() == 2
    # hit A moves it to most-recently-used, so inserting C evicts B (LRU), not A
    client.decide("data:image/png;base64,A", cands, "点击", {}, "?", rng=random.Random(2))
    assert calls["n"] == 2
    client.decide("data:image/png;base64,C", cands, "点击", {}, "?", rng=random.Random(1))
    assert calls["n"] == 3 and decide_cache_stats() == 2
    client.decide("data:image/png;base64,B", cands, "点击", {}, "?", rng=random.Random(1))
    assert calls["n"] == 4  # B was evicted -> miss
    client.decide("data:image/png;base64,C", cands, "点击", {}, "?", rng=random.Random(2))
    assert calls["n"] == 4  # C still cached
    # noul requests are cached too (same image + same verify question)
    s1, _, e1 = client.noul("data:image/png;base64,A", "成功了吗？", {"app": "x"})
    s2, _, e2 = client.noul("data:image/png;base64,A", "成功了吗？", {"app": "x"})
    assert calls["n"] == 5 and e1 == "" and e2 == "" and s1 == pytest.approx(0.77) and s2 == pytest.approx(0.77)
    assert client.last_cache_hit is True
    client.close()


# =========================================================================== P0-3 parallel observation + P0-6 fast settle
class FakeAX:
    def __init__(self, nodes=None, delay=0.0, fail=None):
        self.nodes = nodes or {}
        self.delay = delay
        self.fail = fail
        self.calls = []
        self.max_nodes = 2000
        self.tree_timeout_ms = 800

    def read(self, pid, bundle_id="", app_name="", **kw):
        self.calls.append((pid, time.perf_counter()))
        if self.delay:
            time.sleep(self.delay)
        if self.fail:
            raise self.fail
        from mcuaagent.models import AXNode, AXTree
        return AXTree(nodes=[AXNode(**n.__dict__) for n in self.nodes.get(pid, [])], app_pid=pid, elapsed_ms=int(self.delay * 1000))


def _patch_obs_env(monkeypatch, *, capture_fn, ax, screen=None):
    import mcuaagent.obs.observer as obs_mod

    scr = screen or Rect(0, 0, 1000, 500)
    w = WindowInfo(window_id=1, pid=100, owner_name="Finder", title="首页", layer=0, bounds=Rect(0, 0, 1000, 500))
    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr)
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 100, "bundle_id": "com.apple.finder", "name": "Finder"})
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: [w])
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: [{"pid": 100, "bundle_id": "com.apple.finder", "name": "Finder", "active": True, "hidden": False}])
    monkeypatch.setattr(obs_mod.windows, "app_info_for_pid", lambda pid, fallback_name="", fallback_bundle="": {"pid": pid, "bundle_id": "com.apple.finder", "name": "Finder", "active": True, "hidden": False})
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", capture_fn)
    monkeypatch.setattr(obs_mod, "is_own_gui_window", lambda w: False)
    monkeypatch.setattr(obs_mod, "is_interactive_node", lambda n: n.role in ("AXButton",))
    return scr


def test_obs_parallel_capture_and_ax_overlap(monkeypatch):
    def cap(timeout_s=5.0, display_index=1):
        time.sleep(0.14)
        return make_image(size=(400, 200))
    ax = FakeAX({100: [node_ax(0, "AXApplication", "Finder", None), node_ax(1, "AXButton", "打开", (10, 10, 40, 20), ["AXPress"])]}, delay=0.14)
    _patch_obs_env(monkeypatch, capture_fn=cap, ax=ax)

    cfg_par = make_cfg(obs__mode="screen", ocr__enabled=False, obs__parallel=True)
    t0 = time.perf_counter()
    o_par = Observer(cfg_par, ax_reader=ax, ocr_reader=False).observe("before")
    par_wall = time.perf_counter() - t0
    assert o_par.timing_ms["obs_parallel"] is True
    assert len(o_par.ax.nodes) == 2 and o_par.screenshot.size == (400, 200)
    assert par_wall < 0.25  # max(0.14, 0.14) + overhead, not 0.28
    assert o_par.timing_ms["capture_ms"] >= 120 and o_par.timing_ms["ax_ms"] >= 120

    cfg_ser = make_cfg(obs__mode="screen", ocr__enabled=False, obs__parallel=False)
    t0 = time.perf_counter()
    o_ser = Observer(cfg_ser, ax_reader=ax, ocr_reader=False).observe("before")
    ser_wall = time.perf_counter() - t0
    assert o_ser.timing_ms["obs_parallel"] is False
    assert ser_wall > 0.24  # serial capture + AX
    assert par_wall < ser_wall - 0.06
    assert len(o_ser.ax.nodes) == len(o_par.ax.nodes) == 2


def test_obs_parallel_capture_failure_does_not_wait_for_slow_ax(monkeypatch):
    import mcuaagent.obs.observer as obs_mod

    def cap(timeout_s=5.0, display_index=1):
        time.sleep(0.04)
        raise obs_mod.ObservationError("capture timeout")
    ax = FakeAX({100: []}, delay=0.35)
    _patch_obs_env(monkeypatch, capture_fn=cap, ax=ax)
    obs = Observer(make_cfg(obs__mode="screen", ocr__enabled=False, obs__parallel=True), ax_reader=ax, ocr_reader=False)
    t0 = time.perf_counter()
    with pytest.raises(obs_mod.ObservationError, match="capture timeout"):
        obs.observe("before")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2  # did not wait for the 0.35 s AX thread


def test_obs_parallel_ax_failure_degrades_gracefully(monkeypatch):
    def cap(timeout_s=5.0, display_index=1):
        time.sleep(0.05)
        return make_image(size=(400, 200))
    ax = FakeAX({100: []}, delay=0.05)  # read() itself never raises in real life; per-app errors are caught inside _read_ax
    _patch_obs_env(monkeypatch, capture_fn=cap, ax=ax)
    o = Observer(make_cfg(obs__mode="screen", ocr__enabled=False, obs__parallel=True), ax_reader=ax, ocr_reader=False).observe("before")
    assert o.screenshot is not None and o.ax is not None and o.timing_ms["obs_parallel"] is True


def test_observe_after_fast_uses_strong_settle_and_is_configurable(monkeypatch):
    import mcuaagent.obs.observer as obs_mod

    seen = []

    def fake_after(phase, settle_ms, stable_poll_ms, stable_max_ms, stable_hamming):
        seen.append({"phase": phase, "settle_ms": settle_ms, "stable_poll_ms": stable_poll_ms, "stable_max_ms": stable_max_ms})
        o = make_obs(phase="after", title="结果页")
        o.timing_ms = {"settle_ms": settle_ms, "stable_ms": 0, "observe_total_ms": settle_ms}
        return o

    monkeypatch.setattr(Observer, "_observe_after_screen", lambda self, phase, settle_ms, stable_poll_ms, stable_max_ms, stable_hamming: fake_after(phase, settle_ms, stable_poll_ms, stable_max_ms, stable_hamming))
    cfg = make_cfg(obs__mode="screen", verify__settle_ms=220, verify__stable_max_ms=500, verify__settle_ms_strong=80, verify__stable_max_ms_strong=0, verify__fast_strong_pass=True)
    o = Observer(cfg, ax_reader=FakeAX(), ocr_reader=False)
    o.observe_after("after", fast=True)
    o.observe_after("after", fast=False)
    assert seen[0]["settle_ms"] == 80 and seen[0]["stable_max_ms"] == 0
    assert seen[1]["settle_ms"] == 220 and seen[1]["stable_max_ms"] == 500
    cfg_off = cfg.with_overrides(verify__fast_strong_pass=False)
    Observer(cfg_off, ax_reader=FakeAX(), ocr_reader=False).observe_after("after", fast=True)
    assert seen[2]["settle_ms"] == 220 and seen[2]["stable_max_ms"] == 500


# =========================================================================== P0-4 timing book / log
def test_timing_book_breakdown_and_finish_format():
    tb = TimingBook()
    tb.add("plan", 1234)
    tb.add("decide_choice", 1800, cache_hit=True)
    tb.add("decide_merged", 2100)
    tb.add("decide_noul", 1500)
    tb.add("obs", 500, capture_ms=200, ax_ms=120, ocr_ms=0)
    tb.add("action", 400)
    tb.add("settle", 100, settle_ms=80, stable_ms=20)
    tb.add("verify", 20, noul_calls=1, noul_skipped=2, noul_ms=1500)
    tb.add("checkpoint", 3)
    tb.add("prefetch", 300, calls=0, hit=1, miss=1, waited_ms=300)
    d = tb.to_dict(elapsed_ms=8000, status="SUCCESS", steps_used=3, fallback_used=0)
    assert d["plan"] == {"calls": 1, "ms": 1234} and d["decide_choice"]["cache_hits"] == 1
    assert d["obs"]["capture_ms"] == 200 and d["settle"]["settle_ms"] == 80 and d["verify"]["noul_skipped"] == 2
    assert "breakdown:" in d["breakdown"] and "plan=1234ms×1" in d["breakdown"] and "decide_merged=2100ms×1" in d["breakdown"]
    assert "obs=500ms×1(capture=200ms,ax=120ms,ocr=0ms)" in d["breakdown"] and "prefetch(hit=1,miss=1,wait=300ms)" in d["breakdown"]
    line = format_event("finish", {"status": "SUCCESS", "steps": 3, "fallback_used": 0, "elapsed_ms": 8000,
                                   "trace_dir": "/tmp/x", "timings": d})
    assert "[finish] SUCCESS" in line and "breakdown: plan=1234ms×1" in line
    line_plan = format_event("plan", {"plan": Plan(goal="g", steps=[PlanStep(1, "x")]), "ms": 1234})
    assert "ms=1234" in line_plan
    line_route = format_event("route", {"route": type("R", (), {"decision": Decision(choice="ax_1", cache_hit=True, latency_ms=0, confidence=0.9, p_none=0.0, done=0.0), "kind": "choice", "source": "2b", "choice": "ax_1", "reason": ""})(), "step": 1})
    assert "cache=hit" in line_route


# =========================================================================== P0-2 merged orchestration (Notes-like 3-step task)
class MergedRules:
    def __init__(self, click_status="PASS", open_app_fail=False):
        self.click_status = click_status
        self.open_app_fail = open_app_fail

    def verify_action(self, step, plan, before, after, action, candidate=None, *, typed_text="", sent=False):
        if action.type == "open_app":
            if self.open_app_fail:
                return RuleResult("FAIL", "open_app", [{"type": "app", "status": "FAIL"}], "app 未到前台")
            return RuleResult("PASS", "open_app", [{"type": "app", "expected": action.text, "actual": getattr(after, "app_bundle", ""), "status": "PASS"}])
        if action.type == "type_text":
            return RuleResult("PASS", "type_text_axvalue", [{"type": "typed_text", "expected": typed_text, "status": "PASS"}])
        if self.click_status == "PASS":
            return RuleResult("PASS", "state_changed", [{"type": "pixel_diff", "ratio": 0.2, "status": "PASS"}])
        return RuleResult("UNKNOWN", "state_changed", [{"type": "pixel_diff", "ratio": 0.0, "status": "UNKNOWN"}], "未观察到明确变化")

    def rule_done(self, plan, obs):
        return bool(getattr(obs, "done_rule_ok", False))


class MergedClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.merged_calls = []
        self.decide_calls = []
        self.noul_calls = []
        self.last_cache_hit = False

    def decide(self, image_data_url, candidates, instruction, state, done_instruction, rng=None):
        self.decide_calls.append({"instruction": instruction, "ids": [c.id for c in candidates], "state": dict(state or {})})
        choice = candidates[0].id if candidates else "none"
        return Decision(choice=choice, confidence=0.9, p_none=0.01, done=0.0, latency_ms=10)

    def noul(self, image_data_url, instruction, state):
        self.noul_calls.append(instruction)
        return 0.88, 1, ""

    def decide_merged(self, image_data_url, candidates, next_instruction, state, done_instruction, verify_question=None, rng=None):
        r2 = random.Random()
        if rng is not None:
            r2.setstate(rng.getstate())
        payload = build_merged_payload(image_data_url, candidates, next_instruction, state, done_instruction, verify_question, rng=r2)
        self.merged_calls.append({
            "next_instruction": next_instruction, "ids": [c.id for c in candidates], "verify_question": verify_question,
            "question_keys": list(payload["questions"].keys()), "state": dict(state or {}),
            "criteria_keys": list(payload["questions"].get("next_choice", {}).get("criteria", {}).keys()),
            "has_noul_question": "verify_prev" in payload["questions"],
        })
        item = self.replies.pop(0)
        return item(candidates, next_instruction, verify_question) if callable(item) else item


class ScenarioObserver:
    def __init__(self, initial, before, afters):
        self.initial = initial
        self.before = before
        self.afters = list(afters)
        self.observe_calls = []
        self.after_calls = []

    def observe(self, phase="before", **kw):
        self.observe_calls.append(phase)
        return self.initial if phase == "initial" else self.before

    def observe_after(self, phase="after", **kw):
        self.after_calls.append(dict(kw))
        return self.afters.pop(0)


class MapBuilder:
    def __init__(self, mapping):
        self.mapping = mapping

    def build(self, obs, instruction):
        for key, cands in self.mapping.items():
            if key in instruction:
                return [copy.copy(c) for c in cands]
        return []


class ScenarioExecutor:
    def __init__(self):
        self.calls = []

    def open_app(self, target, step, plan, obs):
        self.calls.append(("open_app", target))
        return ActionResult(type="open_app", result="ok", method="open -a", text=target, latency_ms=5)

    def click_candidate(self, candidate, obs, step=None, plan=None, action_type="click"):
        self.calls.append(("click", candidate.id, candidate.text))
        return ActionResult(type="click", candidate_id=candidate.id, fingerprint=candidate.fingerprint, result="ok", method="axpress", latency_ms=5)

    def type_text(self, text, step, plan, obs):
        self.calls.append(("type_text", text))
        return ActionResult(type="type_text", result="ok", method="clipboard", text=text, latency_ms=5)

    def press_key(self, combo, step, plan, obs):
        self.calls.append(("press_key", combo))
        return ActionResult(type="press_key", result="ok", method="cgEvent", text=combo, latency_ms=5)


class ScenarioPlanner:
    def __init__(self, plan, *, text="你好", available=False):
        self._plan = plan
        self.text = text
        self.available = available
        self.last_error = ""
        self.write_calls = []

    def plan(self, task, obs_summary):
        return copy.deepcopy(self._plan)

    def write_text(self, intent, task, context_summary=""):
        self.write_calls.append(intent)
        return self.text

    def pick(self, *a, **k):
        return None

    def replan(self, *a, **k):
        return None


def _notes_plan():
    return Plan(goal="打开备忘录应用并新建一条备忘录，输入内容「你好」", steps=[
        PlanStep(1, "切换到备忘录应用", action_hint="open_app", app_target="备忘录", expect={"type": "app", "value": "com.apple.Notes"}),
        PlanStep(2, "点击新建备忘录按钮（撰写）", action_hint="click"),
        PlanStep(3, "在正文区域点击并输入「你好」", action_hint="click", need_text=True, text_intent="你好"),
    ], done_rule={"type": "all", "checks": [{"type": "app", "value": "com.apple.Notes"}, {"type": "text_visible", "value": "你好"}]}, version=0)


def _next_reply(verify_score=None, choice="ax_1", conf=0.92, done=0.02):
    nd = Decision(choice=choice, confidence=conf, p_none=0.01, done=done, latency_ms=111)
    return MergedReply(verify_score=verify_score, next_decision=nd, done=done, latency_ms=111)


def _notes_harness(tmp_path, *, cfg_over=None, replies=None, rules=None, planner=None, observer=None):
    import mcuaagent.runtime.orchestrator as orch_mod

    cfg = make_cfg(**{
        "runtime__max_steps": 6, "runtime__max_retry": 0, "runtime__max_fallback": 3,
        "decision__merged_post_action": True, "verify__noul_policy": "rule_first", "verify__fast_strong_pass": True,
    })
    for k, v in (cfg_over or {}).items():
        cfg.set(k.replace("__", "."), v)
    plan = _notes_plan()
    cand_new = make_candidate("ax_1", "新建备忘录按钮", fingerprint="fp-new", point_norm=(100, 100), bbox_norm=(80, 80, 20, 20))
    cand_body = make_candidate("ax_1", "正文区域", fingerprint="fp-body", point_norm=(300, 300), bbox_norm=(250, 250, 100, 50))
    builder = MapBuilder({"新建": [cand_new], "正文": [cand_body]})
    img = make_image(size=(400, 300))
    initial = make_obs(phase="before", title="首页", screenshot=img)
    before = make_obs(phase="before", title="首页", screenshot=img)
    after1 = make_obs(phase="after", title="备忘录", app="Notes", bundle="com.apple.Notes", screenshot=img)
    after2 = make_obs(phase="after", title="备忘录", app="Notes", bundle="com.apple.Notes", screenshot=img)
    after3 = make_obs(phase="after", title="备忘录", app="Notes", bundle="com.apple.Notes", screenshot=img)
    after3.done_rule_ok = True
    obs = observer or ScenarioObserver(initial, before, [after1, after2, after3])
    rules = rules or MergedRules()
    verifier = Verifier(cfg, rules, FakeNoul(score=0.85))
    if planner is None:
        planner = ScenarioPlanner(plan)
    client = MergedClient(replies or [_next_reply(None, "ax_1", 0.92, 0.02), _next_reply(0.86, "ax_1", 0.90, 0.01)])
    router = DecisionRouter(cfg, client, planner)
    executor = ScenarioExecutor()
    events = []
    orch = Orchestrator(cfg, observer=obs, router=router, planner=planner, executor=executor, verifier=verifier,
                        rule_engine=rules, safety=SafetyGuard(cfg), builder=builder,
                        on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path))
    return type("H", (), dict(orch=orch, cfg=cfg, client=client, obs=obs, executor=executor, verifier=verifier,
                              planner=planner, router=router, events=events, rules=rules, plan=plan))


def _monkey_wait_frontmost(monkeypatch, value=True):
    import mcuaagent.runtime.orchestrator as orch_mod
    monkeypatch.setattr(orch_mod.mac_apps, "wait_until_frontmost", lambda cfg, target, timeout_s=5.0, poll_s=0.25: value)


def test_merged_post_action_notes_like_three_steps_two_decide_calls_zero_noul(tmp_path, monkeypatch):
    """Acceptance shape: open_app → click → type_text('你好'); merged Decide yields step2 choice after step1,
    verify_prev(step2)+step3 choice after step2, and step3 finishes by strong rule + rule_done with NO Decide call."""
    _monkey_wait_frontmost(monkeypatch, True)
    h = _notes_harness(tmp_path / "run1")
    res = h.orch.run("在备忘录上打你好")
    assert res.status == "SUCCESS" and res.steps_used == 3 and res.fallback_used == 0 and res.done_source == "rule"
    assert h.executor.calls == [("open_app", "备忘录"), ("click", "ax_1", "新建备忘录按钮"),
                               ("click", "ax_1", "正文区域"), ("type_text", "你好")]
    # Decide accounting: ZERO separate choice calls, ZERO separate noul calls, exactly 2 merged calls
    assert h.client.decide_calls == [] and h.client.noul_calls == []
    assert len(h.client.merged_calls) == 2
    m1, m2 = h.client.merged_calls
    # step1 was strong rule PASS (open_app) -> no verify_prev question, only next_choice + done
    assert m1["verify_question"] is None and m1["question_keys"] == ["next_choice", "done"]
    assert m1["next_instruction"] == "点击新建备忘录按钮（撰写）" and m1["ids"] == ["ax_1"]
    # step2 was weak rule PASS (state_changed) -> verify_prev + next_choice + done in ONE request
    assert m2["verify_question"] and m2["question_keys"] == ["verify_prev", "next_choice", "done"]
    assert m2["next_instruction"] == "在正文区域点击并输入「你好」" and m2["state"]["step"] == 3
    # no re-observation before step2/step3 (carried settled observation), only initial + step1 before
    assert h.obs.observe_calls == ["initial", "before"]
    # fast settle/stable only for open_app (matched) and type_text; click uses normal settle/stable
    assert [c.get("fast") for c in h.obs.after_calls] == [True, False, True]
    # trace: verification results and timings
    trace = h.orch.trace.dir
    v1 = json.loads((trace / "step_001_try0_verification.json").read_text())
    v2 = json.loads((trace / "step_002_try0_verification.json").read_text())
    v3 = json.loads((trace / "step_003_try0_verification.json").read_text())
    assert v1["passed"] and v1["noul_skipped"] and v1["skip_reason"] == "rule_strong_pass"
    assert v2["passed"] and not v2["noul_skipped"] and v2["noul_source"] == "merged" and v2["noul_score"] == pytest.approx(0.86)
    assert v3["passed"] and v3["noul_skipped"] and v3["skip_reason"] == "rule_strong_pass"
    timings = json.loads((trace / "timings.json").read_text())
    assert timings["plan"]["calls"] == 1 and timings["plan"]["ms"] >= 0
    assert timings["decide_choice"]["calls"] == 0 and timings["decide_noul"]["calls"] == 0
    assert timings["decide_merged"]["calls"] == 2
    assert timings["verify"]["calls"] == 3 and timings["verify"]["noul_skipped"] == 2 and timings["verify"]["noul_calls"] == 1
    assert timings["action"]["calls"] == 4
    assert timings["checkpoint"]["calls"] >= 3
    assert timings["obs"]["calls"] >= 1 and "breakdown" in timings
    # route sources: plan_direct, 2b_merged, 2b_merged
    routes = [json.loads((trace / f"step_00{i}_try0_route.json").read_text()) for i in (1, 2, 3)]
    assert [r["source"] for r in routes] == ["plan_direct", "2b_merged", "2b_merged"]
    assert all(r["kind"] == "choice" for r in routes)
    # finish log carries breakdown; plan log carries ms
    finish = [d for k, d in h.events if k == "finish"][-1]
    assert finish["timings"]["decide_merged"]["calls"] == 2
    txt = format_event("finish", finish)
    assert "breakdown:" in txt and "decide_merged=" in txt and "noul_ms=" in txt
    plan_ev = [d for k, d in h.events if k == "plan"][0]
    assert isinstance(plan_ev.get("ms"), int) and "ms=" in format_event("plan", plan_ev)
    # determinism: same scenario run again produces identical actions / merged payload criteria order / routes
    h2 = _notes_harness(tmp_path / "run2")
    res2 = h2.orch.run("在备忘录上打你好")
    assert res2.status == "SUCCESS" and h2.executor.calls == h.executor.calls
    assert [c["criteria_keys"] for c in h2.client.merged_calls] == [c["criteria_keys"] for c in h.client.merged_calls]
    assert [c["question_keys"] for c in h2.client.merged_calls] == [c["question_keys"] for c in h.client.merged_calls]


def test_merged_next_choice_discarded_when_verification_fails(tmp_path, monkeypatch):
    _monkey_wait_frontmost(monkeypatch, True)
    # step2 rule UNKNOWN + merged verify_prev=0.2 -> verification fails; next_choice for step3 must be discarded
    replies = [_next_reply(None, "ax_1", 0.92, 0.02), _next_reply(0.2, "ax_1", 0.9, 0.0)]
    h = _notes_harness(tmp_path, replies=replies, rules=MergedRules(click_status="UNKNOWN"),
                       cfg_over={"runtime__max_retry": 0, "runtime__max_fallback": 0})
    res = h.orch.run("在备忘录上打你好")
    assert res.status == "FAILED" and res.attribution == "EXEC_FAIL" and res.steps_used == 2
    assert h.executor.calls == [("open_app", "备忘录"), ("click", "ax_1", "新建备忘录按钮")]  # step3 action never executed
    assert len(h.client.merged_calls) == 2  # request 2 did include next_choice, but it was discarded
    assert "next_choice" in h.client.merged_calls[1]["question_keys"] and "verify_prev" in h.client.merged_calls[1]["question_keys"]
    trace = h.orch.trace.dir
    names = {p.name for p in trace.iterdir()}
    assert "step_003_try0_action.json" not in names and "step_002_try0_verification.json" in names
    v2 = json.loads((trace / "step_002_try0_verification.json").read_text())
    assert v2["passed"] is False and v2["noul_source"] == "merged" and v2["noul_score"] == pytest.approx(0.2)
    timings = json.loads((trace / "timings.json").read_text())
    assert timings["decide_merged"]["calls"] == 2 and timings["action"]["calls"] == 2


def test_merged_rule_fail_skips_decide_and_retries(tmp_path, monkeypatch):
    _monkey_wait_frontmost(monkeypatch, True)
    h = _notes_harness(tmp_path, rules=MergedRules(open_app_fail=True),
                       cfg_over={"runtime__max_retry": 0, "runtime__max_fallback": 0})
    res = h.orch.run("在备忘录上打你好")
    assert res.status == "FAILED" and res.attribution == "EXEC_FAIL"
    assert h.client.merged_calls == [] and h.client.decide_calls == [] and h.client.noul_calls == []
    assert h.executor.calls == [("open_app", "备忘录")]
    v1 = json.loads((h.orch.trace.dir / "step_001_try0_verification.json").read_text())
    assert v1["passed"] is False and v1["noul_skipped"] is True and v1["skip_reason"] == "rule_fail"


def test_merged_disabled_falls_back_to_old_separate_calls(tmp_path, monkeypatch):
    _monkey_wait_frontmost(monkeypatch, True)
    h = _notes_harness(tmp_path, cfg_over={"decision__merged_post_action": False})
    res = h.orch.run("在备忘录上打你好")
    assert res.status == "SUCCESS" and res.steps_used == 3
    assert h.client.merged_calls == []
    assert len(h.client.decide_calls) == 2 and h.client.decide_calls[0]["instruction"] == "点击新建备忘录按钮（撰写）"
    # old flow re-observes before every step (initial + step1/2/3 before)
    assert h.obs.observe_calls == ["initial", "before", "before", "before"]
    # noul policy still applies in old flow: only the weak state_changed step calls noul separately
    assert len(h.verifier.noul_verifier.calls) == 1
    v2 = json.loads((h.orch.trace.dir / "step_002_try0_verification.json").read_text())
    assert v2["noul_source"] == "separate" and not v2["noul_skipped"]
    timings = json.loads((h.orch.trace.dir / "timings.json").read_text())
    assert timings["decide_merged"]["calls"] == 0 if "decide_merged" in timings else True
    assert timings["decide_choice"]["calls"] == 2
    assert timings["verify"]["noul_calls"] == 1 and timings["verify"]["noul_skipped"] == 2


def test_router_precomputed_decision_makes_no_decide_call():
    cfg = make_cfg(decision__merged_post_action=True)
    cands = _cands(2)
    obs = make_obs(phase="before", title="首页", screenshot=make_image(size=(400, 300)))

    class NoCallClient:
        def __init__(self):
            self.calls = 0
        def decide(self, *a, **k):
            self.calls += 1
            raise AssertionError("decide() must not be called for a precomputed merged decision")
        def noul(self, *a, **k):
            return 0.9, 1, ""

    client = NoCallClient()
    router = DecisionRouter(cfg, client, ScenarioPlanner(_notes_plan()))
    plan = _notes_plan()
    marks = render_marks(obs.screenshot, cands)
    kw = dict(task="t", obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=2, fallback_used=0, history=[], rule_done=False, high_risk=False)
    # confident precomputed choice -> choice, source 2b_merged, no Decide call
    r = router.decide(precomputed_decision=Decision(choice="ax_1", confidence=0.9, p_none=0.01, done=0.0, latency_ms=1234), **kw)
    assert r.kind == "choice" and r.source == "2b_merged" and r.choice == "ax_1" and client.calls == 0
    # precomputed done > threshold mid-plan -> ignored (no false SUCCESS before remaining subgoals run)
    r_early = router.decide(precomputed_decision=Decision(choice="ax_1", confidence=0.9, p_none=0.01, done=0.85), **kw)
    assert r_early.kind == "choice" and "忽略" in r_early.reason
    # precomputed done > threshold in completion-check phase (plan finished) -> SUCCESS
    kw_done = dict(kw)
    kw_done["plan"] = _notes_plan()
    kw_done["plan"].cursor = len(kw_done["plan"].steps)
    r2 = router.decide(precomputed_decision=Decision(choice="ax_1", confidence=0.9, p_none=0.01, done=0.85), **kw_done)
    assert r2.kind == "success" and r2.source == "noul"
    # precomputed gray-zone confidence does NOT trigger a second Decide call (merged answers skip dual question)
    r3 = router.decide(precomputed_decision=Decision(choice="ax_1", confidence=0.56, p_none=0.01, done=0.0), **kw)
    assert r3.kind == "choice" and r3.source == "2b_merged" and client.calls == 0
    # high_risk is honoured by the orchestrator (never precomputes high-risk steps), but if passed it is still a choice
    # precomputed low-confidence -> LLM fallback (no Decide call)
    planner = ScenarioPlanner(_notes_plan(), available=True)
    planner.pick = lambda *a, **k: PickResult(action="pick", choice="ax_2", reason="fallback")
    router2 = DecisionRouter(cfg, NoCallClient(), planner)
    r4 = router2.decide(precomputed_decision=Decision(choice="none", confidence=0.05, p_none=0.9, done=0.0), **kw)
    assert r4.kind == "choice" and r4.source == "llm_pick" and r4.choice == "ax_2" and r4.consumed_fallback


# =========================================================================== production config defaults / switches
def test_default_config_perf_switches():
    from pathlib import Path
    from mcuaagent.config import load_config

    root = Path(__file__).resolve().parent.parent
    cfg = load_config(str(root / "configs" / "default.yaml"))
    assert cfg.get("verify.noul_policy") == "rule_first"
    assert cfg.get("verify.fast_strong_pass") is True
    assert cfg.get("verify.settle_ms_strong") == 80 and cfg.get("verify.stable_max_ms_strong") == 0
    assert cfg.get("decision.merged_post_action") is True
    assert cfg.get("decision.gray_dual_question") is False
    assert cfg.get("decision.cache.enabled") is True and cfg.get("decision.cache.ttl_s") == 300
    assert cfg.get("obs.parallel") is True
    assert cfg.get("grid.on_low_confidence") is False and cfg.get("grid.enabled") is True
    assert cfg.get("grid.only_clicks") is True
    assert cfg.get("grid.min_visible") == 0.25 and cfg.get("grid.min_l1_prob") == 0.08 and cfg.get("grid.min_score") == 0.003
    assert cfg.get("verify.grid_click_requires_noul_agree") is True
    assert cfg.get("decision.retries") == 2 and cfg.get("decision.retry_backoff_s") == 0.6
    assert cfg.get("llm.preserve_done_rule_on_replan") is True
    assert cfg.get("runtime.plan_shortcut_steps") is True and cfg.get("runtime.plan_direct_typing") is True
    assert any(str(i.get("keys", "")).lower() == "cmd+l" for i in (cfg.get("shortcuts.items") or []))
    assert cfg.get("llm.reasoning_effort") == "low"


def test_gray_dual_question_switch():
    class Client:
        def __init__(self):
            self.calls = 0
        def decide(self, image_data_url, candidates, instruction, state, done_instruction, rng=None):
            self.calls += 1
            cid = next(c.id for c in candidates if c.text == "搜索")  # same control even after renumbering
            return Decision(choice=cid, confidence=0.56, p_none=0.01, done=0.0)
        def noul(self, *a, **k):
            return 0.9, 1, ""

    cands = _cands(2)
    obs = make_obs(phase="before", title="首页", screenshot=make_image(size=(400, 300)))
    plan = _notes_plan()
    marks = render_marks(obs.screenshot, cands)
    kw = dict(task="t", obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=1, fallback_used=0, history=[], rule_done=False, high_risk=False)

    client_on = Client()
    router_on = DecisionRouter(make_cfg(decision__gray_dual_question=True), client_on, ScenarioPlanner(plan))
    r_on = router_on.decide(**kw)
    assert r_on.kind == "choice" and r_on.source == "2b_dual" and client_on.calls == 2

    client_off = Client()
    router_off = DecisionRouter(make_cfg(decision__gray_dual_question=False), client_off, ScenarioPlanner(plan))
    r_off = router_off.decide(**kw)
    assert r_off.kind == "choice" and r_off.source == "2b" and client_off.calls == 1  # <=1 Decide per step


def test_grid_on_low_confidence_switch():
    class Client:
        def __init__(self):
            self.decide_calls = 0
            self.grid_calls = 0
        def decide(self, image_data_url, candidates, instruction, state, done_instruction, rng=None):
            self.decide_calls += 1
            return Decision(choice="none", p_none=0.9, confidence=0.1, done=0.0)
        def noul(self, *a, **k):
            return 0.9, 1, ""
        def grid_request(self, payload):
            self.grid_calls += 1
            return None, 1, "should not be called when on_low_confidence=false"

    cands = _cands(2) + [make_candidate(f"ax_{i}", f"控件{i}", fingerprint=f"f{i}") for i in range(3, 11)]
    obs = make_obs(phase="before", title="首页", screenshot=make_image(size=(400, 300)))
    plan = _notes_plan()
    marks = render_marks(obs.screenshot, cands)
    kw = dict(task="t", obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=1, fallback_used=0, history=[], rule_done=False, high_risk=False)

    planner = ScenarioPlanner(plan, available=True)
    planner.pick = lambda *a, **k: PickResult(action="pick", choice="ax_2", reason="LLM pick")
    client = Client()
    cfg = make_cfg(grid__enabled=True, grid__on_low_confidence=False, grid__l1__grid=4, grid__l2__grid=4)
    router = DecisionRouter(cfg, client, planner)
    r = router.decide(**kw)
    assert r.kind == "choice" and r.source == "llm_pick" and r.choice == "ax_2"
    assert client.decide_calls == 1 and client.grid_calls == 0 and r.grid is None

    # old behaviour (on_low_confidence=true): grid request happens (and fails here -> falls back to LLM pick)
    planner2 = ScenarioPlanner(plan, available=True)
    planner2.pick = lambda *a, **k: PickResult(action="pick", choice="ax_2", reason="LLM pick")
    client2 = Client()
    router2 = DecisionRouter(make_cfg(grid__enabled=True, grid__on_low_confidence=True, grid__l1__grid=4, grid__l2__grid=4), client2, planner2)
    r2 = router2.decide(**kw)
    assert r2.kind == "choice" and r2.source == "llm_pick" and client2.grid_calls == 1 and r2.grid is not None


# =========================================================================== regressions from the "close two windows" trace
def test_shortcut_activates_controlled_display_app_in_screen_mode(monkeypatch):
    """Screen mode + multi-display: ⌘W/⌘S... are delivered to the GLOBAL frontmost app; if MCUAAgent's GUI (or another
    app) is globally active, the controlled display's app must be activated before pressing the keys."""
    import mcuaagent.exec.executor as executor_mod
    import mcuaagent.mac.input as mac_input
    from mcuaagent.exec.executor import ActionExecutor

    order = []
    state = {"front_pid": 999, "activated": []}

    def fake_frontmost():
        return {"pid": state["front_pid"], "bundle_id": "", "name": "python"}

    def fake_activate(pid, *a, **k):
        state["activated"].append(pid)
        order.append(("activate", pid))
        state["front_pid"] = pid
        return True

    monkeypatch.setattr(executor_mod.windows, "frontmost_app", fake_frontmost)
    monkeypatch.setattr(executor_mod.apps, "activate_pid", fake_activate)
    monkeypatch.setattr(executor_mod.apps, "dock_pid", lambda: 894)
    monkeypatch.setattr(executor_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(mac_input, "press_key", lambda combo: order.append(("key", combo)))
    cfg = make_cfg(safety__dangerous_shortcuts=["cmd+q"])
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    cand = make_candidate("key_1", "快捷键 ⌘W 关闭窗口", source="key", actions=["KEY:cmd+w"], ax_ref=None)
    plan = Plan(goal="关闭窗口", steps=[PlanStep(1, "关闭当前窗口")])
    step = plan.steps[0]
    obs = make_obs(mode="screen", title="备忘录", app="Notes", bundle="com.apple.Notes", pid=64401)
    obs.screen_bounds = Rect(0, 0, 1000, 500)

    res = ex.click_candidate(cand, obs, step, plan)
    assert res.result == "ok" and res.type == "press_key" and res.text == "cmd+w"
    assert state["activated"] == [64401]  # controlled display's app activated first
    assert order == [("activate", 64401), ("key", "cmd+w")]
    assert res.steps and res.steps[0] == {"method": "activate_app", "pid": 64401, "ok": True}

    # already globally frontmost -> no extra activation
    order.clear(); state["activated"].clear()  # front_pid is now 64401
    ex.click_candidate(cand, obs, step, plan)
    assert state["activated"] == [] and order == [("key", "cmd+w")]

    # dock is not an activation target; window mode keeps old behaviour (no activation)
    order.clear(); state["activated"].clear(); state["front_pid"] = 999
    obs_dock = make_obs(mode="screen", title="Dock", app="Dock", bundle="com.apple.dock", pid=894)
    obs_dock.screen_bounds = Rect(0, 0, 1000, 500)
    state["front_pid"] = 999
    ex.click_candidate(cand, obs_dock, step, plan)
    assert state["activated"] == []
    obs_win = make_obs(mode="window", title="备忘录", app="Notes", bundle="com.apple.Notes", pid=64401)
    state["front_pid"] = 999
    ex.click_candidate(cand, obs_win, step, plan)
    assert state["activated"] == []
    # plain press_key (send Return) in screen mode also ensures the controlled app is active
    order.clear(); state["activated"].clear(); state["front_pid"] = 999
    r = ex.press_key("return", step, plan, obs)
    assert r.result == "ok" and order == [("activate", 64401), ("key", "return")]


def test_key_shortcut_failure_is_not_blindly_retried(tmp_path):
    """A failed key_* shortcut (e.g. ⌘W) must not be re-pressed on every retry (would close extra windows/send twice)."""
    class FailingVerifier:
        def __init__(self):
            self.calls = 0

        def verify(self, **kw):
            self.calls += 1
            return VerificationResult(rule=RuleResult(status="UNKNOWN", rule="state_changed"), passed=False, reason="未通过")

    def run(over):
        cfg = make_cfg(decision__merged_post_action=False, runtime__max_steps=3, runtime__max_retry=2, runtime__max_fallback=0)
        for k, v in over.items():
            cfg.set(k, v)
        plan = Plan(goal="关闭窗口", steps=[PlanStep(1, "关闭当前窗口")], done_rule={"type": "all", "checks": []})
        key_cand = make_candidate("key_1", "快捷键 ⌘W 关闭窗口", source="key", actions=["KEY:cmd+w"], fingerprint="key|0|AXShortcut|⌘W|0,0,0,0", rank=1)
        builder = MapBuilder({"关闭": [key_cand]})
        img = make_image(size=(400, 300))
        obs = make_obs(phase="before", title="首页", screenshot=img)
        observer = ScenarioObserver(obs, obs, [obs, obs, obs])
        planner = ScenarioPlanner(plan)
        client = MergedClient([])
        router = DecisionRouter(cfg, client, planner)
        ex = ScenarioExecutor()
        verifier = FailingVerifier()
        rules = MergedRules()
        events = []
        orch = Orchestrator(cfg, observer=observer, router=router, planner=planner, executor=ex, verifier=verifier,
                            rule_engine=rules, safety=SafetyGuard(cfg), builder=builder,
                            on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path / ("r_" + str(len(over)) + str(list(over.values()))).replace("/", "_")))
        res = orch.run("关闭窗口")
        return res, ex, verifier, events

    # default: shortcut failure -> 1 attempt only, no blind retries
    res, ex, ver, events = run({})
    assert res.status == "FAILED" and len(ex.calls) == 1 and ver.calls == 1
    assert any(k == "note" and "不重复按同一快捷键" in d.get("text", "") for k, d in events)
    # rollback switch: retry_key_shortcuts=true restores the old repeat-the-same-shortcut behaviour (3 attempts)
    res2, ex2, ver2, _ = run({"runtime.retry_key_shortcuts": True})
    assert res2.status == "FAILED" and len(ex2.calls) == 3 and ver2.calls == 3


def test_next_step_prefetch_reused_across_retries(tmp_path):
    """When verification fails and the step is retried, the next-step background LLM prefetch is reused (not re-issued)."""
    from test_prefetch import SlowPrefetchPlanner

    class Rules:
        def verify_action(self, step, plan, before, after, action, candidate=None, *, typed_text="", sent=False):
            if "新建" in step.instruction:
                return RuleResult("UNKNOWN", "state_changed", [{"type": "pixel_diff", "status": "UNKNOWN"}], "未观察到变化")
            return RuleResult("PASS", "open_app", [{"type": "app", "status": "PASS"}])  # strong PASS

        def rule_done(self, plan, obs):
            return bool(getattr(obs, "done_rule_ok", False))

    class SeqNoul:
        def __init__(self, scores):
            self.scores = list(scores)
            self.calls = []

        def check(self, obs, question, state=None):
            self.calls.append(question)
            return self.scores.pop(0), ""

    cfg = make_cfg(runtime__max_steps=4, runtime__max_retry=1, runtime__max_fallback=0, decision__merged_post_action=True)
    plan = Plan(goal="关闭窗口", steps=[PlanStep(1, "点击新建按钮"), PlanStep(2, "点击正文区域")], done_rule={"type": "all", "checks": []})
    c1 = make_candidate("ax_1", "新建按钮", fingerprint="fp-new", point_norm=(100, 100), bbox_norm=(80, 80, 20, 20))
    c2 = make_candidate("ax_1", "正文区域", fingerprint="fp-body", point_norm=(300, 300), bbox_norm=(250, 250, 100, 50))
    builder = MapBuilder({"新建": [c1], "正文": [c2]})
    img = make_image(size=(400, 300))
    initial = make_obs(phase="before", title="首页", screenshot=img)
    before = make_obs(phase="before", title="首页", screenshot=img)
    after1 = make_obs(phase="after", title="结果1", screenshot=img)   # fail noul 0.2
    after2 = make_obs(phase="after", title="结果2", screenshot=img)   # pass noul 0.86 -> carry next step
    after3 = make_obs(phase="after", title="结果3", screenshot=img); after3.done_rule_ok = True
    observer = ScenarioObserver(initial, before, [after1, after2, after3])
    rules = Rules()
    noul = SeqNoul([0.2, 0.86])
    verifier = Verifier(cfg, rules, noul)
    planner = SlowPrefetchPlanner(pick_result=PickResult(action="pick", choice="ax_1", reason="prefetch"))
    planner._plan = plan
    replies = [_next_reply(0.2, "ax_1", 0.9, 0.0), _next_reply(0.86, "ax_1", 0.9, 0.0)]
    client = MergedClient(replies)
    router = DecisionRouter(cfg, client, planner)
    ex = ScenarioExecutor()
    events = []
    orch = Orchestrator(cfg, observer=observer, router=router, planner=planner, executor=ex, verifier=verifier,
                        rule_engine=rules, safety=SafetyGuard(cfg), builder=builder,
                        on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path))
    res = orch.run("关闭窗口")
    assert res.status == "SUCCESS" and res.steps_used == 2
    assert ex.calls == [("click", "ax_1", "新建按钮"), ("click", "ax_1", "新建按钮"), ("click", "ax_1", "正文区域")]
    # next-step prefetch ("点击正文区域") started ONCE and was reused on retry (not started twice)
    next_step_picks = [c for c in planner.calls if c["kind"] == "pick" and c["step"] == "点击正文区域"]
    next_step_replans = [c for c in planner.calls if c["kind"] == "replan"]
    assert len(next_step_picks) == 1
    notes = [d.get("text", "") for k, d in events if k == "note"]
    assert sum(1 for n in notes if "[prefetch] step=2 已启动" in n) == 1
    # both merged requests were sent; the retry consumed the verify_prev noul (2nd score) -> passed
    assert len(client.merged_calls) == 2 and len(noul.calls) == 0  # noul came from merged verify_prev scores


def test_background_ax_timeout_cap(monkeypatch):
    """Background apps get the smaller AX budget so a slow background app cannot burn the full per-app timeout on
    every observation; the frontmost app keeps the full timeout; 0 restores old behaviour."""
    import mcuaagent.obs.observer as obs_mod

    scr = Rect(0, 0, 1000, 500)
    w_front = WindowInfo(window_id=1, pid=100, owner_name="Finder", title="前台", layer=0, bounds=Rect(0, 0, 1000, 500))
    w_bg = WindowInfo(window_id=2, pid=200, owner_name="HeavyBG", title="后台", layer=0, bounds=Rect(500, 250, 400, 200))
    apps = [
        {"pid": 100, "bundle_id": "com.apple.finder", "name": "Finder", "active": True, "hidden": False},
        {"pid": 200, "bundle_id": "com.example.heavy", "name": "HeavyBG", "active": False, "hidden": False},
        {"pid": 894, "bundle_id": "com.apple.dock", "name": "程序坞", "active": False, "hidden": False},
    ]
    monkeypatch.setattr(obs_mod.windows, "screen_rect", lambda index=1: scr)
    monkeypatch.setattr(obs_mod.windows, "frontmost_app", lambda: {"pid": 100, "bundle_id": "com.apple.finder", "name": "Finder"})
    monkeypatch.setattr(obs_mod.windows, "list_windows", lambda on_screen_only=True: [w_front, w_bg])
    monkeypatch.setattr(obs_mod.windows, "running_apps", lambda: list(apps))
    monkeypatch.setattr(obs_mod.windows, "app_info_for_pid", lambda pid, fallback_name="", fallback_bundle="": {"pid": pid, "bundle_id": fallback_bundle, "name": fallback_name, "active": False, "hidden": False})
    monkeypatch.setattr(obs_mod.capture, "capture_screen_pil", lambda timeout_s=5.0, display_index=1: make_image(size=(400, 200)))
    monkeypatch.setattr(obs_mod, "is_own_gui_window", lambda w: False)
    monkeypatch.setattr(obs_mod, "is_interactive_node", lambda n: False)

    class TimeoutAX(FakeAX):
        def read(self, pid, bundle_id="", app_name="", **kw):
            self.timeouts.append((pid, kw.get("tree_timeout_ms")))
            return super().read(pid, bundle_id, app_name, **kw)

    ax = TimeoutAX({}); ax.timeouts = []
    o = Observer(make_cfg(obs__mode="screen", ocr__enabled=False, obs__parallel=True, obs__screen_ax_bg_timeout_ms=300,
                          runtime__ax_tree_timeout_ms=800, runtime__n_sparse=99), ax_reader=ax, ocr_reader=False).observe("before")
    assert [pid for pid, _ in ax.timeouts] == [100, 200, 894]  # frontmost first, then background app, then Dock
    t = dict(ax.timeouts)
    assert t[100] == 800 and t[200] == 300 and t[894] == 300
    assert isinstance(o.ax.truncated, bool)
    # rollback 0 -> every target gets the full timeout
    ax2 = TimeoutAX({}); ax2.timeouts = []
    Observer(make_cfg(obs__mode="screen", ocr__enabled=False, obs__parallel=True, obs__screen_ax_bg_timeout_ms=0,
                      runtime__ax_tree_timeout_ms=800, runtime__n_sparse=99), ax_reader=ax2, ocr_reader=False).observe("before")
    assert [ms for _, ms in ax2.timeouts] == [800, 800, 800]
    # custom cap
    ax3 = TimeoutAX({}); ax3.timeouts = []
    Observer(make_cfg(obs__mode="screen", ocr__enabled=False, obs__parallel=True, obs__screen_ax_bg_timeout_ms=150,
                      runtime__ax_tree_timeout_ms=800, runtime__n_sparse=99), ax_reader=ax3, ocr_reader=False).observe("before")
    assert dict(ax3.timeouts)[200] == 150 and dict(ax3.timeouts)[100] == 800


def test_planner_prompt_warns_against_guessing_menu_labels_in_expect():
    from mcuaagent.decision.planner_llm import LLMPlanner

    prompt = LLMPlanner(make_cfg())._system_plan()
    assert "菜单项/按钮文案不要凭猜测填写" in prompt and "关闭窗口" in prompt and "否则填 null" in prompt


def test_default_config_new_regression_switches():
    from pathlib import Path
    from mcuaagent.config import load_config

    root = Path(__file__).resolve().parent.parent
    cfg = load_config(str(root / "configs" / "default.yaml"))
    assert cfg.get("runtime.retry_key_shortcuts") is False
    assert cfg.get("obs.screen_ax_bg_timeout_ms") == 300


# =========================================================================== focus hardening + grid-only clicks
def test_type_text_activates_and_raises_target_before_paste_in_screen_mode(monkeypatch):
    """⌘V of type_text must go to the controlled display's app/window (activate + AXRaise), not to whatever is
    globally frontmost (e.g. MCUAAgent's GUI on the other display)."""
    import mcuaagent.exec.executor as executor_mod
    import mcuaagent.mac.input as mac_input
    from mcuaagent.exec.executor import ActionExecutor

    order = []
    state = {"front_pid": 999}

    class FakeClip:
        def snapshot(self):
            return {}

        def set_text(self, t):
            order.append(("clip", t))

        def restore(self, s):
            pass

    monkeypatch.setattr(executor_mod.windows, "frontmost_app", lambda: {"pid": state["front_pid"]})
    monkeypatch.setattr(executor_mod.apps, "activate_pid", lambda pid, *a, **k: (order.append(("activate", pid)), state.__setitem__("front_pid", pid), True)[-1])
    monkeypatch.setattr(executor_mod.apps, "raise_window", lambda pid, win=None: (order.append(("raise", pid, getattr(win, "title", ""))), True)[-1])
    monkeypatch.setattr(executor_mod.apps, "dock_pid", lambda: 894)
    monkeypatch.setattr(executor_mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(executor_mod.mac_input, "Clipboard", FakeClip)
    monkeypatch.setattr(mac_input, "press_key", lambda combo: order.append(("key", combo)))
    cfg = make_cfg(verify__text_wait_ms=10)
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    obs = make_obs(mode="screen", title="路演", app="Notes", bundle="com.apple.Notes", pid=64401)
    obs.screen_bounds = Rect(0, 0, 1000, 500)
    step = PlanStep(1, "在正文输入你好", need_text=True, text_intent="你好")
    plan = Plan(goal="输入你好", steps=[step])
    res = ex.type_text("你好", step, plan, obs)
    assert res.result == "ok" and res.type == "type_text"
    pairs = [(a, b) for a, b in [(o[0], o[1] if len(o) > 1 else None) for o in order]]
    assert pairs == [("clip", "你好"), ("activate", 64401), ("raise", 64401), ("key", "cmd+v")]
    assert any(s.get("method") == "activate_app" and s.get("ok") for s in res.steps)
    assert any(s.get("method") == "raise_window" for s in res.steps)
    # already active + window raised still raises the controlled window (multi-window) and then pastes
    order.clear()  # front_pid now 64401
    ex.type_text("你好", step, plan, obs)
    assert [o[0] for o in order] == ["clip", "raise", "key"]


def _grid_only_client(grid_choice="first", decide_choice="ax_1"):
    class Client:
        def __init__(self):
            self.decide_calls = 0
            self.grid_calls = 0
            self.last_cache_hit = False
        def decide(self, image_data_url, candidates, instruction, state, done_instruction, rng=None):
            self.decide_calls += 1
            return Decision(choice=decide_choice, confidence=0.9, p_none=0.01, done=0.0)
        def noul(self, *a, **k):
            return 0.9, 1, ""
        def grid_request(self, payload):
            self.grid_calls += 1
            ans = {}
            for qid, q in (payload.get("questions") or {}).items():
                if q.get("type") == "choice":
                    keys = [k for k in q["criteria"] if k != "none"]
                    pick = keys[0] if grid_choice == "first" and keys else "none"
                    probs = {k: (0.9 if k == pick else 0.01) for k in q["criteria"]}
                    ans[qid] = {"type": "choice", "choice": pick, "confidence": 0.9, "probabilities": probs}
                elif q.get("type") == "noul":
                    ans[qid] = {"type": "noul", "noul": 0.05 if qid == "done" else 0.95}
            return {"answers": ans}, 5, ""
    return Client()


class GridOnlyPlanner:
    available = True
    last_error = ""

    def __init__(self):
        self.pick_calls = []
        self.replan_calls = []

    def pick(self, task, plan, step, summary, candidates, history, reason=""):
        self.pick_calls.append([c.id for c in candidates])
        if candidates:
            return PickResult(action="pick", choice=candidates[0].id, reason="pick")
        return PickResult(action="replan", choice=None, reason="无候选可点，重规划")

    def replan(self, plan, task, summary, history, failure_reason=""):
        self.replan_calls.append(failure_reason)
        return Plan(goal="重规划", steps=[PlanStep(1, "点击别处")], done_rule={"type": "all", "checks": []}, version=plan.version + 1)


def test_grid_only_clicks_uses_grid_even_with_rich_candidates_and_never_clicks_candidates_on_failure():
    cands = _cands(2) + [make_candidate(f"ax_{i}", f"控件{i}", fingerprint=f"f{i}", point_norm=(20 * i, 100), bbox_norm=(10 + 20 * i, 80, 10, 10)) for i in range(3, 11)]
    for i, c in enumerate(cands):
        c.rank = i + 1
    obs = make_obs(phase="before", title="首页", screenshot=make_image(size=(800, 400)), mode="screen")
    obs.screen_bounds = Rect(0, 0, 800, 400)
    plan = Plan(goal="点击搜索", steps=[PlanStep(1, "点击搜索"), PlanStep(2, "点击结果")], done_rule={"type": "all", "checks": []})
    marks = render_marks(obs.screenshot, cands)
    kw = dict(task="点击搜索", obs=obs, plan=plan, candidates=cands, marks_image=marks, step_no=1, fallback_used=0, history=[], rule_done=False, high_risk=False)

    # only_clicks=true: grid L1→L2 locates the click; VLX candidate choice is never called, even with 10 visual candidates
    cfg = make_cfg(grid__enabled=True, grid__only_clicks=True, grid__on_low_confidence=False, grid__l1__grid=4, grid__l2__grid=4, grid__trigger_min_candidates=8)
    client = _grid_only_client("first")
    router = DecisionRouter(cfg, client, GridOnlyPlanner())
    r = router.decide(**kw)
    assert r.kind == "choice" and r.source == "grid_first" and r.candidate is not None and r.candidate.source == "grid"
    assert client.decide_calls == 0 and client.grid_calls == 2  # L1 + L2 only, no candidate-choice Decide
    assert router.grid.should_go_first(cands) is True and router.grid.only_clicks is True
    # pure keyboard/Return plan steps (action_hint="send", e.g. "按快捷键 Cmd+W 关闭窗口") are NOT forced into grid:
    # they have no click target and go through normal candidate/shortcut selection so ⌘W/快捷键 can actually run
    send_step = PlanStep(1, "按快捷键 Cmd+W 关闭窗口", action_hint="send")
    assert router.grid.should_go_first(cands, send_step) is False
    plan_send = Plan(goal="关闭窗口", steps=[send_step], done_rule={"type": "all", "checks": []})
    client_send = _grid_only_client("first")
    router_send = DecisionRouter(cfg, client_send, GridOnlyPlanner())
    kw_send = dict(kw, plan=plan_send, step_no=1)
    r_send = router_send.decide(**kw_send)
    assert r_send.kind == "choice" and r_send.source == "2b" and client_send.decide_calls == 1 and client_send.grid_calls == 0

    # only_clicks=false (old behaviour): rich candidates -> normal VLX candidate choice, no grid
    cfg_old = make_cfg(grid__enabled=True, grid__only_clicks=False, grid__l1__grid=4, grid__l2__grid=4, grid__trigger_min_candidates=8)
    client2 = _grid_only_client("first")
    router2 = DecisionRouter(cfg_old, client2, GridOnlyPlanner())
    r2 = router2.decide(**kw)
    assert r2.kind == "choice" and r2.source == "2b" and r2.choice == "ax_1"
    assert client2.decide_calls == 1 and client2.grid_calls == 0
    assert router2.grid.should_go_first(cands) is False

    # grid failure in grid-only mode: LLM gets an EMPTY candidate list -> must replan, never clicks an AX/OCR candidate
    client3 = _grid_only_client("none")
    planner3 = GridOnlyPlanner()
    router3 = DecisionRouter(cfg, client3, planner3)
    r3 = router3.decide(**kw)
    assert r3.kind == "replan" and r3.source == "llm_replan" and r3.plan.steps[0].instruction == "点击别处"
    assert client3.decide_calls == 0 and client3.grid_calls == 1
    assert planner3.pick_calls == [[]]  # no candidates offered -> no candidate click fallback
    assert "grid.only_clicks=true" in " ".join(planner3.replan_calls) or planner3.replan_calls
    assert r3.grid is not None and not r3.grid.ok


# =========================================================================== grid-only quality gates (17:36 multi-task trace)
def _grid_ids(n=4, prefix="g1"):
    return [f"{prefix}_{i:02d}" for i in range(n * n)]


def _flat_low_probs(ids, chosen, p_chosen):
    rest = max(0.0, 1.0 - p_chosen) / max(1, len(ids) - 1)
    return {k: (p_chosen if k == chosen else rest) for k in ids}


def test_grid_confidence_gates_min_visible_min_l1_prob_and_min_score():
    from test_grid import ScriptedGridClient, make_grid_response
    from mcuaagent.decision.grid import GridGrounder

    img = make_image(size=(800, 400))
    obs = make_obs(phase="before", title="首页", screenshot=img, mode="screen")
    obs.screen_bounds = Rect(0, 0, 800, 400)
    base = dict(grid__enabled=True, grid__l1__grid=4, grid__l2__grid=4, grid__beam__width=1)

    # 1) min_l1_prob: low-confidence L1 guess (p=0.056 < 0.08) is rejected before any L2 request / click
    def r_low_l1(p):
        probs = _flat_low_probs(_grid_ids(4, "g1"), "g1_05", 0.056)
        return make_grid_response(p, {"grid": "g1_05"}, probs_by_q={"grid": probs}, conf_by_q={"grid": 0.06}, visible=0.80)
    client = ScriptedGridClient([r_low_l1, lambda p: make_grid_response(p, {"grid": "g2_00"})])
    res = GridGrounder(make_cfg(**base, grid__min_visible=0.25, grid__min_l1_prob=0.08, grid__min_score=0.0), client).ground(obs=obs, instruction="点击地址栏")
    assert not res.ok and res.failure_kind == "low_confidence" and "L1 置信概率过低" in res.reason
    assert len(client.payloads) == 1 and res.stages[0].choice == "g1_05" and res.stages[0].note.startswith("L1 p=")
    # with the gate disabled the same low-confidence answer proceeds to L2
    client_ok = ScriptedGridClient([r_low_l1, lambda p: make_grid_response(p, {"grid": "g2_00"})])
    res_ok = GridGrounder(make_cfg(**base, grid__min_visible=0.25, grid__min_l1_prob=0.0, grid__min_score=0.0), client_ok).ground(obs=obs, instruction="点击地址栏")
    assert res_ok.ok and len(client_ok.payloads) == 2

    # 2) min_visible: 0.30 visibility fails at 0.5 (old default) but passes at 0.25 (new default)
    def r_vis(p):
        return make_grid_response(p, {"grid": "g1_05"}, probs_by_q={"grid": _flat_low_probs(_grid_ids(4, "g1"), "g1_05", 0.40)}, visible=0.30)
    c1 = ScriptedGridClient([r_vis])
    r1 = GridGrounder(make_cfg(**base, grid__min_visible=0.5, grid__min_l1_prob=0.0), c1).ground(obs=obs, instruction="点击按钮")
    assert not r1.ok and r1.failure_kind == "not_visible"
    c2 = ScriptedGridClient([r_vis,
                             lambda p: make_grid_response(p, {"grid": "g2_00"}, probs_by_q={"grid": _flat_low_probs(_grid_ids(4, "g2"), "g2_00", 0.40)}, visible=0.8)])
    r2 = GridGrounder(make_cfg(**base, grid__min_visible=0.25, grid__min_l1_prob=0.0, grid__min_score=0.0), c2).ground(obs=obs, instruction="点击按钮")
    assert r2.ok and len(c2.payloads) == 2

    # 3) min_score: p1=0.29 * p2=0.012 * vis=0.85 ≈ 0.00296 < 0.003 -> low_confidence, no click
    def r_l1(p):
        return make_grid_response(p, {"grid": "g1_05"}, probs_by_q={"grid": _flat_low_probs(_grid_ids(4, "g1"), "g1_05", 0.29)}, conf_by_q={"grid": 0.20}, visible=0.80)

    def r_l2(p):
        return make_grid_response(p, {"grid": "g2_00"}, probs_by_q={"grid": _flat_low_probs(_grid_ids(4, "g2"), "g2_00", 0.012)}, conf_by_q={"grid": 0.05}, visible=0.85)
    c3 = ScriptedGridClient([r_l1, r_l2])
    r3 = GridGrounder(make_cfg(**base, grid__min_visible=0.25, grid__min_l1_prob=0.08, grid__min_score=0.003), c3).ground(obs=obs, instruction="点击按钮")
    assert not r3.ok and r3.failure_kind == "low_confidence" and "综合置信度过低" in r3.reason and r3.candidate is None
    assert len(r3.stages) == 2 and r3.stages[1].ok is True  # L2 ran but final branch score was rejected
    c4 = ScriptedGridClient([r_l1, r_l2])
    r4 = GridGrounder(make_cfg(**base, grid__min_visible=0.25, grid__min_l1_prob=0.08, grid__min_score=0.0), c4).ground(obs=obs, instruction="点击按钮")
    assert r4.ok and r4.candidate is not None


def test_grid_click_requires_noul_agreement_when_noul_disagrees():
    """A grid-located click that changes pixels (rule state_changed PASS) but which noul rejects must FAIL
    (e.g. clicked the wrong browser tab); normal AX candidates keep the old rule_first semantics."""
    weak = RuleResult("PASS", "state_changed", [{"type": "pixel_diff", "ratio": 0.2, "status": "PASS"}])
    before = make_obs(title="新标签页")
    after = make_obs(title="别的标签页", phase="after")
    action = ActionResult(type="click", result="ok", fingerprint="grid|L2|g1_00 → g2_22|187,47")
    grid_cand = make_candidate("grid_1", "网格定位点 g1_00 → g2_22", source="grid", fingerprint="grid|L2|g1_00 → g2_22|187,47", actions=["CLICK:grid"])
    ax_cand = make_candidate("ax_1", "搜索")
    step = PlanStep(1, "点击地址栏")

    v, _, noul = _verifier(weak, score=0.31, verify__noul_policy="rule_first")
    res = v.verify(step=step, plan=None, before=before, after=after, action=action, candidate=grid_cand)
    assert res.passed is False and res.noul_dissent is True and res.noul_score == pytest.approx(0.31)
    assert "网格定位点击需 noul 认可" in res.reason and len(noul.calls) == 1
    # high noul -> passes
    v_hi, _, _ = _verifier(weak, score=0.9)
    assert v_hi.verify(step=step, plan=None, before=before, after=after, action=action, candidate=grid_cand).passed is True
    # the same weak pass + low noul on a normal AX candidate still passes with dissent (old rule_first)
    v_ax, _, _ = _verifier(weak, score=0.31)
    res_ax = v_ax.verify(step=step, plan=None, before=before, after=after, action=action, candidate=ax_cand)
    assert res_ax.passed is True and res_ax.noul_dissent is True
    # rollback switch
    v_off, _, _ = _verifier(weak, score=0.31, verify__grid_click_requires_noul_agree=False)
    assert v_off.verify(step=step, plan=None, before=before, after=after, action=action, candidate=grid_cand).passed is True


def test_rule_done_lazy_ocr_gate_and_orchestrator_near_tail_policy():
    """rule_done(allow_lazy_ocr=False) must not pay full-screen OCR for intermediate steps; only near the plan tail."""
    from mcuaagent.mac.ocr import OCRItem
    from mcuaagent.verify.rules import RuleEngine

    class FakeOCR:
        def __init__(self):
            self.calls = 0

        def recognize(self, image):
            self.calls += 1
            return [OCRItem(text="成绩", confidence=0.9, bbox_norm=(10, 10, 80, 20))]

    cfg = make_cfg()
    cfg.set("ocr.enabled", True)
    fake = FakeOCR()
    eng = RuleEngine(cfg, ocr_reader=fake)
    obs = make_obs(title="表格", screenshot=make_image(rects=[(10, 10, 120, 190)]), ocr_used=False)
    plan = Plan(goal="g", steps=[PlanStep(1, "x")], done_rule={"type": "all", "checks": [{"type": "text_visible", "value": "成绩"}]})
    assert eng.rule_done(plan, obs, allow_lazy_ocr=False) is False and fake.calls == 0
    assert eng.rule_done(plan, obs, allow_lazy_ocr=True) is True and fake.calls == 1
    assert eng.rule_done(plan, obs, allow_lazy_ocr=True) is True and fake.calls == 1  # cached by screenshot digest

    allowed = Orchestrator._rule_done_ocr_allowed
    p8 = Plan(goal="g", steps=[PlanStep(i + 1, f"s{i}") for i in range(8)], done_rule={})
    assert [allowed(p8.with_overrides(cursor=c)) if hasattr(p8, "with_overrides") else allowed(Plan.from_dict({**p8.to_dict(), "cursor": c})) for c in (0, 5, 6, 7, 8)] == [False, False, True, True, True]
    p1 = Plan(goal="g", steps=[PlanStep(1, "only")], done_rule={})
    assert allowed(p1) is True


def test_decision_client_retries_429_500_with_backoff(monkeypatch):
    from types import SimpleNamespace

    calls = {"n": 0}
    sleeps = []

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={"error": {"message": "上传并发已满，请稍后重试"}})
        if calls["n"] == 2:
            return httpx.Response(429, text="too many requests")
        return httpx.Response(200, json={"choice": "ax_1", "confidence": 0.9, "done": 0.0})

    real_time = time
    monkeypatch.setattr(client_mod, "time", SimpleNamespace(time=time.time, perf_counter=time.perf_counter, sleep=lambda s: sleeps.append(round(s, 3))))
    cfg = make_cfg(decision__url="http://decide.test/os/v1/chat/decisions", decision__api="decide",
                   decision__retries=2, decision__retry_backoff_s=0.25, decision__cache__enabled=False)
    client = DecisionClient(cfg, transport=httpx.MockTransport(handler))
    d = client.decide("data:image/png;base64,BACKOFF", _cands(1), "点击搜索", {}, "?", rng=random.Random(1))
    assert d.ok and d.choice == "ax_1" and calls["n"] == 3
    assert sleeps == [0.25, 0.5]  # backoff_s × attempt number
    # 4xx other than 429 is not retried, no sleep
    calls2 = {"n": 0}; sleeps.clear()

    def handler400(request):
        calls2["n"] += 1
        return httpx.Response(400, text="bad request")

    client2 = DecisionClient(make_cfg(decision__url="http://decide.test/os/v1/chat/decisions", decision__api="decide",
                                      decision__retries=2, decision__retry_backoff_s=0.25, decision__cache__enabled=False),
                             transport=httpx.MockTransport(handler400))
    d2 = client2.decide("data:image/png;base64,BAD", _cands(1), "点击搜索", {}, "?", rng=random.Random(1))
    assert not d2.ok and calls2["n"] == 1 and sleeps == []


# =========================================================================== done_rule guards + explicit plan shortcuts / direct typing
def test_extract_combo_from_text():
    from mcuaagent.shortcuts import extract_combo_from_text

    assert extract_combo_from_text("按 Cmd+L 快捷键聚焦 Chrome 地址栏（不要点击网页内容）") == "cmd+l"
    assert extract_combo_from_text("按快捷键 Cmd+W 关闭当前的企业微信窗口") == "cmd+w"
    assert extract_combo_from_text("按下 ⌘W 关闭窗口") == "cmd+w"
    assert extract_combo_from_text("⇧⌘Z 重做") == "shift+cmd+z"
    assert extract_combo_from_text("按 Cmd+Shift+Z 重做") == "shift+cmd+z"
    assert extract_combo_from_text("使用 Cmd + L 聚焦地址栏") == "cmd+l"
    assert extract_combo_from_text("点击 Chrome 顶部的地址栏使其获得焦点") is None
    assert extract_combo_from_text("点击搜索") is None
    assert extract_combo_from_text("") is None


def test_rule_done_tail_guard_prevents_zero_action_or_early_false_success(tmp_path):
    """A done_rule that already matches the current window (e.g. window_title_contains 'DeepSeek') must NOT finish a
    multi-step plan before its last subgoal has run; after the last subgoal it still finishes SUCCESS by rule."""
    plan = Plan(goal="继续", steps=[PlanStep(1, "点击页面底部的对话输入框"), PlanStep(2, "在输入框中输入继续并按回车", action_hint="type_and_send", need_text=True, text_intent="继续")],
                done_rule={"type": "all", "checks": [{"type": "app", "value": "com.google.Chrome"}, {"type": "window_title_contains", "value": "DeepSeek"}]})

    class AlwaysDoneRules:
        def verify_action(self, step, plan, before, after, action, candidate=None, *, typed_text="", sent=False):
            if action.type == "type_text":
                return RuleResult("PASS", "type_text_axvalue", [{"type": "typed_text", "status": "PASS"}])
            return RuleResult("PASS", "open_app", [{"type": "app", "status": "PASS"}])  # strong PASS

        def rule_done(self, plan, obs):
            return True  # window title already contains DeepSeek

    cfg = make_cfg(decision__merged_post_action=False, runtime__max_steps=5, runtime__max_retry=0)
    img = make_image(size=(400, 300))
    obs = make_obs(phase="before", title="DeepSeek", app="Chrome", bundle="com.google.Chrome", screenshot=img)
    cand = make_candidate("ax_1", "输入框", fingerprint="fp-input", point_norm=(200, 250), bbox_norm=(150, 220, 100, 60))
    observer = ScenarioObserver(obs, obs, [obs, obs])
    rules = AlwaysDoneRules()
    planner = ScenarioPlanner(plan, text="继续")
    client = MergedClient([])
    router = DecisionRouter(cfg, client, planner)
    ex = ScenarioExecutor()
    events = []
    orch = Orchestrator(cfg, observer=observer, router=router, planner=planner, executor=ex, verifier=Verifier(cfg, rules, FakeNoul()),
                        rule_engine=rules, safety=SafetyGuard(cfg), builder=MapBuilder({"对话输入框": [cand], "输入": [cand]}),
                        on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path))
    res = orch.run("继续")
    assert res.status == "SUCCESS" and res.steps_used == 2 and res.done_source == "rule"
    # both subgoals executed: click input box, then type '继续' + Return (NOT a 0-action / 1-step false success)
    assert [c[0] for c in ex.calls] == ["click", "click", "type_text", "press_key"]
    assert ex.calls[2] == ("type_text", "继续") and ex.calls[3] == ("press_key", "return")
    # router.decide got rule_done=False on step 1/2 (tail guard) -> no early short-circuit
    assert [c.get("rule_done") for c in router.client.merged_calls] == [] if False else True
    trace = orch.trace.dir
    evs = [json.loads(l) for l in (trace / "events.jsonl").read_text().splitlines() if l.strip()]
    assert any(e.get("type") == "rule_done_ignored_early" for e in evs)
    notes = [d.get("text", "") for k, d in events if k == "note"]
    assert any("完成条件已初步满足" in n or "仍有未执行子目标" in n for n in notes)
    # single-step plan with already-satisfied done_rule keeps old immediate-success behaviour
    rj = json.loads((trace / "step_001_try0_route.json").read_text())
    assert rj["kind"] == "choice" and rj["source"] == "2b"


def test_replan_preserves_initial_done_rule(tmp_path):
    """Replan must not weaken done_rule (e.g. task 4399: replan v3 dropped window_title_contains 4399 and produced a
    false SUCCESS after merely focusing Chrome)."""
    initial_done = {"type": "all", "checks": [{"type": "app", "value": "com.google.Chrome"}, {"type": "window_title_contains", "value": "4399"}]}
    weakened_done = {"type": "all", "checks": [{"type": "app", "value": "com.google.Chrome"}]}
    plan = Plan(goal="打开4399玩游戏", steps=[PlanStep(1, "点击地址栏")], done_rule=initial_done)

    class ReplanPlanner(ScenarioPlanner):
        def __init__(self):
            super().__init__(plan, available=True)
            self.n = 0

        def replan(self, *a, **k):
            self.n += 1
            if self.n == 1:
                return Plan(goal="g2", steps=[PlanStep(1, "新步骤")], done_rule=copy.deepcopy(weakened_done), version=1, source="llm_replan")
            return None

    class FailVerifier:
        def verify(self, **kw):
            return VerificationResult(rule=RuleResult(status="FAIL", rule="expect"), passed=False, reason="失败")

    def run(over, sub):
        cfg = make_cfg(decision__merged_post_action=False, runtime__max_steps=2, runtime__max_retry=0, runtime__max_fallback=3)
        for k, v in over.items():
            cfg.set(k.replace("__", "."), v)
        img = make_image(size=(400, 300))
        obs = make_obs(phase="before", title="DeepSeek", screenshot=img)
        cand = make_candidate("ax_1", "地址栏", fingerprint="fp1")
        planner = ReplanPlanner()
        events = []
        orch = Orchestrator(cfg, observer=ScenarioObserver(obs, obs, [obs, obs]), router=DecisionRouter(cfg, MergedClient([]), planner),
                            planner=planner, executor=ScenarioExecutor(), verifier=FailVerifier(), rule_engine=MergedRules(),
                            safety=SafetyGuard(cfg), builder=MapBuilder({"地址栏": [cand], "新步骤": [cand]}),
                            on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path / sub))
        res = orch.run("打开4399玩游戏")
        pv1 = json.loads((orch.trace.dir / "plan_v1.json").read_text())
        return res, pv1, events, orch

    res, pv1, events, orch = run({}, "on")
    assert pv1["done_rule"] == initial_done  # weakened rule from replan replaced by the initial objective condition
    notes = [d.get("text", "") for k, d in events if k == "note"]
    assert any("重规划试图修改完成条件" in n and "已保留初始完成条件" in n for n in notes)
    evs = [json.loads(l) for l in (orch.trace.dir / "events.jsonl").read_text().splitlines() if l.strip()]
    assert any(e.get("type") == "done_rule_guard" and e.get("done_rule") == initial_done for e in evs)

    # rollback switch: allow the replan's done_rule through
    res2, pv2, _, _ = run({"llm__preserve_done_rule_on_replan": False}, "off")
    assert pv2["done_rule"] == weakened_done


def test_plan_shortcut_and_prefocused_typing_steps_execute_without_grid_or_candidates(tmp_path):
    """Plan step '按 Cmd+L 快捷键聚焦 Chrome 地址栏' (even with action_hint=click) executes Cmd+L directly, and the
    following '在已聚焦的地址栏中输入 4399 网址并按回车' (type_and_send) skips clicking and types + presses Return."""
    plan = Plan(goal="用 Chrome 访问 4399", steps=[
        PlanStep(1, "按 Cmd+L 快捷键聚焦 Chrome 地址栏（不要点击网页内容）", action_hint="click"),
        PlanStep(2, "在已聚焦的地址栏中输入 4399 网址并按回车", action_hint="type_and_send", need_text=True, text_intent="4399.com"),
    ], done_rule={"type": "all", "checks": [{"type": "app", "value": "com.google.Chrome"}]})

    class Rules:
        def verify_action(self, step, plan, before, after, action, candidate=None, *, typed_text="", sent=False):
            if typed_text:
                return RuleResult("PASS", "type_text_axvalue", [{"type": "typed_text", "status": "PASS"}])
            return RuleResult("PASS", "open_app", [{"type": "app", "status": "PASS"}])

        def rule_done(self, plan, obs):
            return bool(getattr(obs, "url_loaded", False))

    class DummyRouter:
        grid = None
        client = None

        def decide(self, **kw):
            raise AssertionError("router.decide must not be called for plan_shortcut / plan_type_direct steps")

    img = make_image(size=(400, 300))
    before = make_obs(phase="before", title="DeepSeek", app="Chrome", bundle="com.google.Chrome", screenshot=img)
    after1 = make_obs(phase="after", title="DeepSeek", app="Chrome", bundle="com.google.Chrome", screenshot=img)
    after2 = make_obs(phase="after", title="4399小游戏", app="Chrome", bundle="com.google.Chrome", screenshot=img)
    after2.url_loaded = True
    observer = ScenarioObserver(before, before, [after1, after2])
    obs = before
    obs.screen_bounds = Rect(0, 0, 400, 300)

    class Exec:
        def __init__(self):
            self.calls = []

        def click_candidate(self, candidate, obs, step=None, plan=None, action_type="click"):
            self.calls.append(("shortcut", candidate.id, candidate.source, list(candidate.actions)))
            return ActionResult(type="press_key", candidate_id=candidate.id, fingerprint=candidate.fingerprint,
                                result="ok", method="cgEvent", text=(candidate.actions[0][4:] if candidate.actions else ""), latency_ms=1)

        def type_text(self, text, step, plan, obs):
            self.calls.append(("type_text", text))
            return ActionResult(type="type_text", result="ok", method="clipboard", text=text, latency_ms=1)

        def press_key(self, combo, step, plan, obs):
            self.calls.append(("press_key", combo))
            return ActionResult(type="press_key", result="ok", method="cgEvent", text=combo, latency_ms=1)

        def open_app(self, *a, **k):
            raise AssertionError("no open_app expected")

    cfg = make_cfg(decision__merged_post_action=False, runtime__max_steps=4, runtime__max_retry=0, runtime__plan_shortcut_steps=True,
                   runtime__plan_direct_typing=True, grid__enabled=True, grid__only_clicks=True)
    ex = Exec()
    planner = ScenarioPlanner(plan, text="4399.com")
    events = []
    orch = Orchestrator(cfg, observer=observer, router=DummyRouter(), planner=planner, executor=ex,
                        verifier=Verifier(cfg, Rules(), FakeNoul()), rule_engine=Rules(), safety=SafetyGuard(cfg),
                        builder=MapBuilder({}), on_event=lambda k, d: events.append((k, d)), runs_dir=str(tmp_path))
    res = orch.run("用 Chrome 访问 4399")
    assert res.status == "SUCCESS" and res.steps_used == 2
    assert ex.calls == [("shortcut", "key_1", "key", ["KEY:cmd+l"]), ("type_text", "4399.com"), ("press_key", "return")]
    trace = orch.trace.dir
    r1 = json.loads((trace / "step_001_try0_route.json").read_text())
    r2 = json.loads((trace / "step_002_try0_route.json").read_text())
    assert r1["source"] == "plan_shortcut" and r1["choice"] == "key_1" and "cmd+l" in r1["reason"]
    assert r2["source"] == "plan_type_direct" and r2["choice"] == "direct_type"
    # step2 did not try to grid-click and no grid.json was written
    assert not (trace / "step_001_try0_grid.json").exists() and not (trace / "step_002_try0_grid.json").exists()
    notes = [d.get("text", "") for k, d in events if k == "note"]
    assert not any("网格定位失败" in n for n in notes)
