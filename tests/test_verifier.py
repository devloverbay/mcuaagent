from helpers import make_candidate, make_cfg, make_obs

from mcuaagent.models import ActionResult, PlanStep, RuleResult
from mcuaagent.verify.verifier import NoulVerifier, Verifier


class FakeRules:
    def __init__(self, rr: RuleResult):
        self.rr = rr
        self.calls = []

    def verify_action(self, *a, **k):
        self.calls.append({"args": a, "kwargs": k})
        return self.rr


class FakeNoul:
    def __init__(self, score, err=""):
        self.score = score
        self.err = err
        self.calls = []

    def check(self, obs, question, state=None):
        self.calls.append({"question": question, "state": state})
        return self.score, self.err


def _v(rr_status, noul_score, mode="rule_first", noul_err=""):
    cfg = make_cfg(verify__mode=mode)
    rules = FakeRules(RuleResult(status=rr_status, rule="test", reason="r"))
    noul = FakeNoul(noul_score, noul_err)
    return Verifier(cfg, rules, noul), rules, noul


def _run(v, sent=False, typed_text="", action=None, candidate=None, step=None):
    before = make_obs(title="首页")
    after = make_obs(title="结果页", phase="after", bundle="com.tencent.xinWeChat", app="WeChat")
    action = action or ActionResult(type="click", result="ok")
    step = step or PlanStep(1, "点击搜索")
    return v.verify(step=step, plan=None, before=before, after=after, action=action, candidate=candidate or make_candidate("ax_1", "搜索"), typed_text=typed_text, sent=sent)


def test_rule_fail_short_circuits_without_noul():
    v, rules, noul = _v("FAIL", 0.99)
    res = _run(v)
    assert res.passed is False and res.noul_score is None
    assert noul.calls == [] and len(rules.calls) == 1


def test_pass_and_noul_high_is_strong_pass():
    v, rules, noul = _v("PASS", 0.9)
    res = _run(v)
    assert res.passed and not res.weak and not res.noul_dissent and res.noul_score == 0.9
    assert len(noul.calls) == 1


def test_pass_and_noul_low_rule_first_marks_dissent_but_passes():
    v, _, _ = _v("PASS", 0.2, mode="rule_first")
    res = _run(v)
    assert res.passed is True and res.noul_dissent is True and res.weak is False


def test_pass_and_noul_low_strict_and_fails():
    v, _, _ = _v("PASS", 0.2, mode="strict_and")
    res = _run(v)
    assert res.passed is False and res.noul_dissent is True


def test_pass_with_noul_unavailable_passes_by_rule():
    v, _, noul = _v("PASS", None, noul_err="timeout")
    res = _run(v)
    assert res.passed is True and res.noul_score is None and "noul 不可用" in res.reason
    assert len(noul.calls) == 1


def test_unknown_and_noul_high_is_weak_pass():
    v, _, _ = _v("UNKNOWN", 0.8)
    res = _run(v)
    assert res.passed is True and res.weak is True


def test_unknown_and_noul_low_fails():
    v, _, _ = _v("UNKNOWN", 0.3)
    res = _run(v)
    assert res.passed is False and res.weak is False


def test_unknown_and_noul_unavailable_fails():
    v, _, _ = _v("UNKNOWN", None, noul_err="timeout")
    res = _run(v)
    assert res.passed is False and res.noul_score is None


def test_no_noul_verifier_configured_falls_back_to_rules():
    cfg = make_cfg()
    v = Verifier(cfg, FakeRules(RuleResult(status="PASS")), None)
    assert _run(v).passed is True
    v2 = Verifier(cfg, FakeRules(RuleResult(status="UNKNOWN")), None)
    assert _run(v2).passed is False


def test_question_mentions_subgoal_and_action():
    v, _, noul = _v("PASS", 0.9)
    _run(v, sent=True, typed_text="我到了", action=ActionResult(type="press_key", result="ok"), step=PlanStep(1, "输入并发送消息", action_hint="type_and_send", need_text=True))
    q = noul.calls[-1]["question"]
    assert "输入并发送消息" in q and "我到了" in q
    _run(v, action=ActionResult(type="open_app", text="微信", result="ok"), step=PlanStep(1, "打开微信", action_hint="open_app", app_target="微信"))
    assert "打开应用「微信」" in noul.calls[-1]["question"]
    assert noul.calls[-1]["state"] == {"app": "com.tencent.xinWeChat", "window": "结果页"}


def test_noul_verifier_wraps_client_errors():
    cfg = make_cfg()
    obs = make_obs(title="首页")

    class Client:
        def __init__(self):
            self.calls = 0

        def noul(self, url, instruction, state):
            self.calls += 1
            assert url.startswith("data:image/png;base64,")
            assert state == {"app": "a"}
            return 0.73, 12, ""

    client = Client()
    nv = NoulVerifier(client, cfg)
    score, err = nv.check(obs, "上一步是否成功？", {"app": "a"})
    assert score == 0.73 and err == "" and client.calls == 1

    class BadClient:
        def noul(self, *a, **k):
            raise RuntimeError("boom")

    assert NoulVerifier(BadClient(), cfg).check(obs, "q", {})[0] is None
    obs_no_img = make_obs()
    obs_no_img.screenshot = None
    score2, err2 = nv.check(obs_no_img, "q", {})
    assert score2 is None and "截图" in err2
