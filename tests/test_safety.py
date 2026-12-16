import time

from helpers import make_candidate, make_cfg, make_obs

from mcuaagent.models import Plan, PlanStep
from mcuaagent.safety.guard import SafetyGuard


def _ctx(title="与张三的聊天", goal="给张三发消息说我到了", instruction="点击发送按钮", hint="click"):
    obs = make_obs(title=title, app="WeChat", bundle="com.tencent.xinWeChat")
    step = PlanStep(1, instruction, action_hint=hint, need_text=hint in ("type_and_send", "send"), text_intent="告诉张三我到了")
    plan = Plan(goal=goal, steps=[step])
    return plan, step, obs


def test_normal_candidate_allowed():
    g = SafetyGuard(make_cfg())
    plan, step, obs = _ctx()
    sd = g.check_choice(make_candidate("ax_1", "搜索"), step, plan, obs)
    assert sd.decision == "allow" and sd.ok


def test_dangerous_keyword_requires_confirm():
    g = SafetyGuard(make_cfg())
    plan, step, obs = _ctx()
    sd = g.check_choice(make_candidate("ax_1", "立即支付"), step, plan, obs)
    assert sd.decision == "confirm" and sd.rule == "danger_keyword:支付"
    sd2 = g.check_choice(make_candidate("ax_2", "删除聊天记录"), step, plan, obs)
    assert sd2.decision == "confirm" and "删除" in sd2.rule


def test_send_blocked_without_whitelist():
    g = SafetyGuard(make_cfg())  # allowed_contacts = []
    plan, step, obs = _ctx()
    sd = g.check_choice(make_candidate("ax_1", "发送"), step, plan, obs)
    assert sd.decision == "block" and sd.rule == "send_no_whitelist"


def test_send_allowed_when_window_title_matches_whitelist():
    g = SafetyGuard(make_cfg(safety__allowed_contacts=["张三"]))
    plan, step, obs = _ctx()
    sd = g.check_choice(make_candidate("ax_1", "发送"), step, plan, obs)
    assert sd.decision == "allow" and sd.rule == "send_whitelisted:张三"


def test_send_blocked_when_window_title_is_someone_else_even_if_goal_mentions_contact():
    g = SafetyGuard(make_cfg(safety__allowed_contacts=["张三"]))
    plan, step, obs = _ctx(title="与李四的聊天")
    sd = g.check_choice(make_candidate("ax_1", "发送"), step, plan, obs)
    assert sd.decision == "block" and sd.rule == "send_recipient_not_whitelisted"


def test_send_rate_limit():
    g = SafetyGuard(make_cfg(safety__allowed_contacts=["张三"], safety__send_rate_limit_s=10.0))
    plan, step, obs = _ctx()
    cand = make_candidate("ax_1", "发送")
    assert g.check_choice(cand, step, plan, obs).decision == "allow"
    g.note_sent(plan, step, obs)
    sd = g.check_choice(cand, step, plan, obs)
    assert sd.decision == "block" and sd.rule == "send_rate_limit"
    g._last_send["张三"] = time.time() - 11.0
    assert g.check_choice(cand, step, plan, obs).decision == "allow"


def test_english_send_label():
    g = SafetyGuard(make_cfg(safety__allowed_contacts=["张三"]))
    plan, step, obs = _ctx(title="Chat with 张三")
    assert g.check_choice(make_candidate("ax_1", "Send"), step, plan, obs).decision == "allow"


def test_check_text_rules():
    g = SafetyGuard(make_cfg(safety__max_text_len=20, safety__allowed_contacts=["张三"]))
    plan, step, obs = _ctx()
    assert g.check_text("我到了", step, plan, obs).decision == "allow"
    assert g.check_text("   ", step, plan, obs).rule == "empty_text"
    assert g.check_text("x" * 21, step, plan, obs).decision == "block"
    assert g.check_text("x" * 21, step, plan, obs).rule == "text_too_long"
    sd = g.check_text("我的密码是 abc123", step, plan, obs)
    assert sd.decision == "confirm" and sd.rule == "sensitive_text"


def test_check_key_only_guards_send_return():
    g = SafetyGuard(make_cfg(safety__allowed_contacts=["张三"]))
    plan, step, obs = _ctx(hint="type_and_send")
    assert g.check_key("return", step, plan, obs).decision == "allow"
    wrong_plan, wrong_step, wrong_obs = _ctx(title="与李四的聊天", hint="type_and_send")
    assert g.check_key("return", wrong_step, wrong_plan, wrong_obs).decision == "block"
    click_step = PlanStep(1, "点击搜索", action_hint="click")
    assert g.check_key("return", click_step, plan, obs).decision == "allow"
    assert g.check_key("escape", step, plan, obs).decision == "allow"


def test_check_open_app_blocklist():
    g = SafetyGuard(make_cfg(safety__blocked_apps=["微信"]))
    assert g.check_open_app("微信").decision == "block"
    assert g.check_open_app("Finder").decision == "allow"


def test_is_high_risk_step():
    g = SafetyGuard(make_cfg())
    assert g.is_high_risk_step(PlanStep(1, "输入并发送", action_hint="type_and_send")) is True
    assert g.is_high_risk_step(PlanStep(1, "点击删除按钮")) is True
    assert g.is_high_risk_step(PlanStep(1, "点击搜索框")) is False
    assert g.is_high_risk_step(None) is False


def test_type_and_enter_is_not_treated_as_message_send():
    # address bar / calendar title / search box: Enter submits, it is NOT a chat message send
    g = SafetyGuard(make_cfg())  # allowed_contacts = []
    obs = make_obs(title="Google Chrome", app="Google Chrome")
    step = PlanStep(1, "在地址栏输入 google.com 并按回车", action_hint="type_and_enter", need_text=True,
                    text_intent="google.com")
    plan = Plan(goal="访问 google.com", steps=[step])
    assert g.check_key("return", step, plan, obs).decision == "allow"
    assert g.is_high_risk_step(step) is False
    send_step = PlanStep(1, "给张三发消息", action_hint="type_and_send", need_text=True, text_intent="你好")
    assert g.check_key("return", send_step, Plan(goal="发消息", steps=[send_step]), obs).decision == "block"


def test_confirm_callback_only_active_in_ask_mode():
    calls = []
    cb = lambda sd: (calls.append(sd), True)[1]
    g_block = SafetyGuard(make_cfg(safety__confirm_mode="block"), confirm_callback=cb)
    assert g_block.confirm_callback is None
    g_ask = SafetyGuard(make_cfg(safety__confirm_mode="ask"), confirm_callback=cb)
    assert g_ask.confirm_callback is not None
