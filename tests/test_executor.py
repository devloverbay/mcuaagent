from types import SimpleNamespace

import pytest

from helpers import make_candidate, make_cfg, make_obs, make_window

import mcuaagent.mac.apps as mac_apps
import mcuaagent.mac.ax_tree as ax_reader
import mcuaagent.mac.input as mac_input
import mcuaagent.mac.windows as mac_windows
from mcuaagent.exec.executor import ActionExecutor
from mcuaagent.models import ActionResult, Plan, PlanStep, Rect, WindowInfo
from mcuaagent.safety.guard import SafetyGuard


@pytest.fixture
def env(monkeypatch):
    rec = {"clicks": [], "keys": [], "moves": [], "scrolls": [], "sets": [], "restores": 0, "press_calls": 0, "pos_calls": 0}
    fresh = {"win": make_window(window_id=1, pid=100, title="与张三的聊天", owner="WeChat", bounds=(100, 100, 1000, 500)), "hit": None}
    press_ret = {"v": (True, "")}
    pos = {"r": Rect(300, 200, 100, 50)}
    apps_ret = {"v": (True, "open -a", "")}

    monkeypatch.setattr(mac_input, "mouse_click", lambda x, y, button="left", clicks=1: rec["clicks"].append((round(x, 2), round(y, 2), button, clicks)))
    monkeypatch.setattr(mac_input, "press_key", lambda combo: rec["keys"].append(combo))
    monkeypatch.setattr(mac_input, "mouse_move", lambda x, y, settle=0.0: rec["moves"].append((x, y)))
    monkeypatch.setattr(mac_input, "scroll", lambda dy, dx=0, unit="line", **kw: (rec["scrolls"].append((dy, dx)) or 1))

    class FakeClipboard:
        board = {"text": "old-clip"}

        def snapshot(self):
            return {"text": FakeClipboard.board["text"]}

        def restore(self, snap):
            FakeClipboard.board["text"] = snap["text"]
            rec["restores"] += 1

        def set_text(self, text):
            FakeClipboard.board["text"] = text
            rec["sets"].append(text)

    monkeypatch.setattr(mac_input, "Clipboard", FakeClipboard)
    monkeypatch.setattr(mac_windows, "get_window_info", lambda wid: fresh["win"])
    monkeypatch.setattr(mac_windows, "hit_test_window_at", lambda x, y: fresh["hit"] if fresh["hit"] is not None else fresh["win"])

    def fake_press(ref):
        rec["press_calls"] += 1
        return press_ret["v"]

    def fake_pos(ref):
        rec["pos_calls"] += 1
        return pos["r"]

    monkeypatch.setattr(ax_reader, "press", fake_press)
    monkeypatch.setattr(ax_reader, "get_position_size", fake_pos)
    monkeypatch.setattr(mac_apps, "open_app", lambda cfg, target, timeout_s=6.0: apps_ret["v"])
    return SimpleNamespace(rec=rec, fresh=fresh, press_ret=press_ret, pos=pos, apps_ret=apps_ret)


def _ctx(**safety):
    cfg = make_cfg(**safety)
    guard = SafetyGuard(cfg)
    ex = ActionExecutor(cfg, guard)
    obs = make_obs(title="与张三的聊天", app="WeChat", bundle="com.tencent.xinWeChat", window_id=1, bounds=(100, 100, 1000, 500), pid=100)
    step = PlanStep(1, "点击搜索", action_hint="click")
    plan = Plan(goal="给张三发消息说我到了", steps=[step])
    return ex, guard, obs, plan, step


def _cand_with_ref(**kw):
    defaults = dict(id_="ax_1", text="搜索", ax_ref="ref-1", actions=("AXPress",))
    defaults.update(kw)
    return make_candidate(**defaults)


def test_axpress_success_does_not_post_mouse_events(env):
    ex, guard, obs, plan, step = _ctx()
    res = ex.click_candidate(_cand_with_ref(), obs, step, plan)
    assert res.result == "ok" and res.method == "axpress" and res.safety_decision == "allow"
    assert env.rec["press_calls"] == 1 and env.rec["clicks"] == []
    assert res.point_norm == [250.0, 250.0]


def test_axpress_failure_falls_back_to_cgev_with_fresh_bounds(env):
    env.press_ret["v"] = (False, "AXPress 返回错误码 -25204")
    ex, guard, obs, plan, step = _ctx()
    res = ex.click_candidate(_cand_with_ref(), obs, step, plan)
    assert res.result == "ok" and res.method == "cgEvent"
    # fresh bounds (100,100,1000,500) + refreshed AX rect (300,200,100,50) -> center (350,225) global points
    assert env.rec["clicks"] == [(350.0, 225.0, "left", 1)]
    assert res.point_norm == [250.0, 250.0]
    assert len(res.steps) == 2 and res.steps[0]["method"] == "axpress" and res.steps[0]["ok"] is False


def test_non_ax_candidate_uses_cgev_only_when_frame_unchanged(env):
    ex, guard, obs, plan, step = _ctx()
    cand = make_candidate("ocr_1", "搜索", source="ocr", ax_ref=None, actions=(), bbox_pt=Rect(300, 200, 100, 50))
    res = ex.click_candidate(cand, obs, step, plan)
    assert res.result == "ok" and res.method == "cgEvent"
    assert env.rec["clicks"] == [(350.0, 225.0, "left", 1)] and env.rec["press_calls"] == 0

    env.fresh["win"] = make_window(window_id=1, pid=100, title="与张三的聊天", owner="WeChat", bounds=(150, 100, 1000, 500))
    env.rec["clicks"].clear()
    res2 = ex.click_candidate(cand, obs, step, plan)
    assert res2.result == "failed" and "window_bounds_changed" in res2.error
    assert env.rec["clicks"] == []


def test_occlusion_blocks_coordinate_click(env):
    env.fresh["hit"] = WindowInfo(window_id=5, pid=999, owner_name="Safari", layer=0, bounds=Rect(0, 0, 3000, 3000))
    ex, guard, obs, plan, step = _ctx()
    cand = make_candidate("ocr_1", "搜索", source="ocr", ax_ref=None, actions=(), bbox_pt=Rect(300, 200, 100, 50))
    res = ex.click_candidate(cand, obs, step, plan)
    assert res.result == "failed" and "occluded_by:Safari" in res.error
    assert env.rec["clicks"] == []


def test_same_app_popup_is_not_treated_as_occlusion(env):
    env.fresh["hit"] = WindowInfo(window_id=6, pid=100, owner_name="WeChat", title="弹出菜单", layer=101, bounds=Rect(0, 0, 3000, 3000))
    ex, guard, obs, plan, step = _ctx()
    cand = make_candidate("ocr_1", "搜索", source="ocr", ax_ref=None, actions=(), bbox_pt=Rect(300, 200, 100, 50))
    res = ex.click_candidate(cand, obs, step, plan)
    assert res.result == "ok" and len(env.rec["clicks"]) == 1


def test_window_missing_or_no_window_fails(env):
    ex, guard, obs, plan, step = _ctx()
    env.fresh["win"] = None
    res = ex.click_candidate(_cand_with_ref(), obs, step, plan)
    assert res.result == "failed" and "window_not_found" in res.error
    obs.window = None
    res2 = ex.click_candidate(_cand_with_ref(), obs, step, plan)
    assert res2.result == "failed" and res2.error == "no_window"


def test_dangerous_candidate_blocked_before_any_event(env):
    ex, guard, obs, plan, step = _ctx()
    res = ex.click_candidate(_cand_with_ref(id_="ax_2", text="立即支付"), obs, step, plan)
    assert res.result == "blocked" and res.safety_decision == "block"
    assert res.safety_rule == "danger_keyword:支付"
    assert env.rec["press_calls"] == 0 and env.rec["clicks"] == []


def test_confirm_mode_with_callback_allows_and_records_confirm(env):
    seen = []
    cfg = make_cfg(safety__confirm_mode="ask")
    guard = SafetyGuard(cfg, confirm_callback=lambda sd: (seen.append(sd), True)[1])
    ex = ActionExecutor(cfg, guard)
    obs = make_obs(title="订单", window_id=1, bounds=(100, 100, 1000, 500), pid=100)
    step = PlanStep(1, "点击支付")
    res = ex.click_candidate(_cand_with_ref(id_="ax_2", text="立即支付"), obs, step, Plan(goal="g", steps=[step]))
    assert res.result == "ok" and res.safety_decision == "confirm" and res.safety_rule == "danger_keyword:支付"
    assert env.rec["press_calls"] == 1 and len(seen) == 1 and seen[0].rule == "danger_keyword:支付"


def test_confirm_mode_without_callback_blocks():
    cfg = make_cfg(safety__confirm_mode="ask")
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    obs = make_obs(title="订单")
    step = PlanStep(1, "点击支付")
    res = ex.click_candidate(make_candidate("ax_1", "立即支付"), obs, step, Plan(goal="g", steps=[step]))
    assert res.result == "blocked" and res.safety_rule == "danger_keyword:支付"


def test_type_text_uses_clipboard_and_restores_it(env):
    ex, guard, obs, plan, step = _ctx()
    res = ex.type_text("我到了", step, plan, obs)
    assert res.result == "ok" and res.method == "clipboard" and res.text == "我到了"
    assert env.rec["keys"] == ["cmd+v"]
    assert env.rec["sets"] == ["我到了"]
    assert mac_input.Clipboard.board["text"] == "old-clip" and env.rec["restores"] == 1


def test_type_text_sensitive_or_too_long_blocked(env):
    ex, guard, obs, plan, step = _ctx()
    r1 = ex.type_text("我的密码是 abc123", step, plan, obs)
    assert r1.result == "blocked" and r1.safety_rule == "sensitive_text"
    r2 = ex.type_text("x" * 2001, step, plan, obs)
    assert r2.result == "blocked" and r2.safety_rule == "text_too_long"
    assert env.rec["keys"] == [] and env.rec["sets"] == []


def test_press_return_send_allowed_then_rate_limited(env):
    ex, guard, obs, plan, step = _ctx(safety__allowed_contacts=["张三"])
    send_step = PlanStep(1, "输入并发送消息", need_text=True, action_hint="type_and_send")
    plan = Plan(goal="给张三发消息说我到了", steps=[send_step])
    r1 = ex.press_key("return", send_step, plan, obs)
    assert r1.result == "ok" and env.rec["keys"] == ["return"] and "张三" in guard._last_send
    r2 = ex.press_key("return", send_step, plan, obs)
    assert r2.result == "blocked" and r2.safety_rule == "send_rate_limit" and env.rec["keys"] == ["return"]


def test_press_return_send_blocked_in_wrong_chat(env):
    ex, guard, obs, plan, step = _ctx(safety__allowed_contacts=["张三"])
    wrong = make_obs(title="与李四的聊天", window_id=1, bounds=(100, 100, 1000, 500), pid=100)
    send_step = PlanStep(1, "输入并发送消息", need_text=True, action_hint="type_and_send")
    plan = Plan(goal="给张三发消息说我到了", steps=[send_step])
    res = ex.press_key("return", send_step, plan, wrong)
    assert res.result == "blocked" and res.safety_rule == "send_recipient_not_whitelisted"
    assert env.rec["keys"] == []


def test_press_non_send_return_is_allowed_without_whitelist(env):
    ex, guard, obs, plan, step = _ctx()
    res = ex.press_key("return", step, plan, obs)
    assert res.result == "ok" and env.rec["keys"] == ["return"]


def test_open_app_ok_and_blocked(env):
    ex, guard, obs, plan, step = _ctx()
    r = ex.open_app("微信", step, plan, obs)
    assert r.result == "ok" and r.method == "open -a" and r.text == "微信"
    ex2, guard2, obs2, plan2, step2 = _ctx(safety__blocked_apps=["微信"])
    r2 = ex2.open_app("微信", step2, plan2, obs2)
    assert r2.result == "blocked" and r2.safety_rule == "blocked_app"


def test_right_click_and_double_click_use_cgevent(env):
    ex, guard, obs, plan, step = _ctx()
    cand = _cand_with_ref(actions=("AXPress",))
    r = ex.click_candidate(cand, obs, step, plan, action_type="right_click")
    assert r.result == "ok" and r.type == "right_click" and r.method == "cgEvent"
    assert env.rec["clicks"][-1][2:] == ("right", 1)
    env.rec["clicks"].clear()
    r2 = ex.click_candidate(cand, obs, step, plan, action_type="double_click")
    assert r2.result == "ok" and r2.type == "double_click" and r2.method == "cgEvent"
    assert env.rec["clicks"][-1][2:] == ("left", 2)


def test_scroll_moves_pointer_to_window_center(env):
    ex, guard, obs, plan, step = _ctx()
    res = ex.scroll(-3, obs)
    assert res.result == "ok"
    assert env.rec["moves"] == [(600.0, 350.0)] and env.rec["scrolls"] == [(-3, 0)]
