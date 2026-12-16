"""Common macOS keyboard shortcuts as selectable candidates (key_*)."""
import random
from types import SimpleNamespace

import pytest

from helpers import make_candidate, make_cfg, make_image, make_obs, node_ax

from mcuaagent.candidates.builder import CandidateBuilder, build_criteria
from mcuaagent.candidates.marks import render_marks
from mcuaagent.config import load_config
from mcuaagent.decision.client_2b import build_choice_payload, parse_decision
from mcuaagent.exec.executor import ActionExecutor
from mcuaagent.models import Plan, PlanStep
from mcuaagent.safety.guard import SafetyGuard
from mcuaagent.shortcuts import (
    is_valid_combo, load_shortcut_items, normalize_combo, shortcut_match_text, shortcut_symbols, shortcut_text,
)
import mcuaagent.exec.executor as executor_mod

ITEMS = [
    {"keys": "cmd+s", "name": "保存", "desc": "保存当前文档 / 文件", "keywords": "保存 存盘 save"},
    {"keys": "cmd+f", "name": "查找", "desc": "在当前页面、文档或列表中查找 / 搜索", "keywords": "查找 搜索 find search"},
    {"keys": "cmd+w", "name": "关闭窗口", "desc": "关闭当前窗口或标签页", "keywords": "关闭 close"},
    {"keys": "cmd+q", "name": "退出应用", "desc": "退出当前应用", "keywords": "退出 quit"},
    {"keys": "cmd+shift+z", "name": "重做", "desc": "重做被撤销的操作", "keywords": "重做 redo"},
    {"keys": "return", "name": "回车确认", "desc": "确认 / 提交 / 发送", "keywords": "确认 回车 发送 enter submit"},
]


def sc_cfg(*, max_shortcuts=10, **over):
    return make_cfg(shortcuts__enabled=True, shortcuts__items=ITEMS, shortcuts__max_candidates=max_shortcuts, **over)


# --------------------------------------------------------------------------- symbols / config
def test_symbols_and_normalize():
    assert shortcut_symbols("cmd+shift+z") == "⇧⌘Z"
    assert shortcut_symbols("Shift + Cmd + Z") == "⇧⌘Z"
    assert normalize_combo("Shift + Cmd + Z") == "shift+cmd+z"
    assert shortcut_symbols("cmd+space") == "⌘␣"
    assert shortcut_symbols("return") == "↩" and shortcut_symbols("enter") == "↩"
    assert shortcut_symbols("escape") == "⎋" and shortcut_symbols("delete") == "⌫" and shortcut_symbols("tab") == "⇥"
    assert shortcut_symbols("cmd+`") == "⌘`" and shortcut_symbols("cmd+,") == "⌘,"
    assert shortcut_symbols("cmd+tab") == "⌘⇥"
    assert is_valid_combo("cmd+shift+z") and is_valid_combo("Cmd + Space")
    assert not is_valid_combo("cmd+wat") and not is_valid_combo("")
    assert shortcut_text({"keys": "cmd+s", "name": "保存"}) == "快捷键 ⌘S 保存"
    assert "保存" in shortcut_match_text(ITEMS[0]) and "save" in shortcut_match_text(ITEMS[0])


def test_default_config_shortcuts_are_valid(tmp_path):
    cfg = load_config(None, env_dir=tmp_path)
    assert cfg.get("shortcuts.enabled") is True
    items = load_shortcut_items(cfg)
    assert len(items) >= 20
    keys = [it["keys"] for it in items]
    assert len(keys) == len(set(keys))
    for needed in ("cmd+s", "cmd+f", "cmd+n", "cmd+w", "cmd+c", "cmd+v", "cmd+z", "shift+cmd+z", "cmd+space", "cmd+tab", "return", "escape", "tab", "delete", "cmd+q"):
        assert needed in keys, needed
    for it in items:
        assert is_valid_combo(it["keys"]) and it["name"] and it["desc"]
    assert "cmd+q" in [normalize_combo(x) for x in cfg.get("safety.dangerous_shortcuts", [])]


# --------------------------------------------------------------------------- builder
def _obs():
    nodes = [
        node_ax(1, "AXWindow", "备忘录", bbox=None),
        node_ax(2, "AXButton", "搜索", (100, 100, 80, 30), ["AXPress"]),
        node_ax(3, "AXButton", "新建备忘录", (100, 200, 120, 30), ["AXPress"]),
    ]
    return make_obs(title="备忘录", bundle="com.apple.Notes", app="Notes", nodes=nodes)


def test_builder_includes_relevant_shortcut_candidates():
    cfg = sc_cfg()
    cands = CandidateBuilder(cfg).build(_obs(), "保存当前文档")
    by_text = {c.text: c for c in cands}
    assert "快捷键 ⌘S 保存" in by_text
    k = by_text["快捷键 ⌘S 保存"]
    assert k.source == "key" and k.role == "AXShortcut" and k.actions == ["KEY:cmd+s"]
    assert k.bbox_pt is None and k.point_norm == (0.0, 0.0) and k.pid == 0
    assert k.id == f"key_{k.rank}" and k.id.endswith(f"_{k.rank}")
    assert cands[0].text == "快捷键 ⌘S 保存"  # best match for "保存当前文档"
    assert "保存当前文档 / 文件" in k.role_description
    assert "搜索" in by_text and "新建备忘录" in by_text  # visual candidates are still present
    assert sum(1 for c in cands if c.source == "key") <= 10
    assert len(cands) <= 20
    assert len({c.id for c in cands}) == len(cands)
    # fingerprint includes pid=0 and empty bbox for shortcuts
    assert k.fingerprint.startswith("key|0|AXShortcut|")


def test_builder_ranks_visual_match_above_moderate_shortcut_match():
    cands = CandidateBuilder(sc_cfg()).build(_obs(), "点击搜索")
    assert cands[0].text == "搜索" and cands[0].source == "ax"
    texts = [c.text for c in cands if c.source == "key"]
    assert any("⌘F" in t or "查找" in t for t in texts)  # relevant shortcut is still offered
    assert all(c.source != "key" or c.rank >= 1 for c in cands)


def test_shortcut_cap_and_disabled_by_default():
    cands = CandidateBuilder(sc_cfg(max_shortcuts=2)).build(_obs(), "保存")
    assert sum(1 for c in cands if c.source == "key") == 2
    cands_off = CandidateBuilder(make_cfg()).build(_obs(), "保存")
    assert all(c.source != "key" for c in cands_off)  # shortcuts disabled unless configured


def test_criteria_include_shortcuts_without_badge():
    cands = CandidateBuilder(sc_cfg()).build(_obs(), "保存当前文档")
    key = next(c for c in cands if c.source == "key" and "保存" in c.text)
    visual = next(c for c in cands if c.source == "ax" and c.text == "搜索")
    # legacy criteria
    crit = build_criteria(cands, rng=random.Random(0), shuffle=True)
    assert set(crit.keys()) == {c.id for c in cands} | {"none"}
    assert crit[key.id]["text"] == "快捷键 ⌘S 保存：保存当前文档 / 文件" and "徽章编号" not in crit[key.id]["text"]
    assert crit[visual.id]["text"] == "搜索" and crit[visual.id]["region"]["point"] == [140.0, 115.0]
    # Decide API criteria
    payload = build_choice_payload("data:image/png;base64,AAA", cands, "保存当前文档", {"app": "Notes", "window": "备忘录", "step": 1}, "是否完成？", rng=random.Random(0))
    dc = payload["questions"]["next_control"]["criteria"]
    assert dc[key.id] == "快捷键 ⌘S 保存：保存当前文档 / 文件" and "徽章编号" not in dc[key.id]
    assert dc[visual.id] == f"搜索（截图徽章编号 {visual.rank}）"  # visual badge number = global rank (shortcuts take earlier ranks)
    state_text = payload["state"][0]
    assert "key_" in state_text and "键盘快捷指令" in state_text and "不在截图上画徽章" in state_text
    instr = payload["questions"]["next_control"]["instructions"]
    assert "键盘快捷指令" in instr
    # legacy payload also carries shortcut text + description
    legacy = build_choice_payload("data:x", cands, "保存", {"app": "a"}, "?", rng=random.Random(0), api="legacy")
    assert legacy["questions"]["next_control"]["criteria"][key.id]["text"] == "快捷键 ⌘S 保存：保存当前文档 / 文件"


def test_parse_decision_accepts_key_choice():
    cands = CandidateBuilder(sc_cfg()).build(_obs(), "保存当前文档")
    ids = [c.id for c in cands]
    data = {"answers": {"done": {"type": "noul", "noul": 0.0}, "next_control": {
        "type": "choice", "choice": ids[0], "probabilities": {ids[0]: 0.9, "none": 0.1}, "confidence": 0.9}}}
    d = parse_decision(data, ids)
    assert d.ok and d.choice == ids[0] and ids[0].startswith("key_")


# --------------------------------------------------------------------------- marks
def test_marks_skip_shortcuts_but_keep_visual_ranks():
    img = make_image(size=(600, 400))
    cands = CandidateBuilder(sc_cfg()).build(_obs(), "保存当前文档")
    keys = [c for c in cands if c.source == "key"]
    visual = [c for c in cands if c.source != "key"]
    assert keys and visual
    # only shortcut candidates -> nothing drawn
    assert render_marks(img, keys).tobytes() == img.tobytes()
    # mixed -> identical to rendering only the visual subset (visual ranks/numbers unchanged)
    mixed = render_marks(img, cands)
    assert mixed.tobytes() == render_marks(img, visual).tobytes()
    assert mixed.tobytes() != img.tobytes()


# --------------------------------------------------------------------------- executor + safety
@pytest.fixture
def key_env(monkeypatch):
    rec = {"keys": [], "clicks": [], "activated": []}
    import mcuaagent.mac.input as mac_input

    monkeypatch.setattr(mac_input, "press_key", lambda combo: rec["keys"].append(combo))
    monkeypatch.setattr(mac_input, "mouse_click", lambda x, y, button="left", clicks=1: rec["clicks"].append((x, y)))
    monkeypatch.setattr(executor_mod.windows, "main_screen_rect", lambda: SimpleNamespace(w=1000, h=500, x=0, y=0))
    monkeypatch.setattr(executor_mod.windows, "frontmost_app", lambda: {"pid": 100})
    return rec


def _shortcut_cand(combo, id_="key_1", text="快捷键 ⌘S 保存"):
    c = make_candidate(id_=id_, text=text, source="key", actions=[f"KEY:{combo}"], ax_ref=None)
    return c


def test_executor_runs_shortcut_candidate_as_key_press(key_env):
    cfg = sc_cfg()
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    obs = make_obs(title="备忘录", app="Notes", bundle="com.apple.Notes")
    plan = Plan(goal="g", steps=[PlanStep(1, "保存当前文档")])
    res = ex.click_candidate(_shortcut_cand("cmd+s"), obs, plan.steps[0], plan)
    assert res.result == "ok" and res.type == "press_key" and res.method == "cgEvent"
    assert res.text == "cmd+s" and res.candidate_id == "key_1" and res.safety_decision == "allow"
    assert key_env["keys"] == ["cmd+s"] and key_env["clicks"] == [] and key_env["activated"] == []


def test_executor_blocks_dangerous_shortcut_unless_confirmed(key_env):
    cfg = sc_cfg(safety__dangerous_shortcuts=["cmd+q"])
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    obs = make_obs(title="备忘录", app="Notes", bundle="com.apple.Notes")
    plan = Plan(goal="g", steps=[PlanStep(1, "退出应用")])
    q = _shortcut_cand("cmd+q", id_="key_2", text="快捷键 ⌘Q 退出应用")
    res = ex.click_candidate(q, obs, plan.steps[0], plan)
    assert res.result == "blocked" and res.safety_rule == "danger_shortcut:cmd+q" and res.safety_decision == "block"
    assert key_env["keys"] == []

    cfg_ask = sc_cfg(safety__dangerous_shortcuts=["cmd+q"], safety__confirm_mode="ask")
    ex_ask = ActionExecutor(cfg_ask, SafetyGuard(cfg_ask, confirm_callback=lambda sd: True))
    res2 = ex_ask.click_candidate(q, obs, plan.steps[0], plan)
    assert res2.result == "ok" and res2.safety_decision == "confirm" and res2.safety_rule == "danger_shortcut:cmd+q"
    assert key_env["keys"] == ["cmd+q"]


def test_executor_return_shortcut_on_send_step_uses_send_guard(key_env):
    step = PlanStep(1, "输入并发送消息", need_text=True, action_hint="type_and_send", text_intent="告诉张三我到了")
    plan = Plan(goal="给张三发消息说我到了", steps=[step])
    ret = _shortcut_cand("return", id_="key_3", text="快捷键 ↩ 回车确认")

    cfg_ok = sc_cfg(safety__allowed_contacts=["张三"])
    ex_ok = ActionExecutor(cfg_ok, SafetyGuard(cfg_ok))
    obs_ok = make_obs(title="与张三的聊天", app="WeChat", bundle="com.tencent.xinWeChat")
    res = ex_ok.click_candidate(ret, obs_ok, step, plan)
    assert res.result == "ok" and res.type == "press_key" and key_env["keys"] == ["return"]

    key_env["keys"].clear()
    cfg_block = sc_cfg(safety__allowed_contacts=["张三"])
    guard_block = SafetyGuard(cfg_block)
    ex_block = ActionExecutor(cfg_block, guard_block)
    obs_wrong = make_obs(title="与李四的聊天", app="WeChat", bundle="com.tencent.xinWeChat")
    res2 = ex_block.click_candidate(ret, obs_wrong, step, plan)
    assert res2.result == "blocked" and res2.safety_rule == "send_recipient_not_whitelisted"
    assert key_env["keys"] == []


def test_executor_shortcut_without_key_definition_fails(key_env):
    cfg = sc_cfg()
    ex = ActionExecutor(cfg, SafetyGuard(cfg))
    cand = make_candidate(id_="key_9", text="快捷键 ?", source="key", actions=[], ax_ref=None)
    res = ex.click_candidate(cand, make_obs(), None, None)
    assert res.result == "failed" and "shortcut_missing" in res.error and key_env["keys"] == []


def test_guard_check_shortcut_normalizes_combo():
    g = SafetyGuard(sc_cfg(safety__dangerous_shortcuts=["cmd+q"]))
    sd = g.check_shortcut("Cmd + Q")
    assert sd.decision == "confirm" and sd.rule == "danger_shortcut:cmd+q"
    assert g.check_shortcut("cmd+shift+z").decision == "allow"
    # plain (non-send) Return is allowed even without a whitelist
    assert g.check_shortcut("return", PlanStep(1, "点击确认"), Plan(goal="g"), None).decision == "allow"
